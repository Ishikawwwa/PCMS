"""MAGE Web Search environment with Polza query embeddings and a Windows Lucene bridge."""

from hashlib import sha256, sha1
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
import sys
import threading
import time
from types import SimpleNamespace

from constraint_memory.polza import ProviderError
from .run_live import ROOT

STAGE = ROOT / "tmp/websearch"
SOURCE = ROOT / "external/MAGE/benchmark/websearch/search_env.py"
INDEX = ROOT / "configs/websearch-index.json"
MODEL = "qwen/qwen3-embedding-8b"
ENV_SHA = "4cabec57462cf1f847f4b3c17aa20f45714609c074b1ef4985e5afc03b582f62"
DATA_SHA = "b445ee36fa3ccb9ad08eae9e7adda86bbc64f14f1e2a0682a8b2085cdb8e4c0e"
WORKER = threading.local()


def check_files():
    files = json.loads(INDEX.read_text())
    shards = sorted(
        str(p.relative_to(STAGE).as_posix())
        for p in (STAGE / "qwen3-embedding-8b").glob("corpus.*.pkl")
    )
    if (
        shards != sorted(name for name, *_ in files if name.endswith(".pkl"))
        or len(shards) != 4
    ):
        raise ValueError("Unexpected dense index shards")
    for name, _, size, digest in files:
        h = sha256() if len(digest) == 64 else sha1(f"blob {size}\0".encode())
        path = STAGE / name
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
        if path.stat().st_size != size or h.hexdigest() != digest:
            raise ValueError(f"Incorrect search file: {name}")


def load_source():
    if sha256(SOURCE.read_bytes()).hexdigest() != ENV_SHA:
        raise ValueError("Unexpected upstream search environment revision")
    packages = STAGE / "packages"
    sys.path.insert(0, str(packages))
    sys.path.append(str(ROOT / "tmp/webshop-pilot/packages"))
    jdk = packages / "jdk4py/java-runtime"
    if jdk.exists():
        os.environ["JAVA_HOME"] = str(jdk)
        os.environ["PATH"] = os.pathsep.join(
            [str(jdk / "bin"), str(jdk / "bin/server"), os.environ["PATH"]]
        )
    spec = spec_from_file_location("mage_search_env", SOURCE)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def embed(client, text):
    # Use the same Polza client, transport retry policy and usage ledger as the actor.
    start = time.monotonic()
    record = dict(
        group_id=client.group_id,
        traveler=client.traveler,
        operation="search-embedding",
        category="tool",
        currency="RUB",
        model=MODEL,
    )
    client.trace.before("Embed search query", category="model")
    try:
        result = client._request("POST", "/embeddings", {"model": MODEL, "input": text})
    except ProviderError as error:
        client._record_usage(
            dict(
                record,
                request_status="failed",
                cost_rub=None,
                total_tokens=None,
                error=str(error),
                latency_seconds=time.monotonic() - start,
            )
        )
        raise
    usage = result.get("usage") or {}
    client._record_usage(
        dict(
            record,
            request_status="completed",
            provider_model=result.get("model"),
            request_id=result.get("id"),
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=0,
            total_tokens=usage.get("total_tokens"),
            cost_rub=usage.get("cost_rub", usage.get("cost")),
            latency_seconds=time.monotonic() - start,
        )
    )
    if result.get("model") not in {
        MODEL,
        "text-embedding-qwen3-8b",
        "Qwen/Qwen3-Embedding-8B",
    }:
        raise ValueError("Unexpected embedding model")
    import numpy as np

    vec = np.asarray([result["data"][0]["embedding"]], dtype=np.float32)
    if vec.shape != (1, 4096) or not np.isfinite(vec).all() or not np.any(vec):
        raise ValueError("Invalid Qwen query vector")
    return vec


def build_env(mod):
    # Verify the pinned index bytes before upstream pickle deserialization.
    check_files()
    import jnius_config

    (jar,) = (STAGE / "packages/pyserini/resources/jars").glob("anserini-*-fatjar.jar")
    jnius_config.set_classpath(str(jar))
    jnius_config.add_options("-Xmx1g")
    from jnius import autoclass
    import faiss

    class Lucene:
        # Same Java implementation and overloads as Pyserini's LuceneSearcher.
        def __init__(self, path):
            self.searcher = autoclass("io.anserini.search.SimpleSearcher")(path)

        def search(self, query, k):
            return self.searcher.search(query, k)

        def doc(self, docid):
            doc = self.searcher.doc(str(docid))
            return None if doc is None else SimpleNamespace(raw=lambda: doc.get("raw"))

    class Environment(mod.BrowseCompPlusEnv):
        def _init_lucene_searcher(self, index_path):
            self._lucene_searcher = Lucene(index_path)

        def embedding_search(self, query, k=None):
            client = WORKER.client
            vec = client._with_retries(embed, client, self._query_prefix + query)
            faiss.omp_set_num_threads(mod.FAISS_NUM_THREADS)
            _, indices = self._faiss_index.search(vec, k or self.search_top_k)
            rows = []
            for idx in indices[0]:
                if idx < 0:
                    continue
                docid = str(self._faiss_lookup[idx])
                with self._lucene_lock:
                    doc = self._lucene_searcher.doc(docid)
                    if doc is None:
                        raise ValueError("Dense result missing from Lucene")
                    text = json.loads(doc.raw()).get("contents", "")
                rows.append(
                    dict(docid=docid, snippet=self._extract_snippet(text, query))
                )
            return json.dumps(rows, ensure_ascii=False, indent=2)

    env = Environment(
        bm25_index_path=str(STAGE / "bm25"),
        faiss_index_glob=str(STAGE / "qwen3-embedding-8b/corpus.*.pkl"),
        embed_api_url="https://polza.ai/api/v1/embeddings",
    )
    count = env._lucene_searcher.searcher.get_total_num_docs()
    if (
        count != env._faiss_index.ntotal
        or count != len(set(env._faiss_lookup))
        or env._faiss_index.d != 4096
    ):
        raise ValueError("Search index coverage mismatch")
    return env
