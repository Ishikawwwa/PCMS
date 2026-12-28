"""Historical adapter. Index the existing writer journal before reading any final."""

from itertools import islice

from .concept_identity import linked_catalog
from .indexed_memory import EVENT
from .indexed_recall import pack, retrieve, route
from .lab_trace import atomic_json, read_json
from .live_memory import ConceptMemory, Evidence
from .overlap import canonical, excerpt
from .semantic_discovery import sources
from .subspace_index import SubspaceIndex, digest
from .subspace_writer import index_sources
from .websearch_actor import BUDGET
from .websearch_memberships import label_calls
from .websearch_overlap import PROTOCOL as CONTROL
from .websearch_overlap import checkpoints
from .websearch_replay import records, snapshot_hash
from .websearch_semantic import SemanticReader

PROTOCOL = "historical-persistent-subspaces-v1"
HYPOTHESIS = (
    "The 6/11 overlap control narrowed the passages before comparing evidence. "
    "Two relevant facts in different passages may point to a common subject. "
    "Preserve confirmed links, index missing ownership from the same raw sources "
    "without the final question, and verify the requirements "
    "for each candidate using Jev. Keep the final actor and later tools fixed."
)
EXPECTED = (
    "Score at least 7/11, retain all six passes and recover at least one final "
    "citing a source from a complete, verified multi-passage owner intersection "
    "delivered in the initial prompt. Report exact answers, time, known costs, "
    "unknown charges and owner coverage. This is a development comparison."
)


class _JournalView(ConceptMemory):
    """The read-only part of ConceptMemory with a bounded journal instead of a path."""

    def __init__(self, history):
        self.events, self.records, self.aliases = {}, [], []
        for entry in history:
            self._apply(Evidence(**entry["event"]), entry["extraction"])


def import_history(journal, archive):
    """No current question, final decisions or reference answers enter this function."""
    history = list(islice(journal, archive["turns"]))
    catalog = linked_catalog(history, archive)
    # Use the same write validation as the original store, without reading a later event.
    memory = _JournalView(history)
    links = {
        rid: ids for item in catalog.values() for rid, ids in item["records"].items()
    }
    text = {k: r["text"] for k, r in sources(archive["entries"]).items()}
    return SubspaceIndex.from_snapshot(
        memory.snapshot(), memory.aliases, sources=text, links=links
    )


def register(control, manifest, out, *, write=False):
    old = read_json(control / "manifest.json")
    if old["status"] != "complete" or old["actor_protocol"] != CONTROL:
        raise ValueError("Expected the completed overlap control")
    for key in (
        "replay_from",
        "task_ids",
        "snapshot_sha256",
        "archive_sha256",
        "model",
        "route",
        "workers",
        "search",
        "memory_tokens",
        "pcms_read_mode",
        "temperature",
        "seed",
        "max_steps",
        "actor_output_limit",
        "actor_thinking",
        "embedding_model",
        "jev_model",
        "index_sha256",
        "dataset_sha256",
        "search_env_sha256",
        "author_commit",
    ):
        if old[key] != manifest[key]:
            raise ValueError("Changed historical input: " + key)
    for name, value in old["source_sha256"].items():
        # Registration has evolved alongside the runner. Match the same exclusions
        # as websearch_progress.register and pin both versions on resume.
        if (
            name not in ("run_websearch.py", "websearch_progress.py")
            and manifest["source_sha256"].get(name) != value
        ):
            raise ValueError("Control dependency changed: " + name)
    hashes = {}
    for task in old["task_ids"]:
        folder = out / f"task-{task}"
        for name in ("snapshot", "archive"):
            file = folder / (name + ".json")
            if (
                file.read_bytes() != (control / folder.name / file.name).read_bytes()
                or snapshot_hash(read_json(file)) != old[name + "_sha256"][str(task)]
            ):
                raise ValueError("Frozen historical input changed")
        src = control.parent / old["replay_from"] / folder.name / "pcms_memory.jsonl"
        index = import_history(records(src), read_json(folder / "archive.json"))
        path = folder / "subspaces.json"
        hashes[str(task)] = digest(index.export())
        if write and not path.exists():
            index.save(path)
        SubspaceIndex.load(path, hashes[str(task)])
    if not write and hashes != manifest.get("subspaces_sha256"):
        raise ValueError("Index provenance changed")
    manifest.update(
        case="Progressive Web Search · Persistent subspaces",
        actor_protocol=PROTOCOL,
        progress_from=control.name,
        persistent_subspaces=True,
        subspaces_sha256=hashes,
        hypothesis=HYPOTHESIS,
        expected_results=EXPECTED,
    )


def load_index(folder):
    manifest = read_json(folder.parent / "manifest.json")
    expected = manifest["subspaces_sha256"][folder.name.removeprefix("task-")]
    return SubspaceIndex.load(folder / "subspaces.json", expected), expected


def ingest(folder, idx, archive, call, *, write=False, progress=None):
    origins = {k: archive[k]["docid"] for k in idx.text}
    coverage = index_sources(idx, origins, call, progress)
    path = folder / "indexed-sources.json"
    if write and not path.exists():
        idx.save(path)
    SubspaceIndex.load(path, digest(idx.export()))
    return coverage


def project(
    idx,
    query,
    previous,
    archive,
    call,
    judge,
    measure,
    progress=None,
    *,
    allow_unbound=False,
    independent=False,
):
    groups = route(query, idx, call, allow_unbound=allow_unbound)
    view = retrieve(
        idx, query, groups, judge, progress=progress, independent=independent
    )

    def render(k):
        row = archive[k]
        if row["kind"] != "source" or row["text"] != idx.text[k]:
            raise ValueError("Invalid source link")
        return excerpt(k, {**row, "origin": row["docid"]})

    return pack(view, render, measure, BUDGET, previous)


class PersistentReader(SemanticReader):
    def project(self, previous, router, measure):
        folder = self.path.parent
        idx, h = load_index(folder)
        key = snapshot_hash([PROTOCOL, self.index.identity, previous, h, BUDGET])
        self.trace.before("Resolve persistent subspaces", category="memory")
        call, unused = label_calls(folder, router)
        judge = checkpoints(folder, key, self.judge)

        def progress(done, total):
            self.trace.emit(
                "retrieval",
                "Membership coverage",
                stage="Checking uncovered requirements",
                completed=done,
                total=total,
            )

        def indexing(done, total):
            self.trace.emit(
                "retrieval",
                "Membership coverage",
                stage="Indexing prior sources",
                completed=done,
                total=total,
            )

        coverage = ingest(
            folder, idx, self.index.entries, call, write=True, progress=indexing
        )
        self.trace.emit("memory", "Persistent source index", **coverage)
        result = project(
            idx,
            self.query,
            previous,
            self.index.entries,
            call,
            judge,
            measure,
            progress,
        )
        result["coverage"] = coverage
        path = folder / "indexed-recall.json"
        if unused or path.exists() and read_json(path) != result:
            raise ValueError("Indexed recall changed on recovery")
        if not path.exists():
            atomic_json(path, result)
        if result["discovery"]:
            if self.index.scores and self.index.scores != result["discovery"]:
                raise ValueError("Different archived evidence scores")
            self.index.scores.update(result["discovery"])
            self.index.checkpoint(self.index.scores)
        self.trace.emit("memory", EVENT, **result)
        return result["context"]


def audit(folder, snapshot, archive):
    """Regenerate the delivered context from saved Qwen and Jev responses only."""
    from tokenizers import Tokenizer

    from constraint_memory.config import verify_tokenizer

    from .run_live import ROOT

    idx, _ = load_index(folder)
    values = {}
    pending = None
    for event in records(folder / "timeline.jsonl"):
        if event["title"] == EVENT:
            saved = event["data"]
            break
        if event["title"] == "Jev relevance request":
            pending = event["data"]["payload"]
        elif event["title"] == "Jev relevance response":
            answers = event["data"]["result"]["answers"]
            if pending is None or answers.keys() != pending["questions"].keys():
                raise ValueError("Unpaired indexed verification")
            state = pending["state"]
            for k, answer in answers.items():
                values[
                    state["query"],
                    state["concept"],
                    k,
                    state["evidence"][k],
                    pending["questions"][k]["instructions"],
                ] = answer["noul"]
            pending = None
    else:
        raise ValueError("Missing indexed retrieval trace")

    def replay(q, scope, items, *, question):
        try:
            return {
                k: values[q, scope, k, text, question.format(id=k)]
                for k, text in items.items()
            }
        except KeyError:
            raise ValueError("Untraceable indexed verification") from None

    call, unused = label_calls(folder)
    coverage = ingest(folder, idx, archive["entries"], call)
    tokenizer = Tokenizer.from_file(str(verify_tokenizer(ROOT)[0]))
    result = project(
        idx,
        snapshot["query"],
        snapshot["context"],
        archive["entries"],
        call,
        replay,
        lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids),
    )
    result["coverage"] = coverage
    if unused or result != saved or result != read_json(folder / "indexed-recall.json"):
        raise ValueError("Changed indexed retrieval")
    return result["context"]


def attribution(folder):
    result = read_json(folder / "indexed-recall.json")
    citations = read_json(folder / "step-0.json")["citations"]
    entries = read_json(folder / "archive.json")["entries"]
    delivered = [b for b in result["delivered"] if len(b["ids"]) > 1]
    cited = []
    for b in delivered:
        for key in b["ids"]:
            source = entries[key]
            if any(
                c["docid"] == source["docid"]
                and canonical(c["quote"]) == canonical(source["text"])
                for c in citations
            ):
                cited.append(key)
    coverage = result["coverage"]
    return {
        "cited": sorted(set(cited)),
        "delivered": delivered,
        "owned": coverage["previous"] + coverage["assigned"],
        "sources": coverage["previous"] + coverage["examined"],
        "checks": result["checked"],
        "expanded": result["expanded"],
    }
