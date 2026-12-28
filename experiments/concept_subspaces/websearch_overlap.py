"""Use shared original observations as the only initial memory projection."""

from .lab_trace import atomic_json, read_json
from .linked_recall import routing_input
from .overlap import check, classify, pack, retrieve
from .semantic_discovery import scan, sources
from .websearch_actor import BUDGET
from .websearch_replay import records, snapshot_hash
from .websearch_semantic import PROTOCOL as INDEX_PROTOCOL
from .websearch_semantic import SemanticReader

PROTOCOL = "historical-overlap-v1"
EVENT = "PCMS overlapping subspaces"
HYPOTHESIS = (
    "In the relational run 17 of 25 proposed paths failed structural checks. "
    "Index original observations under multiple concepts. Use Jev to match "
    "query concepts and check complementary records. Pack original excerpts "
    "without asking Qwen to construct or explain relationships."
)
EXPECTED = (
    "Reach at least 6/11 and retain all five relational-control successes. "
    "On at least one recovered question, verify that both members of a Jev-approved "
    "shared group reached the actor and that it cited a source from that group. "
    "Count exact matches separately. Verify all snapshots, archives, actor prompts, "
    "1024-token limit and released scores. Report time, costs and missing charges. "
    "A citation is evidence of use, not proof of causal attribution."
)


def build(key, query, previous, pool, labels, discovery, judge, measure):
    view = retrieve(query, pool, labels["tags"], judge, discovery)
    context, selected = pack(previous, pool, view, measure, BUDGET)
    if measure(context) > BUDGET:
        raise ValueError("Exceeded memory allowance")
    return {
        "identity": key,
        "view": view,
        "selected": selected,
        "context": context,
        "tokens": measure(context),
    }


def checkpoints(directory, key, judge):
    path = directory / "overlap-checks.json"
    saved = read_json(path, {"identity": key, "scores": {}})
    if saved["identity"] != key:
        raise ValueError("Different overlap retrieval input")

    def checked(q, concept, items, *, question):
        digest = snapshot_hash([q, concept, items, question])
        cache = saved["scores"]
        if digest not in cache:
            result = check(q, concept, items, judge, question)
            cache[digest] = result
            atomic_json(path, saved)
        return cache[digest]

    return checked


def key_for(index, previous):
    return snapshot_hash([PROTOCOL, index, previous, BUDGET])


class OverlapReader(SemanticReader):
    def project(self, previous, router, measure):
        directory = self.path.parent
        idx = self.index
        key = key_for(idx.identity, previous)
        scan(self.query, idx.rows, self.judge, idx.scores, idx.checkpoint)
        checked = checkpoints(directory, key, self.judge)
        pool = routing_input(self.query, idx.rows, idx.entries, idx.scores, checked)
        if not pool:
            raise ValueError("No archived source observations")
        label_file = directory / "overlap-labels.json"
        final = directory / "overlap-recall.json"
        labels = read_json(label_file)
        if labels is None:
            if final.exists():
                raise ValueError("Missing overlap index")
            self.trace.before("Index observations under concepts", category="memory")
            calls = 0

            def invoke(*args, **kw):
                nonlocal calls
                calls += 1
                return router.run(*args, **kw)

            tags = classify(self.query, pool, invoke)
            labels = {"identity": key, "ids": list(pool), "tags": tags, "calls": calls}
            atomic_json(label_file, labels)
        if labels["identity"] != key or labels["ids"] != list(pool):
            raise ValueError("Different overlap observation pool")
        saved = read_json(final)
        result = build(
            key, self.query, previous, pool, labels, idx.scores, checked, measure
        )
        if saved is not None and saved != result:
            raise ValueError("Invalid overlap checkpoint")
        if saved is None:
            atomic_json(final, result)
        self.trace.emit("memory", EVENT, **result, observations=pool)
        return result["context"]


def audit(folder, snapshot, archive):
    """Reconstruct the read from original passages and recorded model responses."""
    from tokenizers import Tokenizer

    from constraint_memory.config import verify_tokenizer

    from .run_live import ROOT

    query, previous = snapshot["query"], snapshot["context"]
    index = read_json(folder / "semantic-index.json")
    rows = sources(archive["entries"])
    index_id = snapshot_hash([INDEX_PROTOCOL, snapshot_hash(archive), query])
    key = key_for(index_id, previous)
    if index["identity"] != index_id or rows.keys() != index["scores"].keys():
        raise ValueError("Different overlap source index")
    recorded = {}
    payload = None
    for event in records(folder / "timeline.jsonl"):
        if event["title"] == EVENT:
            projected = event["data"]
            break
        if event["title"] == "Jev relevance request":
            payload = event["data"]["payload"]
        if event["title"] == "Jev relevance response":
            state = payload["state"]
            for idx, answer in event["data"]["result"]["answers"].items():
                recorded[
                    (
                        state["query"],
                        state["concept"],
                        idx,
                        state["evidence"][idx],
                        payload["questions"][idx]["instructions"],
                    )
                ] = answer["noul"]
    else:
        raise ValueError("Missing overlap memory event")

    def replay(q, concept, items, *, question):
        try:
            return {
                k: recorded[(q, concept, k, v, question.format(id=k))]
                for k, v in items.items()
            }
        except KeyError:
            raise ValueError("Untraceable overlap judgment") from None

    scores = {}
    scan(query, rows, replay, scores, lambda *_: None)
    if scores != index["scores"]:
        raise ValueError("Different overlap discovery scores")
    pool = routing_input(query, rows, archive["entries"], scores, replay)
    labels = read_json(folder / "overlap-labels.json")
    calls = list(records(folder / "memory-router" / "author_calls.jsonl"))
    if (
        labels["identity"] != key
        or labels["ids"] != list(pool)
        or not 1 <= labels["calls"] <= len(calls)
    ):
        raise ValueError("Different overlap classification input")
    pending = calls[-labels["calls"] :]

    def route(prompt, instruction, *, response_schema):
        if not pending:
            raise ValueError("Missing overlap classification")
        call = pending.pop(0)
        if call["messages"] != [
            {"role": "system", "content": instruction},
            {"role": "user", "content": prompt},
        ]:
            raise ValueError("Different overlap classification prompt")
        return call["response"]

    if classify(query, pool, route) != labels["tags"] or pending:
        raise ValueError("Different observation labels")
    tokenizer = Tokenizer.from_file(str(verify_tokenizer(ROOT)[0]))
    rebuilt = build(
        key,
        query,
        previous,
        pool,
        labels,
        scores,
        replay,
        lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids),
    )
    if (
        rebuilt != read_json(folder / "overlap-recall.json")
        or projected["observations"] != pool
        or any(projected[k] != v for k, v in rebuilt.items())
    ):
        raise ValueError("Different shared observation projection")
    return rebuilt["context"]
