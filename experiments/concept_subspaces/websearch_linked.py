"""Memory-only treatment for the standard semantic discovery replay."""

import json

from .lab_trace import atomic_json, read_json
from .linked_recall import ROUTE, choose, render, routing_input
from .semantic_discovery import scan
from .websearch_actor import BUDGET
from .websearch_replay import records, snapshot_hash
from .websearch_semantic import SemanticReader

PROTOCOL = "historical-linked-recall-v1"
HYPOTHESIS = (
    "Earlier guesses anchored the initial lookup. Distinctive clues arrived late or "
    "disappeared when a new read replaced them. Before the first decision, bind two "
    "source-linked observations to an unresolved relation in the regular PCMS context. "
    "Keep this link visible while ordinary semantic reads change."
)
EXPECTED = (
    "Keep all five semantic and progress-aware passes, recover at least two misses "
    "and reach at least 7/11. On two recoveries trace the proposed link to a new "
    "lookup or a cited observation. Same frozen archives, Qwen route, full Jev scan, "
    "hybrid search, 1024-token PCMS context, 30 actions, five pins, three history "
    "passages and MAGE scorer. Report full charges, unknown calls and elapsed time. "
    "Development comparison only."
)


class LinkedReader(SemanticReader):
    def project(self, previous, router, measure):
        index = self.index
        path = self.path.with_name("linked-recall.json")
        identity = snapshot_hash([PROTOCOL, index.identity, previous, BUDGET])
        saved = read_json(path)
        if not saved:
            scan(self.query, index.rows, self.judge, index.scores, index.checkpoint)
            candidates = routing_input(
                self.query, index.rows, index.entries, index.scores, self.judge
            )
            if not candidates:
                raise ValueError("No observations for linked recall")
            self.trace.before("Link source evidence in PCMS", category="memory")
            selected = choose(self.query, candidates, router)
            context = render(previous, candidates, selected, measure, BUDGET)
            saved = {
                "identity": identity,
                "candidates": candidates,
                "selected": selected,
                "context": context,
                "tokens": measure(context),
            }
            atomic_json(path, saved)
        if saved["identity"] != identity or saved["tokens"] > BUDGET:
            raise ValueError("Different linked memory checkpoint")
        if (
            render(previous, saved["candidates"], saved["selected"], measure, BUDGET)
            != saved["context"]
        ):
            raise ValueError("Invalid linked memory projection")
        self.trace.emit("memory", "Source-linked PCMS recall", **saved)
        return saved["context"]


def audit_input(folder, snapshot, archive, saved, protocol, route, event_title):
    """Reconstruct the same candidate pool for either read-time projection."""
    from .linked_recall import SUPPLEMENT
    from .semantic_discovery import sources
    from .websearch_semantic import PROTOCOL as INDEX_PROTOCOL

    query = snapshot["query"]
    previous = snapshot["context"]
    index = read_json(folder / "semantic-index.json")
    source_id = snapshot_hash([INDEX_PROTOCOL, snapshot_hash(archive), query])
    if index["identity"] != source_id or saved["identity"] != snapshot_hash(
        [protocol, source_id, previous, BUDGET]
    ):
        raise ValueError("Mismatched memory input")
    entries = archive["entries"]
    scores = {}
    payload = None
    for event in records(folder / "timeline.jsonl"):
        if event["title"] == event_title:
            break
        if event["title"] == "Jev relevance request":
            payload = event["data"]["payload"]
        if event["title"] == "Jev relevance response":
            for key, value in event["data"]["result"]["answers"].items():
                if payload["questions"][key]["instructions"] == SUPPLEMENT.format(
                    id=key
                ):
                    if payload["state"]["evidence"][key] != entries[key]["text"]:
                        raise ValueError("Untraceable preview")
                    scores[key] = value["noul"]
    candidates = routing_input(
        query, sources(entries), entries, index["scores"], lambda *args, **kw: scores
    )
    calls = list(records(folder / "memory-router" / "author_calls.jsonl"))
    call = calls[-1]
    if (
        candidates != saved["candidates"]
        or call["messages"][0]["content"] != route
        or json.loads(call["messages"][1]["content"])
        != {"request": query, "observations": candidates}
        or json.loads(call["response"]) != saved["selected"]
    ):
        raise ValueError("Untraceable memory route")
    return candidates


def audit(folder, snapshot, archive):
    """Reconstruct the projected prior without reading reference answers."""
    from tokenizers import Tokenizer

    from constraint_memory.config import verify_tokenizer

    from .run_live import ROOT

    previous = snapshot["context"]
    saved = read_json(folder / "linked-recall.json")
    candidates = audit_input(
        folder, snapshot, archive, saved, PROTOCOL, ROUTE, "Source-linked PCMS recall"
    )
    tokenizer = Tokenizer.from_file(str(verify_tokenizer(ROOT)[0]))

    def measure(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    result = render(previous, candidates, saved["selected"], measure, BUDGET)
    if (
        result != saved["context"]
        or measure(result) != saved["tokens"]
        or measure(result) > BUDGET
    ):
        raise ValueError("Invalid memory context")
    return result
