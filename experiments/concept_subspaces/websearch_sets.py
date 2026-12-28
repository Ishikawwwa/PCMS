"""Use PCMS concept set operations in the frozen semantic discovery protocol."""

from .lab_trace import atomic_json, read_json
from .linked_recall import routing_input
from .semantic_discovery import scan
from .set_recall import VERIFY, extract, plan, render, resolve, valid_size
from .websearch_actor import BUDGET
from .websearch_linked import audit_input
from .websearch_replay import records, snapshot_hash
from .websearch_semantic import SemanticReader

PROTOCOL = "historical-concept-sets-v2"
EVENT = "PCMS concept set operations"
HYPOTHESIS = (
    "Linked recall selected similar facts about one clue while other candidates "
    "and unresolved conditions disappeared. Build condition sets over subject IDs, "
    "distinguish missing evidence from contradictory evidence and expose the "
    "intersection and missing links in the same initial PCMS allowance."
)
EXPECTED = (
    "Retain all five linked-recall successes and recover at least two for >=7/11. "
    "For at least two recoveries trace a displayed missing link to a subsequent "
    "lookup or a supported intersection to a cited origin. Preserve all frozen "
    "archives, model route, hybrid tool, actor, 30 moves, 1024-token PCMS context, "
    "five pins and three historical passages. Report costs and failures separately. "
    "Development evidence only."
)


def identity(index, previous):
    return snapshot_hash([PROTOCOL, index.identity, previous, BUDGET])


class SetReader(SemanticReader):
    def project(self, previous, router, measure):
        index = self.index
        key = identity(index, previous)
        path = self.path.with_name("concept-sets.json")
        pending = self.path.with_name("set-input.json")
        saved = read_json(path)
        if not saved:
            data = read_json(pending)
            if not data:
                scan(self.query, index.rows, self.judge, index.scores, index.checkpoint)
                candidates = routing_input(
                    self.query, index.rows, index.entries, index.scores, self.judge
                )
                if not candidates:
                    raise ValueError("No archived source observations for concept sets")
                self.trace.before("Bind conditions to subjects", category="memory")
                selected, instruction = extract(self.query, candidates, router)
                data = {
                    "identity": key,
                    "candidates": candidates,
                    "selected": selected,
                    "instruction": instruction,
                }
                atomic_json(pending, data)
            if data["identity"] != key:
                raise ValueError("Different concept set input")
            view = resolve(self.query, data["candidates"], data["selected"], self.judge)
            context = render(previous, data["candidates"], view, measure, BUDGET)
            saved = {
                **data,
                "sets": view,
                "plan": plan(view),
                "context": context,
                "tokens": measure(context),
            }
            atomic_json(path, saved)
        if saved["identity"] != key or saved["tokens"] > BUDGET:
            raise ValueError("Different concept set checkpoint")
        verify_projection(
            saved, self.query, previous, measure, saved["sets"]["judgments"]
        )
        self.trace.emit("memory", EVENT, **saved)
        return saved["context"]


def verify_projection(saved, query, previous, measure, judgments):
    if not valid_size(saved["selected"], saved["instruction"]):
        raise ValueError("Unexpected memory instruction or evidence count")
    view = resolve(
        query, saved["candidates"], saved["selected"], lambda *a, **kw: judgments
    )
    context = render(previous, saved["candidates"], view, measure, BUDGET)
    if (
        view != saved["sets"]
        or plan(view) != saved["plan"]
        or context != saved["context"]
        or measure(context) != saved["tokens"]
        or measure(context) > BUDGET
    ):
        raise ValueError("Invalid concept set projection")
    return context


def audit(folder, snapshot, archive):
    from tokenizers import Tokenizer

    from constraint_memory.config import verify_tokenizer

    from .run_live import ROOT

    saved = read_json(folder / "concept-sets.json")
    candidates = audit_input(
        folder, snapshot, archive, saved, PROTOCOL, saved["instruction"], EVENT
    )
    tokenizer = Tokenizer.from_file(str(verify_tokenizer(ROOT)[0]))

    def measure(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    judgments, inputs = {}, {}
    payload = None
    for event in records(folder / "timeline.jsonl"):
        if event["title"] == EVENT:
            break
        if event["title"] == "Jev relevance request":
            payload = event["data"]["payload"]
        if event["title"] == "Jev relevance response":
            for key, answer in event["data"]["result"]["answers"].items():
                if payload["questions"][key]["instructions"] == VERIFY.format(id=key):
                    if payload["state"]["query"] != snapshot["query"]:
                        raise ValueError("Different membership query")
                    inputs[key] = payload["state"]["evidence"][key]
                    judgments[key] = answer["noul"]

    def check_inputs(query, focus, checks, *, question):
        if inputs != checks or question != VERIFY:
            raise ValueError("Mismatched membership evidence")
        return judgments

    resolve(snapshot["query"], candidates, saved["selected"], check_inputs)
    return verify_projection(
        saved, snapshot["query"], snapshot["context"], measure, judgments
    )
