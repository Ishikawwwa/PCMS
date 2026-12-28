"""One read-time relational projection over the same frozen, direct PCMS sets."""

import json

from .lab_trace import atomic_json, read_json
from .relational_sets import EDGE, FACT, instruction, pack, path_input, project, propose
from .semantic_discovery import sources
from .set_recall import plan
from .websearch_actor import BUDGET
from .websearch_replay import records, snapshot_hash
from .websearch_sets import SetReader
from .websearch_sets import audit as audit_direct

PROTOCOL = "historical-relational-sets-v1"
EVENT = "PCMS relational intersections"
HYPOTHESIS = (
    "Strict sets lost facts when a condition concerned a related owner or the "
    "subject was named in a different record. Join through one source-backed "
    "role or explicit identity continuation. Require separate Jev validation "
    "of both the relationship and applicability to the original condition."
)
EXPECTED = (
    "Reach at least 5/11 (target 5–6) versus 3/11 on strict sets. Verify at "
    "least six new, unique subject-condition memberships over the same live direct "
    "projection. At least three questions must gain a path and show two or more "
    "supported conditions for one subject via that path. Check which paths reached "
    "the initial actor context and inspect cited origins. Keep all frozen inputs, "
    "actor, route, scorer, 30 moves and 1024-token context fixed. Report losses, "
    "runtime and unpriced costs. Development evidence only."
)


def build(query, direct, rows, scores):
    observed = {
        k: {"kind": "source", "origin": r["docid"], "text": r["text"]}
        for k, r in rows.items()
    }
    return path_input(
        query,
        direct["selected"],
        direct["sets"],
        direct["candidates"],
        observed,
        scores,
    )


def projection(key, previous, direct, data, proposed, judge, measure):
    view = project(direct["sets"], data, proposed, judge)
    context = pack(previous, direct["candidates"], data, view, measure, BUDGET)
    if measure(context) > BUDGET:
        raise ValueError("Exceeded memory allowance")
    return {
        "identity": key,
        "proposed": proposed,
        "sets": view,
        "plan": plan(view),
        "candidates": {**direct["candidates"], **data["sources"]},
        "context": context,
        "tokens": measure(context),
    }


def identity(direct, data):
    return snapshot_hash([PROTOCOL, direct, data, BUDGET])


class RelationalReader(SetReader):
    def project(self, previous, router, measure, *, relation_router):
        super().project(previous, router, measure)
        direct = read_json(self.path.with_name("concept-sets.json"))
        data = build(self.query, direct, self.index.rows, self.index.scores)
        key = identity(direct, data)
        final = self.path.with_name("relational-sets.json")
        pending = self.path.with_name("relation-input.json")
        saved = read_json(final)
        request = read_json(pending)
        if not request:
            if saved:
                raise ValueError("Missing relation input")
            self.trace.before("Propose relationships", category="memory")
            request = {"identity": key, "proposed": propose(data, relation_router)}
            atomic_json(pending, request)
        if request["identity"] != key:
            raise ValueError("Different relation input")

        def replay(q, focus, checks, *, question):
            return saved["sets"]["path_judgments"][
                "edge" if question == EDGE else "fact"
            ]

        result = projection(
            key,
            previous,
            direct,
            data,
            request["proposed"],
            replay if saved else self.judge,
            measure,
        )
        if saved is not None and saved != result:
            raise ValueError("Invalid relational projection")
        if saved is None:
            atomic_json(final, result)
        self.trace.emit("memory", EVENT, **result)
        return result["context"]


def audit(folder, snapshot, archive):
    from tokenizers import Tokenizer

    from constraint_memory.config import verify_tokenizer

    from .run_live import ROOT

    audit_direct(folder, snapshot, archive)
    direct = read_json(folder / "concept-sets.json")
    data = build(
        snapshot["query"],
        direct,
        sources(archive["entries"]),
        read_json(folder / "semantic-index.json")["scores"],
    )
    key = identity(direct, data)
    saved = read_json(folder / "relational-sets.json")
    proposed = saved["proposed"]
    if read_json(folder / "relation-input.json") != {
        "identity": key,
        "proposed": proposed,
    }:
        raise ValueError("Relation input mismatch")
    if data["subjects"]:
        call = list(records(folder / "relation-router" / "author_calls.jsonl"))[-1]
        if (
            call["messages"][0]["content"] != instruction(proposed["limit"])
            or json.loads(call["messages"][1]["content"]) != data
            or json.loads(call["response"]) != {"paths": proposed["paths"]}
        ):
            raise ValueError("Untraceable relation proposal")
    evidence = {EDGE: {}, FACT: {}}
    judgments = {EDGE: {}, FACT: {}}
    for event in records(folder / "timeline.jsonl"):
        if event["title"] == EVENT:
            if event["data"].get("context") != saved["context"]:
                raise ValueError("Different recorded relational context")
            break
        if event["title"] == "Jev relevance request":
            payload = event["data"]["payload"]
        if event["title"] == "Jev relevance response":
            for idx, value in event["data"]["result"]["answers"].items():
                for question in (EDGE, FACT):
                    if payload["questions"][idx]["instructions"] == question.format(
                        id=idx
                    ):
                        if payload["state"]["query"] != snapshot["query"]:
                            raise ValueError("Different relation query")
                        evidence[question][idx] = payload["state"]["evidence"][idx]
                        judgments[question][idx] = value["noul"]
    else:
        raise ValueError("Missing relational memory event")

    def replay(q, focus, checks, *, question):
        if evidence[question] != checks:
            raise ValueError("Different relationship evidence")
        return judgments[question]

    tokenizer = Tokenizer.from_file(str(verify_tokenizer(ROOT)[0]))
    rebuilt = projection(
        key,
        snapshot["context"],
        direct,
        data,
        proposed,
        replay,
        lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids),
    )
    if saved != rebuilt:
        raise ValueError("Invalid relational evidence")
    return saved["context"]
