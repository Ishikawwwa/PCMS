"""Verify the frozen two-source screen with saved inputs and a local scorer."""
import json
import re
import sys
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.concept_subspaces import corroborated_answers as compare
from experiments.concept_subspaces import run_entity_screen as screen
from experiments.concept_subspaces import run_matrix as rm
from experiments.concept_subspaces.lab_trace import read_json as read
from experiments.concept_subspaces.websearch_actor import passages, score
from experiments.concept_subspaces.websearch_replay import records

RUN = ROOT / "runs" / "concept-subspaces-lab-websearch-20261224-101330-paired-sources"


def one(events, name):
    (data,) = [e["data"] for e in events if e["title"] == name]
    return data


def norm(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def audit_case(row, judge):
    folder = RUN / f"task-{row['id']}"
    timeline = list(records(folder / "timeline.jsonl"))
    decision = one(timeline, "Two-source comparison")
    ranking = one(timeline, "Candidate ranking")
    state = read(folder / "step-0.json")
    snapshot = read(folder / "snapshot.json")
    archive = read(folder / "archive.json")
    assert snapshot["context"] == state["prior"]
    table = state["challenge"]["ranking"]
    assert table == ranking["rows"]
    evidence = {
        pid: {"docid": item["docid"], "quote": item["text"]}
        for pid, item in archive["entries"].items()
        if item["kind"] == "source"
    }
    for doc, text in state["docs"].items():
        evidence.update(passages(doc, text))
    candidates = [
        dict(subject=g["subject"], answer=g["answer"], value_ids=g["values"],
             refs={pid: evidence[pid] for pid in g["passages"]})
        for g in table
    ]
    first = decision["initial"]
    last = decision["winner"]
    assert {"turn": 0, **compare.compare(candidates, table, first)} == decision
    assert last == ranking["winner"]
    assert table[last]["answer"] == state["answer"] == ranking["submitted"]
    final = one(timeline, "Question scored")
    assert final["answer"] == state["answer"]
    assert [final["answer"]] == [x["answer"] for x in read(folder / "results.json")]
    # Check that every transient failure was handled inside a completed Jev call.
    pending = False
    retries = 0
    for event in timeline:
        if event["title"] == "Jev relevance request":
            assert not pending
            pending = True
        elif event["title"] == "Retrying transient Polza failure":
            assert pending and event["data"]["operation"] == "system-one"
            retries += 1
        elif event["title"] == "Jev relevance response":
            assert pending
            pending = False
    assert not pending
    ledger = list(records(folder / "usage.jsonl"))
    assert retries == sum(x["request_status"] == "failed" for x in ledger)
    actor = []
    for call in records(folder / "author_calls.jsonl"):
        text = call["messages"][-1]["content"]
        prompt = json.loads(text)
        assert prompt["PCMS"] == snapshot["context"]
        assert prompt["current_question"] == snapshot["query"]
        actor.append(text)
    reviewer = [call["messages"][-1]["content"]
                for call in records(folder / "matrix-review" / "author_calls.jsonl")]
    # Reference text is confined to this post-run audit.
    gold = row["answers"][-1]
    ref = judge.extract_exact_answer(gold)
    hits = [j for j, g in enumerate(table) if score(
        judge, dict(answer=g["answer"], history=[], citations=[]), gold
    )["passed"]]
    assert (last in hits) == final["passed"]
    return dict(
        id=row["id"], reference=ref, proposal_count=len(table),
        passing_proposals=hits, pre_comparison=decision["candidates"][first],
        pre_pass=first in hits, final=decision["candidates"][last],
        changed=decision["changed"], passed=last in hits, exact=final["exact"],
        steps=final["steps"], retries=retries,
        known_rub=round(sum(x["cost_rub"] or 0 for x in ledger), 8),
        literal_reference={
            k: sum(norm(ref) in norm(t) for t in texts)
            for k, texts in {
                "archived_documents": archive["docs"].values(),
                "current_documents": state["docs"].values(),
                "actor_prompts": actor,
                "review_prompts": reviewer,
            }.items()
        },
    )


def main():
    if not __debug__:
        raise RuntimeError("Run with verification assertions enabled")
    manifest = read(RUN / "manifest.json")
    base = RUN.parent / manifest["replay_from"]
    old = read(base / "manifest.json")
    assert manifest["actor_protocol"] == screen.CORROBORATED
    rm.check_match(old, {**manifest, "task_ids": old["task_ids"],
                         "total_tasks": old["total_tasks"]})
    for filename, digest in manifest["source_sha256"].items():
        path = RUN.parent / ".source-archives" / RUN.name / filename
        if not path.exists():
            path = ROOT / "experiments/concept_subspaces" / filename
        assert sha256(path.read_bytes()).hexdigest() == digest
    judge = rm.runner.load_source()
    all_rows = rm.runner.cohort(rm.runner.dataset(), old["task_ids"])
    baseline, _ = rm.rescore(base, all_rows, judge)
    misses, prior = screen.partition(old["task_ids"], baseline)
    assert misses == manifest["screen_ids"] == manifest["task_ids"]
    assert prior == manifest["retention_ids"] and not manifest["retention_unlocked"]
    assert {d.name for d in RUN.glob("task-*")} == {f"task-{x}" for x in misses}
    rows = [row for row in all_rows if row["id"] in misses]
    frozen, hashes = rm.freeze(base, RUN, rows, write=False)
    assert all(manifest[k] == v for k, v in hashes.items())
    passed, exact = rm.rescore(RUN, frozen, judge)
    summary = read(RUN / "search-summary.json")
    trial = screen.Screen(base, corroborated=True)
    trial.misses = rows
    trial.identity = rm.snapshot_hash(manifest["source_sha256"])
    gate = trial.verify_screen(RUN, judge, summary["taskRows"])
    assert read(RUN / "recovery-gate.json") == gate
    assert not gate["check_retention"]
    result = read(RUN / "entity-screen.json")
    assert passed == result["passed"] == gate["recovered"] and exact == result["exact"]
    costs = {"qualified": result["accuracy_target"]}
    rm.check_replay_cost(RUN, costs)
    assert all(result[k] == v for k, v in costs.items())
    tasks = [audit_case(row, judge) for row in rows]
    ledger = [x for path in RUN.glob("*/usage.jsonl") for x in records(path)]
    errors = [x for x in ledger if x["request_status"] == "failed"]
    assert len(errors) == sum(x["retries"] for x in tasks)
    times = [datetime.fromisoformat(x["at"]) for x in records(RUN / "timeline.jsonl")]
    audit = dict(
        run=RUN.name, **result,
        active_seconds=summary["elapsed"],
        seconds_from_registration=(max(times) - min(times)).total_seconds(),
        actions=summary["actions"], rejected=summary["rejected"], timeouts=summary["timeouts"],
        requests=len(ledger), errors=Counter(x["error"] for x in errors),
        unsent_zero_cost=sum(x.get("request_sent") is False and x.get("cost_rub") == 0
                            for x in errors),
        unpriced_errors=Counter(x["error"] for x in errors if x["cost_rub"] is None),
        costs_by_operation={op: round(sum(x["cost_rub"] or 0 for x in ledger
                                         if x["operation"] == op), 8)
                            for op in sorted({x["operation"] for x in ledger})},
        proposal_count=sum(x["proposal_count"] for x in tasks),
        passing_proposal_count=sum(len(x["passing_proposals"]) for x in tasks),
        reachable=[x["id"] for x in tasks if x["passing_proposals"]],
        before_comparison=[x["id"] for x in tasks if x["pre_pass"]],
        gains=[x["id"] for x in tasks if x["passed"] and not x["pre_pass"]],
        losses=[x["id"] for x in tasks if x["pre_pass"] and not x["passed"]],
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    (HERE / "audit.json").write_text(
        json.dumps({**audit, "tasks": tasks}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
