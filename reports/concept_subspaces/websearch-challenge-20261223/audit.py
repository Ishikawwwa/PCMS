"""Read-only, post-run audit. Run from repository root with .venv Python."""

import json
import sys
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.concept_subspaces import run_matrix as rm
from experiments.concept_subspaces.websearch_actor import normalize, score
from experiments.concept_subspaces.websearch_challenge import probes
from experiments.concept_subspaces.websearch_replay import records

TRIAL = ROOT / "runs" / "concept-subspaces-lab-websearch-20261223-133635-challenge"
CONTROL = ROOT / "runs" / rm.read_json(TRIAL / "manifest.json")["replay_from"]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def summary(folder):
    ledger = [v for f in folder.glob("*/usage.jsonl") for v in records(f)]
    billed = sum((x["cost_rub"] or 0) for x in ledger)
    events = list(records(folder / "timeline.jsonl"))
    duration = (
        datetime.fromisoformat(events[-1]["at"])
        - datetime.fromisoformat(events[0]["at"])
    ).total_seconds()
    run = rm.read_json(folder / "progress.json")
    require(abs(run["known_rub"] - billed) < 0.00001, "Cost reconciliation")
    require(len(ledger) == run["requests"], "Call count mismatch")
    models = Counter(v["model"] for v in ledger if v["request_status"] == "completed")
    routes = Counter(
        v.get("provider")
        for f in folder.glob("*/transport_events.jsonl")
        for v in records(f)
        if v.get("provider")
    )
    return {
        "recorded_rub": billed,
        "unpriced": sum(x.get("cost_rub") is None for x in ledger),
        "seconds_wall": duration,
        "seconds_evaluation": run["elapsed"],
        "models": dict(models),
        "providers": dict(routes),
        "requests": len(ledger),
        "failed_attempts": sum(x["request_status"] == "failed" for x in ledger),
        "not_sent": sum(x.get("request_sent") is False for x in ledger),
        "cost_by_operation": {
            op: sum(x.get("cost_rub") or 0 for x in ledger if x["operation"] == op)
            for op in sorted({x["operation"] for x in ledger})
        },
        "rejected": run["rejected"],
        "actions": run["actions"],
        "timeouts": run["timeouts"],
    }


def inspect(row, scorer, origins):
    i = row["id"]
    folder = TRIAL / f"task-{i}"
    state = rm.read_json(folder / "step-0.json")
    query = row["questions"][-1]
    expected = row["answers"][-1]
    archive = rm.read_json(folder / "archive.json")
    snapshot = rm.read_json(folder / "snapshot.json")
    before = rm.final_record(CONTROL, i, row, scorer, final_only=True)
    require(snapshot["context"] == state["prior"], "Frozen starting context mismatch")
    require(
        len(state["history"]) <= 30 and state["pending"] is None,
        "Action limit or pending action",
    )
    calls = list(records(folder / "author_calls.jsonl"))
    for call in calls:
        payload = json.loads(call["messages"][-1]["content"])
        require(
            payload["PCMS"] == snapshot["context"]
            and payload["current_question"] == query,
            "Actor input mismatch",
        )
    require(
        json.loads(json.dumps(probes(archive["entries"], origins[i])))
        == state["local_winners"],
        "Unreproducible local winners",
    )
    docs = {**archive["docs"], **state["docs"]}
    seen = {
        h["argument"]
        for h in state["history"]
        if h["action"] == "get_document" and not h.get("error")
    }

    def citations(items):
        for ref in items:
            key = ref["docid"]
            require(key in archive["docs"] or key in seen, "Unopened citation")
            require(
                normalize(ref["quote"]) in normalize(docs[key]), "Incorrect citation"
            )
        return list(dict.fromkeys(r["docid"] for r in items))

    ch = state.get("challenge", {})
    first = ch.get("original", {})
    firstanswer = first.get("argument", "")
    firstscore = score(scorer, {**state, "answer": firstanswer}, expected)
    submitted = score(scorer, state, expected)
    report = state["history"][-1].get("review", {})
    cost = list(records(folder / "usage.jsonl"))
    targets = ch.get("probes", [])
    return {
        "id": i,
        "baseline": before["passed"],
        "baseline_rub": before["known_rub"],
        "baseline_unpriced": before["unpriced"],
        "first_answer": firstanswer,
        "first": firstscore["passed"],
        "first_exact": firstscore["exact"],
        "first_cites": citations(first.get("citations", [])),
        "final_answer": state["answer"],
        "passed": submitted["passed"],
        "exact": submitted["exact"],
        "cited": citations(state["citations"]),
        "role_options": len(ch.get("roles", {})),
        "probes": [{"query": p["query"], "hits": p["hits"]} for p in targets],
        "opened_after_first": [
            h["argument"]
            for h in state["history"][ch.get("first_step", 31) - 1 :]
            if h["action"] == "get_document" and not h.get("error")
        ],
        "steps": len(state["history"]),
        "actor_calls": len(calls),
        "review": report,
        "known_rub": sum(x["cost_rub"] or 0 for x in cost),
        "unpriced": sum(x["cost_rub"] is None for x in cost),
    }


def main():
    manifest = rm.read_json(TRIAL / "manifest.json")
    hashes = manifest["source_sha256"]
    for filename, digest in hashes.items():
        require(
            sha256(
                (ROOT / "experiments/concept_subspaces" / filename).read_bytes()
            ).hexdigest()
            == digest,
            "Source drift: " + filename,
        )
    scorer = rm.runner.load_source()
    cohort = rm.runner.cohort(rm.runner.dataset(), manifest["task_ids"])
    verified = rm.audit(CONTROL, TRIAL, cohort, scorer, hashes, challenge=True)
    require(verified == rm.read_json(TRIAL / "gate.json"), "Gate mismatch")
    origins = {
        e["data"]["search_task"]: e["data"]["origin_scores"]
        for e in records(TRIAL / "timeline.jsonl")
        if e["title"] == "Competing candidate subspaces"
    }
    tasks = [inspect(row, scorer, origins) for row in cohort]
    require(
        set(verified["passed"]) == {row["id"] for row in tasks if row["passed"]},
        "Scorer mismatch",
    )
    require(
        verified["qualified"] or not TRIAL.with_name(TRIAL.name + "-fresh").exists(),
        "Fresh launch without qualification",
    )
    report = {"gate": verified, "usage": summary(TRIAL), "tasks": tasks}
    (HERE / "audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in verified.items() if not k.endswith("sha256")}))
    print(report["usage"])


if __name__ == "__main__":
    main()
