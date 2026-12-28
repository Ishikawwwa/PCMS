"""Reproduce the final-only audit offline after all 11 scores have been sealed."""

import json
import sys
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.concept_subspaces import run_matrix as rm
from experiments.concept_subspaces.lab_trace import read_json
from experiments.concept_subspaces.websearch_actor import passages, score
from experiments.concept_subspaces.websearch_replay import records

RUN = ROOT / "runs/concept-subspaces-lab-websearch-20261224-073753-adaptive"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def audit_final(row, scorer, baseline):
    task = row["id"]
    folder = RUN / f"task-{task}"
    state = read_json(folder / "step-0.json")
    snap = read_json(folder / "snapshot.json")
    archive = read_json(folder / "archive.json")
    history = state["history"]
    require(len(history) <= 30 and not state["pending"], f"Incomplete task {task}")
    require(snap["context"] == state["prior"], f"Different memory for {task}")
    for call in records(folder / "author_calls.jsonl"):
        prompt = json.loads(call["messages"][-1]["content"])
        require(
            prompt["PCMS"] == snap["context"]
            and prompt["current_question"] == snap["query"] == row["questions"][-1],
            f"Actor prompt mismatch for {task}",
        )
    opened = {
        event["argument"]
        for event in history
        if event["action"] == "get_document" and not event["error"]
    }
    sources = {
        k: {"docid": e["docid"], "quote": e["text"]}
        for k, e in archive["entries"].items()
        if e["kind"] == "source"
    }
    for doc, text in state["docs"].items():
        require(doc in opened or text == archive["docs"].get(doc), "Unopened source")
        sources.update(passages(doc, text))
    require(all(v in sources.values() for v in state["citations"]), "Bad citation")

    reference = row["answers"][-1]
    target = scorer.extract_exact_answer(reference)

    def matches(value):
        dummy = {"answer": value or "", "history": [], "citations": []}
        return score(scorer, dummy, reference)["passed"]

    def mentions(docs):
        # A literal occurrence alone cannot establish that an answer is supported.
        labels = [x.casefold() for x in scorer._split_gold_alternatives(target) if x]
        return sorted(
            doc
            for doc, text in docs.items()
            if any(x in text.casefold() for x in labels)
        )

    (result,) = read_json(folder / "results.json")
    previous = read_json(baseline / folder.name / "results.json")[-1]
    review = history[-1].get("review", {})
    challenge = state.get("challenge", {})
    ranking = challenge.get("ranking", [])
    winner = review.get("winner")
    picked = ranking[winner] if winner is not None else {}
    events = [
        e["data"]
        for e in records(folder / "timeline.jsonl")
        if e["title"] == "Interpretation review"
    ]
    review_event = events[-1] if events else {}
    alternatives = [v for v in ranking if v["origin"] == "interpretation"]
    if events:
        require(review_event["winner"] == winner, "Winner disagrees with trace")
        require(len(alternatives) == review_event["checked"], "Wrong review count")
        require(
            review_event["eligible"]
            == [
                i
                for i, v in enumerate(ranking)
                if v["origin"] == "interpretation"
                and v["grade"] > review_event["floor"]
            ],
            "Alternative eligibility disagrees with trace",
        )
    if picked:
        require(review["submitted"] == state["answer"], "Different submission")
    good = [
        {
            "index": i,
            "origin": v["origin"],
            "answer": v["answer"],
            "grade": v["grade"],
            "supported": v["supported_conditions"],
            "value_check": v["value_check"],
            "subject": v["subject"],
            "passages": v["passages"],
        }
        for i, v in enumerate(ranking)
        if matches(v["answer"])
    ]
    ledger = list(records(folder / "usage.jsonl"))
    return {
        "task": task,
        "v2": previous["passed"],
        "pass": result["passed"],
        "exact": result["exact"],
        "answer": state["answer"],
        "target": target,
        "before_review": review.get("answer"),
        "before_review_pass": matches(review.get("answer")),
        "actions": len(history),
        "rejected": sum(bool(e["error"]) for e in history),
        "rounds": [
            {"subject": x.get("subject"), "supported": x.get("supported")}
            for x in challenge.get("rounds", [])
        ],
        "paths": challenge.get("paths", []),
        "candidate_count": len(ranking),
        "correct_candidates": good,
        "selection": review_event,
        "alternative_grades": [v["grade"] for v in alternatives],
        "chosen_subject": picked.get("subject"),
        "chosen_support": picked.get("supported_conditions", []),
        "literal_in_archive": mentions(archive["docs"]),
        "literal_in_opened": mentions(
            {k: v for k, v in state["docs"].items() if k in opened}
        ),
        "known_rub": round(sum(e.get("cost_rub") or 0 for e in ledger), 8),
        "unpriced": sum(e.get("cost_rub") is None for e in ledger),
    }


def main():
    m = read_json(RUN / "manifest.json")
    require(m["status"] == "complete", "Do not inspect incomplete trial")
    baseline = RUN.parent / m["replay_from"]
    for name, digest in m["source_sha256"].items():
        data = (ROOT / "experiments/concept_subspaces" / name).read_bytes()
        require(sha256(data).hexdigest() == digest, f"Source changed: {name}")
    rows = rm.runner.cohort(rm.runner.dataset(), m["task_ids"])
    scorer = rm.runner.load_source()
    gate = rm.audit(baseline, RUN, rows, scorer, m["source_sha256"], adaptive=True)
    require(gate == read_json(RUN / "gate.json"), "Gate does not reproduce")
    finals = sorted(
        (audit_final(row, scorer, baseline) for row in rows), key=lambda x: x["task"]
    )
    summary = read_json(RUN / "search-summary.json")
    ledger = [e for f in RUN.glob("*/usage.jsonl") for e in records(f)]
    stamps = [datetime.fromisoformat(e["at"]) for e in records(RUN / "timeline.jsonl")]
    misses = [f for f in finals if not f["pass"]]
    alternatives = [
        (grade, f["selection"]["floor"])
        for f in finals
        for grade in f["alternative_grades"]
    ]
    details = {
        "run": RUN.name,
        "settings_matched": len(rm.MATCH),
        "source_files_checked": len(m["source_sha256"]),
        "known_rub": gate["known_rub"],
        "known_rub_by_operation": {
            op: round(
                sum((e["cost_rub"] or 0) for e in ledger if e["operation"] == op), 8
            )
            for op in sorted({e["operation"] for e in ledger})
        },
        "unpriced_errors": dict(
            Counter(e.get("error") for e in ledger if e["cost_rub"] is None)
        ),
        "zero_cost_not_sent": sum(
            e.get("request_sent") is False and e["cost_rub"] == 0 for e in ledger
        ),
        "evaluation_seconds": summary["elapsed"],
        "timeline_seconds_including_setup": (max(stamps) - min(stamps)).total_seconds(),
        "timeouts": summary["timeouts"],
        "actions": summary["actions"],
        "rejected": summary["rejected"],
        "passing_before_review": [f["task"] for f in finals if f["before_review_pass"]],
        "ranked_entries": sum(f["candidate_count"] for f in finals),
        "alternatives_checked": len(alternatives),
        "below": sum(g < floor for g, floor in alternatives),
        "tied": sum(g == floor for g, floor in alternatives),
        "eligible": sum(g > floor for g, floor in alternatives),
        "gate": {k: v for k, v in gate.items() if k != "source_sha256"},
        "misses_without_passing_candidate": [
            f["task"] for f in misses if not f["correct_candidates"]
        ],
        "misses_with_passing_candidate": [
            f["task"] for f in misses if f["correct_candidates"]
        ],
        "fewer_than_two_supported_clues": [
            f["task"] for f in finals if len(f["chosen_support"]) < 2
        ],
        "retrospective_ranking_ceiling": sum(
            bool(f["correct_candidates"]) for f in finals
        ),
        "finals": finals,
    }
    (HERE / "audit.json").write_text(
        json.dumps(details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in details.items() if k != "finals"}, indent=2))


if __name__ == "__main__":
    main()
