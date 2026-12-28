"""Verify the sealed split trial offline. Only the evaluator sees answer keys."""

import json
import re
import sys
import time
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.concept_subspaces import independent_entities as ie
from experiments.concept_subspaces import run_entity_screen as screen
from experiments.concept_subspaces import run_matrix as rm
from experiments.concept_subspaces.lab_trace import read_json
from experiments.concept_subspaces.websearch_actor import passages, score
from experiments.concept_subspaces.websearch_replay import records

RUN = ROOT / "runs" / "concept-subspaces-lab-websearch-20261224-085622-entities"
CONTROL = ROOT / "runs" / "concept-subspaces-lab-websearch-20261224-073753-adaptive"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def inspect_case(row, scorer):
    task = row["id"]
    directory = RUN / f"task-{task}"
    for leaf in ["snapshot.json", "archive.json", "indexed-recall.json"]:
        check(
            (directory / leaf).read_bytes()
            == (CONTROL / directory.name / leaf).read_bytes(),
            f"Input changed for {task}",
        )
    state = read_json(directory / "step-0.json")
    snapshot = read_json(directory / "snapshot.json")
    check(
        state["prior"] == snapshot["context"] and len(state["history"]) <= 30,
        "Replay bounds",
    )
    actor_inputs = []
    for call in records(directory / "author_calls.jsonl"):
        data = json.loads(call["messages"][-1]["content"])
        actor_inputs.append(data)
        check(
            data["PCMS"] == snapshot["context"]
            and data["current_question"] == snapshot["query"],
            "Actor inputs disagree with the frozen snapshot",
        )
    disc = state["discovery"]
    plan = disc["plan"]
    archive = read_json(directory / "archive.json")
    saved = ie.previews(archive["entries"])
    calls = list(records(directory / "matrix-review" / "author_calls.jsonl"))
    forms, extractions = [], []
    for call in calls:
        policy = call["messages"][0]["content"]
        if policy.startswith(ie.FORM):
            payload = json.loads(call["messages"][-1]["content"])
            check(set(payload) == {"role", "clue"}, "Search call saw extra inputs")
            forms.append(payload)
        if policy.startswith(ie.NAMES):
            payload = json.loads(call["messages"][-1]["content"])
            check(
                set(payload) == {"role", "clue", "observations"},
                "Extraction saw extra inputs",
            )
            extractions.append(payload)
    check(len(plan) == len(disc["groups"]) <= ie.LIMIT, "Wrong branch count")
    for i, (branch, group) in enumerate(zip(plan, disc["groups"], strict=True)):
        stage = {"clue": branch["clue"], "role": branch["role"]}
        check(stage in forms, "Missing isolated prompt")
        observed = {**saved, **branch["hits"]}
        payload = {**stage, "observations": {d: observed[d] for d in group["scores"]}}
        check(
            not group["scores"] or payload in extractions,
            "Cross-branch result or missing call",
        )
        event = state["history"][i]
        check(
            event["action"] == "search" and event["argument"] == branch["query"],
            "Search order changed",
        )
        for item in group["proposals"]:
            check(
                ie.cm.contains(payload["observations"][item["doc"]], item["name"]),
                "Unsourced name",
            )
    chosen, opens = ie.schedule(disc["groups"], archive["docs"])
    check(
        chosen == disc["chosen"] and opens == disc["opens"],
        "Different independent selection",
    )
    for j, doc in enumerate(opens, len(plan)):
        action = state["history"][j]
        check(
            action["action"] == "get_document" and action["argument"] == doc,
            "Missing opening action",
        )
    sources = {
        pid: {"docid": item["docid"], "quote": item["text"]}
        for pid, item in archive["entries"].items()
        if item["kind"] == "source"
    }
    for doc in opens:
        if doc in state["docs"]:
            sources.update(passages(doc, state["docs"][doc]))
    check(
        ie.ground(disc["groups"], chosen, sources) == disc["grounded"],
        "Changed source grounding",
    )
    linked = {x["origin"] for x in disc["grounded"]}
    subjects = state["competition"]["subjects"]
    check(
        all(x["origin"] in linked for x in subjects.values()),
        "Preview reached board without source",
    )
    check(
        all(
            any(
                x["action"] == "get_document"
                and x["argument"] == doc
                and not x["error"]
                for x in state["history"]
            )
            or archive["docs"].get(doc) == text
            for doc, text in state["docs"].items()
        ),
        "Unobserved document",
    )
    ranking = state.get("challenge", {}).get("ranking", [])
    (result,) = read_json(directory / "results.json")
    good = []
    for i, entry in enumerate(ranking):
        test = {"answer": entry["answer"], "history": [], "citations": []}
        if score(scorer, test, row["answers"][-1])["passed"]:
            good.append(
                {
                    "rank_index": i,
                    "origin": entry["origin"],
                    "subject": entry["subject"],
                    "anchored_in_discovery": bool(
                        linked.intersection(entry["passages"])
                    ),
                }
            )
    review = state["history"][-1].get("review", {})
    selected = review.get("winner")
    winner = ranking[selected] if selected is not None else None
    if winner is not None:
        check(winner["answer"] == result["answer"], "Different winning value")
    challenge = state.get("challenge", {})
    queries = [
        h["argument"]
        for h in state["history"][len(plan) :]
        if h["action"] == "search" and not h.get("error")
    ]
    leads, lookups, readings = [], [], []
    for item in challenge.get("rounds", []):
        leads.append({"subject": item["subject"], "supported": item["supported"]})
    trace = Counter(event["title"] for event in records(directory / "timeline.jsonl"))
    check(
        trace["Jev relevance request"] == trace["Jev relevance response"],
        "Missing Jev response",
    )
    ledger = list(records(directory / "usage.jsonl"))
    failures = sum(row["request_status"] == "failed" for row in ledger)
    check(
        trace["Retrying transient Polza failure"] == failures, "Check missing retries"
    )
    probes = [q["query"] for q in challenge.get("probes", [])]
    for call in calls:
        body = json.loads(call["messages"][-1]["content"])
        if not isinstance(body, dict):
            continue
        if "tested" in body and "hypotheses" in body:
            lookups.append(
                {
                    "hypotheses": body["hypotheses"],
                    "model_output": call.get("response"),
                }
            )
        if "focus" in body and "passages" in body:
            readings.append(
                {
                    "focus": body["focus"],
                    "passages": list(body["passages"]),
                    "model_output": call.get("response"),
                }
            )
    used = [pid for pid in sorted(linked) if sources[pid] in state["citations"]]
    return {
        "id": task,
        "passed": result["passed"],
        "strict": result["exact"],
        "answer": result["answer"],
        "reference": scorer.extract_exact_answer(row["answers"][-1]),
        "branch_queries": [b["query"] for b in plan],
        "opened": opens,
        "grounded": disc["grounded"],
        "board": subjects,
        "board_checks": state["competition"]["checks"]["rows"],
        "actor_inputs": len(actor_inputs),
        "prompts_with_candidate_name": {
            entry["name"]: sum(
                ie.cm.contains(json.dumps(x, ensure_ascii=False), entry["name"])
                for x in actor_inputs
            )
            for entry in subjects.values()
        },
        "later_searches": queries,
        "first_choice": challenge.get("subject"),
        "first_value": (challenge.get("original") or {}).get("argument"),
        "review_leads": leads,
        "requested_lookups": lookups,
        "executed_lookups": probes,
        "lookups_naming_leading_subject": [
            j
            for j, q in enumerate(probes)
            if j < len(leads) and ie.cm.contains(q, leads[j]["subject"])
        ],
        "focused_readings": readings,
        "conditions": challenge.get("request", {}).get("conditions", {}),
        "selected_entry": winner,
        "selection_reason": review.get("reason"),
        "ranked": len(ranking),
        "passing_proposals": good,
        "selected": selected,
        "direct_citations": used,
        "steps": len(state["history"]),
        "retries": failures,
        "jev_responses": trace["Jev relevance response"],
        "rejected_actions": sum(bool(x.get("error")) for x in state["history"]),
        "cost_rub": round(sum(row["cost_rub"] or 0 for row in ledger), 8),
        "unpriced": sum(row["cost_rub"] is None for row in ledger),
    }


def summarize(details):
    """Counts describe a fixed ranking, including repeated values."""

    def normalize(text):
        return " ".join(re.findall(r"\w+", (text or "").casefold()))

    return {
        "scored": [row["id"] for row in details],
        "passed": [row["id"] for row in details if row["passed"]],
        "ranked_entries": sum(row["ranked"] for row in details),
        "passing_entries": sum(len(row["passing_proposals"]) for row in details),
        "with_passing_entry": [
            row["id"] for row in details if row["passing_proposals"]
        ],
        "at_most_one_supported_clue": [
            row["id"]
            for row in details
            if row["selected_entry"]
            and len(row["selected_entry"]["supported_conditions"]) <= 1
        ],
        "provisional_value_kept": [
            row["id"]
            for row in details
            if row["first_value"]
            and normalize(row["first_value"]) == normalize(row["answer"])
        ],
        "review_lookups": sum(len(row["executed_lookups"]) for row in details),
        "lookups_naming_leading_subject": sum(
            len(row["lookups_naming_leading_subject"]) for row in details
        ),
        "recorded_cost_of_scored_finals": round(
            sum(row["cost_rub"] for row in details), 8
        ),
        "unpriced_on_scored_finals": sum(row["unpriced"] for row in details),
    }


def main():
    m = read_json(RUN / "manifest.json")
    check(
        m["status"] == "complete" and m["actor_protocol"] == screen.PROTOCOL,
        "Require sealed results",
    )
    base = RUN.parent / m["replay_from"]
    original = read_json(base / "manifest.json")
    rm.check_match(
        original,
        {**m, "task_ids": original["task_ids"], "total_tasks": original["total_tasks"]},
    )
    for name, digest in m["source_sha256"].items():
        archived = RUN.parent / ".source-archives" / RUN.name / name
        path = (
            archived
            if archived.is_file()
            else ROOT / "experiments/concept_subspaces" / name
        )
        check(
            sha256(path.read_bytes()).hexdigest() == digest,
            "Source changed since launch",
        )
    scorer = rm.runner.load_source()
    rows = rm.runner.cohort(rm.runner.dataset(), original["task_ids"])
    previous, _ = rm.rescore(base, rows, scorer)
    misses, kept = screen.partition(original["task_ids"], previous)
    check(misses == m["screen_ids"] and kept == m["retention_ids"], "Different cohort")
    check(
        m["task_ids"] == (original["task_ids"] if m["retention_unlocked"] else misses),
        "Wrong coverage",
    )
    check(
        {d.name for d in RUN.glob("task-*")} == {f"task-{i}" for i in m["task_ids"]},
        "Extra tasks",
    )
    trial = screen.Screen(base)
    trial.all_rows = rows
    trial.misses = [r for r in rows if r["id"] in misses]
    trial.identity = rm.snapshot_hash(m["source_sha256"])
    check((RUN / "entity-screen.json").exists(), "Missing sealed screen")
    trial.verify(RUN, m)
    details = [inspect_case(row, scorer) for row in rows if row["id"] in m["task_ids"]]
    report = read_json(RUN / "entity-screen.json")
    times = [datetime.fromisoformat(x["at"]) for x in records(RUN / "timeline.jsonl")]
    ledger = [v for f in RUN.glob("*/usage.jsonl") for v in records(f)]
    report.update(
        run=RUN.name,
        cost_by_operation={
            op: round(
                sum(x["cost_rub"] or 0 for x in ledger if x["operation"] == op), 8
            )
            for op in sorted({v["operation"] for v in ledger})
        },
        unpriced_by_error=dict(
            Counter(x["error"] for x in ledger if x["cost_rub"] is None)
        ),
        elapsed_including_setup=(max(times) - min(times)).total_seconds(),
        recovery_cases_with_passing_candidates=[
            v["id"] for v in details if v["id"] in misses and v["passing_proposals"]
        ],
        recovery_diagnostics=summarize([v for v in details if v["id"] in misses]),
        reviewed=details,
    )
    (HERE / "audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    stats = report["recovery_diagnostics"]
    lines = [
        "# Independent entity discovery • Verified finals",
        "",
        f"**{len(report['recovered'])}/{len(misses)} recovered.** "
        + (
            f"The retention check scored {len(report['retained'])}/{len(kept)}."
            if report["check_retention"]
            else "The four previous successes were left untested."
        ),
        "",
        (
            f"Among the seven recovery cases, {stats['passing_entries']} of "
            f"{stats['ranked_entries']} ranked entries passed the released evaluator. "
            f"The number of finals containing a passing entry was {len(stats['with_passing_entry'])}."
        ),
        "",
        (
            f"Recorded cost was ₽{report['known_rub']:.2f} with {report['unpriced']} requests of unknown cost. "
            f"Elapsed time including setup and connection waits was {report['elapsed_including_setup'] / 60:.1f} minutes."
        ),
        "",
        "| Final | Result | Submitted | Released answer | Passing entries / ranked |",
        "|---|---|---|---|---:|",
    ]
    for row in sorted(details, key=lambda x: x["id"]):
        lines.append(
            f"| {row['id']} | {'Pass' if row['passed'] else 'Miss'} | {row['answer']} | "
            f"{row['reference']} | {len(row['passing_proposals'])} / {row['ranked']} |"
        )
    lines.extend(
        ["", "[Mechanism and findings](README.md) · [Audit data](audit.json)", ""]
    )
    (HERE / "verified.md").write_text("\n".join(lines), encoding="utf-8")
    print(
        {
            k: v
            for k, v in report.items()
            if k not in {"reviewed", "inputs_sha256", "source_sha256"}
        }
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--wait-for-seal"]:
        # One-shot offline postprocessing. Never touch the live worker or run controls.
        while not (RUN / "entity-screen.json").is_file():
            status = read_json(RUN / "manifest.json")["status"]
            if status == "complete":
                for _ in range(60):
                    if (RUN / "entity-screen.json").is_file():
                        break
                    time.sleep(1)
                break
            if status != "running":
                sys.exit(f"Left replay untouched with status {status}")
            time.sleep(20)
    main()
