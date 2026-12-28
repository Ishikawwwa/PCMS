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

from experiments.concept_subspaces import independent_answers as ia
from experiments.concept_subspaces import run_matrix as rm
from experiments.concept_subspaces.websearch_actor import normalize, passages, score
from experiments.concept_subspaces.websearch_challenge import probes
from experiments.concept_subspaces.websearch_replay import records, snapshot_hash

TRIAL = ROOT / "runs" / "concept-subspaces-lab-websearch-20261223-154859-independent"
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


def usage_checks(folder, events):
    ledger = list(records(folder / "usage.jsonl"))
    completed = [q for q in ledger if q["request_status"] == "completed"]
    pending = []
    for q in ledger:
        if q["request_status"] == "failed":
            pending.append(q["operation"])
        elif q["request_status"] == "completed":
            require(
                all(x == q["operation"] for x in pending),
                "Another operation started before retry succeeded",
            )
            pending.clear()
    require(not pending, "Unrecovered transport failure")
    jev = [q for q in completed if q["operation"] == "system-one"]
    successful = []
    payload = None
    for event in events:
        if event["title"] == "Jev relevance request":
            require(payload is None, "Missing Jev response")
            payload = event["data"]["payload"]
        elif event["title"] == "Jev relevance response":
            require(payload is not None, "Missing Jev request")
            result = event["data"]["result"]
            require(
                result["answers"].keys() == payload["questions"].keys()
                and event["data"]["concept"] == payload["state"]["concept"],
                "Jev response mismatch",
            )
            key = next(iter(payload["questions"]))
            instruction = payload["questions"][key]["instructions"]
            stage = "Other Jev"
            if instruction == ia.LOCATE.format(id=key):
                stage = "E field scan"
            elif instruction in (ia.SUPPORT.format(id=key), ia.CONFLICT.format(id=key)):
                stage = "F scoring"
            elif (
                payload["state"]["concept"]
                == "Distinguishing facts or requested attribute."
            ):
                stage = "New document relevance"
            successful.append(stage)
            payload = None
    require(payload is None and len(jev) == len(successful), "Jev call count mismatch")
    costs = Counter()
    for stage, q in zip(successful, jev, strict=True):
        costs[stage] += q["cost_rub"] or 0
    qwen = {}
    for call in records(folder / "matrix-review/author_calls.jsonl"):
        prompt = call["messages"][0]["content"]
        stage = "Other Qwen review"
        if prompt.startswith(ia.READ):
            stage = "D blind reads"
        elif prompt.startswith((ia.ATTRIBUTE, "Select the span that asks")):
            stage = "E field extraction"
        elif prompt.startswith(ia.TIE):
            stage = "F tiebreaker"
        qwen[call["request_id"]] = stage
    for q in completed:
        if q["operation"] != "system-one":
            stage = qwen.get(
                q.get("request_id"),
                "Actor" if q["operation"] == "agent" else q["operation"],
            )
            costs[stage] += q["cost_rub"] or 0
    return {
        "known_rub_by_stage": dict(costs),
        "jev_responses": len(jev),
        "recovered_attempts": len(ledger) - len(completed),
    }


def independent_review(folder, query, expected, state, archive, scorer):
    events = list(records(folder / "timeline.jsonl"))
    retrievals = [x["data"] for x in events if x["title"] == "Attribute retrieval"]
    require(retrievals, "Missing field retrieval")
    event = retrievals[-1]
    request, field_scores = event["request"], event["scores"]
    docs = {
        k: {"docid": v["docid"], "quote": v["text"]}
        for k, v in archive["entries"].items()
        if v["kind"] == "source"
    }
    historical = set(docs)
    for doc, text in state["docs"].items():
        docs.update(passages(doc, text))
    require(
        docs.keys() == field_scores.keys() and event["historical"] == len(historical),
        "Incomplete attribute scan",
    )
    history = state["challenge"]
    require(not history["roles"] and history["done"], "Incorrect review mode")
    require(request == history["request"], "Inconsistent request")
    journal = rm.read_json(folder / "matrix-scores/overlap-checks.json")

    def checked(q, focus, items, *, question):
        return journal["scores"][snapshot_hash([q, focus, items, question])]

    keys = list(docs)
    for start in range(0, len(keys), 12):
        batch = {k: docs[k]["quote"] for k in keys[start : start + 12]}
        require(
            checked(
                request["field"],
                "Find explicit values for this attribute only.",
                batch,
                question=ia.LOCATE,
            )
            == {k: field_scores[k] for k in batch},
            "Field results disagree with Jev journal",
        )
    prompts = [
        json.loads(c["messages"][-1]["content"])
        for c in records(folder / "matrix-review/author_calls.jsonl")
        if c["messages"][0]["content"].startswith(ia.READ)
    ]
    generated = {}
    responses = {
        v["data"]["space"]: v["data"]
        for v in events
        if v["title"] == "Independent answer"
    }
    require(len(responses) == len(event["spaces"]), "Missing reader decision")
    for pos, space in enumerate(event["spaces"]):
        evidence = {k: docs[k] for k in space["passages"]}
        payload, _schema = ia.blind_input(
            query, request["field"], dict(space, passages=evidence)
        )
        require(
            payload in prompts
            and payload.keys() <= {"request", "field", "focus", "passages"},
            "Unverified reader prompt",
        )
        response = responses[pos]
        require(response["passages"] == space["passages"], "Inconsistent subspace")
        if response["accepted"]:
            generated[pos] = ia.proposal(
                response["response"], dict(space, passages=evidence)
            )
    table = history["ranking"]
    require(
        [row["origin"] for row in table]
        == list(generated) + (["provisional"] if history["original"] else []),
        "Not all answers compared",
    )
    candidates = []
    for row in table:
        origin = row["origin"]
        proposal = {
            "answer": row["answer"],
            "subject": row["subject"],
            "value_ids": row["values"],
            "refs": {k: docs[k] for k in row["passages"]},
        }
        if origin != "provisional":
            require(generated[origin] == proposal, "Candidate changed before ranking")
        else:
            require(
                proposal["answer"] == history["original"]["argument"].strip(),
                "Initial answer mismatch",
            )
        grade = ia.check_candidate(query, request, proposal, checked)
        require(
            all(row[k] == v for k, v in grade.items()),
            "Rank or Jev checks do not match",
        )
        verdict = score(scorer, dict(state, answer=row["answer"]), expected)
        candidates.append(
            {
                "origin": origin,
                "via": event["spaces"][origin]["origins"]
                if isinstance(origin, int)
                else [],
                "subject": row["subject"],
                "answer": row["answer"],
                "values": row["values"],
                "passages": row["passages"],
                "passed": verdict["passed"],
                "exact": verdict["exact"],
                **grade,
            }
        )
    review = state["history"][-1]["review"]
    require(review["submitted"] == state["answer"], "Submission mismatch")
    if review["winner"] is not None:
        winner = table[review["winner"]]
        require(winner["answer"] == state["answer"].strip(), "Winner mismatch")
        if winner["origin"] != "provisional":
            require(
                winner["grade"] >= 0
                and winner["grade"] == max(p["grade"] for p in candidates),
                "Unverified switch",
            )
            require(
                not history["original"] or winner["grade"] > table[-1]["grade"],
                "Tie displaced first",
            )
    return {
        **usage_checks(folder, events),
        "field": request["field"],
        "conditions": request["conditions"],
        "historical": len(historical),
        "scanned": len(docs),
        "spaces": len(event["spaces"]),
        "reader_calls": len(prompts),
        "candidate_count": len(candidates),
        "independent_pass": any(
            q["passed"] and q["origin"] != "provisional" for q in candidates
        ),
        "any_pass": any(q["passed"] for q in candidates),
        "candidates": candidates,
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
    first = ch.get("original") or {}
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
        "independent": independent_review(
            folder, query, expected, state, archive, scorer
        ),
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
    verified = rm.audit(CONTROL, TRIAL, cohort, scorer, hashes, independent=True)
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
    usage = summary(TRIAL)
    basemodels = {
        v["model"]
        for p in CONTROL.glob("*/usage.jsonl")
        for v in records(p)
        if v["request_status"] == "completed"
    }
    require(
        set(usage["models"]) == basemodels,
        "Different model identifiers on completed requests",
    )
    costs = sum(
        (Counter(t["independent"]["known_rub_by_stage"]) for t in tasks), Counter()
    )
    costs["Preflight"] = sum(
        v["cost_rub"] or 0 for v in records(TRIAL / "preflight/usage.jsonl")
    )
    require(
        abs(sum(costs.values()) - usage["recorded_rub"]) < 1e-5,
        "Unreconciled stage charges",
    )
    usage["known_rub_by_stage"] = dict(costs)
    usage["failed_by_message"] = dict(
        Counter(
            v["error"]
            for p in TRIAL.glob("*/usage.jsonl")
            for v in records(p)
            if v["request_status"] == "failed"
        )
    )
    counts = {
        k: sum(t["independent"][k] for t in tasks)
        for k in (
            "historical",
            "scanned",
            "spaces",
            "reader_calls",
            "candidate_count",
            "jev_responses",
        )
    }
    counts["provisional_successes"] = [t["id"] for t in tasks if t["first"]]
    counts["review_rescues"] = [
        t["id"] for t in tasks if t["passed"] and not t["first"]
    ]
    counts["review_losses"] = [t["id"] for t in tasks if not t["passed"] and t["first"]]
    counts["correct_proposal_present"] = [
        t["id"] for t in tasks if t["independent"]["any_pass"]
    ]
    counts["correct_proposal_rejected"] = [
        t["id"] for t in tasks if t["independent"]["any_pass"] and not t["passed"]
    ]
    counts["no_correct_proposal"] = [
        t["id"] for t in tasks if not t["independent"]["any_pass"]
    ]
    report = {"gate": verified, "usage": usage, "counts": counts, "tasks": tasks}
    (HERE / "audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in verified.items() if not k.endswith("sha256")}))
    print(report["usage"])
    print(counts)


if __name__ == "__main__":
    main()
