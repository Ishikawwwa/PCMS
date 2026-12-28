"""Verify the frozen trial without online calls. Run this from the repository root."""

import json
import sys
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.concept_subspaces import candidate_matrix as cm
from experiments.concept_subspaces import entity_discovery as ed
from experiments.concept_subspaces import independent_answers as ia
from experiments.concept_subspaces import role_interpretations as roles
from experiments.concept_subspaces import run_matrix as rm
from experiments.concept_subspaces.lab_trace import read_json
from experiments.concept_subspaces.websearch_actor import passages, score
from experiments.concept_subspaces.websearch_replay import records, snapshot_hash

TRIAL = ROOT / "runs" / "concept-subspaces-lab-websearch-20261223-181203-roles"
PREV = ROOT / "runs" / "concept-subspaces-lab-websearch-20261223-163555-discovery"
CONTROL = ROOT / "runs" / read_json(TRIAL / "manifest.json")["replay_from"]


def require(flag, msg):
    if not flag:
        raise ValueError(msg)


def check_task(row, scorer):
    i = row["id"]
    folder = TRIAL / f"task-{i}"
    state = read_json(folder / "step-0.json")
    snapshot = read_json(folder / "snapshot.json")
    archive = read_json(folder / "archive.json")
    query = row["questions"][-1]
    require(
        snapshot["context"] == state["prior"] and snapshot["query"] == query,
        "Changed final inputs",
    )
    require(
        len(state["history"]) <= 30 and state["pending"] is None,
        "Action budget or pending action",
    )
    for item in records(folder / "author_calls.jsonl"):
        data = json.loads(item["messages"][-1]["content"])
        require(
            data["PCMS"] == snapshot["context"] and data["current_question"] == query,
            "Actor prompt mismatch",
        )
    events = list(records(folder / "timeline.jsonl"))

    def last(title):
        return next(v["data"] for v in reversed(events) if v["title"] == title)

    archive_pids = {
        k: {"docid": v["docid"], "quote": v["text"]}
        for k, v in archive["entries"].items()
        if v["kind"] == "source"
    }
    docs = archive_pids.copy()
    opened = {
        e["argument"]
        for e in state["history"]
        if e["action"] == "get_document" and not e["error"]
    }
    for doc, text in state["docs"].items():
        require(
            doc in opened or archive["docs"].get(doc) == text, "Unopened observation"
        )
        docs.update(passages(doc, text))
    require(
        all(v in docs.values() for v in state["citations"]),
        "Invalid submitted citation",
    )
    journal = read_json(folder / "matrix-scores/overlap-checks.json")
    cache = read_json(folder / "candidate-checks.json")

    def checked(q, focus, items, *, question):
        return (
            journal["scores"][snapshot_hash([q, focus, items, question])]
            if items
            else {}
        )

    def ask(policy, data, schema):
        key = snapshot_hash([journal["identity"], policy, data, schema])
        if key in cache:
            return cache[key]
        require(
            any(
                e["title"] == "Unresolved structured evidence"
                and e["data"]["stage"] == policy.splitlines()[0]
                for e in events
            ),
            "Missing completed Qwen decision",
        )
        if policy == roles.LABEL:
            return {"values": []}
        if policy == roles.RESOLVE:
            return {"choice": "unresolved", "incompatible": []}
        if policy == ed.PLAN:
            return {"role": "", "pairs": []}
        if policy == ed.EXTRACT:
            return {"entities": []}
        if policy == ed.VALUE:
            return {"verdict": "unknown", "sources": []}
        raise ValueError("Missing decision")

    review = state["challenge"]
    req = review["request"]
    clues = req["conditions"]
    cover = last("Identity coverage")
    require(cover["request"] == req and review["done"], "Review state mismatch")
    role, order = ed.investigation(req, query, ask)
    require(role == req["role"], "Request-only planning mismatch")
    initial = review["original"]
    if initial:
        ref = {(x["docid"], x["quote"]): k for k, x in docs.items()}
        cites = {ref[v["docid"], v["quote"]]: v for v in initial["citations"]}
        require(
            ed.identity(req, review["subject"], cites, checked) == cover["grade"],
            "Initial evidence mismatch",
        )
    supported = cover["grade"]["supported_conditions"]
    weak = (
        bool(cover["grade"]["conflicts"])
        or not clues
        or len(supported) * 2 <= len(clues)
    )
    require(
        weak == review["weak"] == cover["triggered"], "Exploration trigger mismatch"
    )
    previous = [
        h["argument"]
        for h in state["history"][: review["first_step"] - 1]
        if h["action"] == "search" and not h["error"]
    ]
    require(
        cover["probes"]
        == (
            ed.plan_searches(
                req, order, state["local_winners"], previous, 31 - review["first_step"]
            )
            if weak
            else []
        ),
        "Changed exploration plan",
    )
    searches = [
        h["argument"]
        for h in state["history"][review["first_step"] - 1 :]
        if h["action"] == "search"
    ]
    require(
        searches == [p["query"] for p in review["probes"]], "Search did not execute"
    )
    pairs = [p for p in review["probes"] if p["kind"] == "pair"]
    require(weak or not searches, "Unexpected additional search")
    for p in pairs:
        require(
            p["query"] == " ".join(" ".join(clues[x] for x in p["ids"]).split())
            and len(set(p["ids"])) == 2,
            "Non-request pair",
        )
    entity = last("Entity intersection")
    blocks = entity["blocks"]
    all_pids = [k for block in blocks for k in block]
    before_lookup = archive_pids.copy()
    follow = {p["query"] for p in review["probes"] if p["kind"] == "entity"}
    for h in state["history"]:
        if h["action"] == "search" and h["argument"] in follow:
            break
        if h["action"] == "get_document" and not h["error"]:
            doc = h["argument"]
            before_lookup.update(passages(doc, state["docs"][doc]))
    require(
        (not clues and not blocks) or ed.windows(before_lookup) == blocks,
        "Incomplete document blocks",
    )
    for group, window in zip(blocks, entity["scores"], strict=True):
        context = json.dumps({k: docs[k]["quote"] for k in group}, ensure_ascii=False)
        require(
            window == checked(role, context, clues, question=ed.CLUE),
            "Unverified clue score",
        )
    candidates = {}
    for c in clues:
        items = ed.excerpts(blocks, entity["scores"], c, docs)
        require(list(items) == entity["shortlists"][c], "Different clue shortlist")
        candidates[c] = ed.proposals(clues[c], role, items, ask)
    require(candidates == entity["observations"], "Unverified subject")
    rows, joins = ed.intersect(role, clues, candidates, docs, checked)
    require(
        rows == entity["rows"]
        and joins == entity["joins"]
        and rows[: ed.LIMIT] == review["intersections"],
        "Join mismatch",
    )
    packet = last("Attribute retrieval")
    require(packet["scores"].keys() == docs.keys(), "Missed field evidence")
    for start in range(0, len(docs), 12):
        batch = {k: docs[k]["quote"] for k in list(docs)[start : start + 12]}
        require(
            checked(
                req["field"],
                "Find explicit values for this attribute only.",
                batch,
                question=ia.LOCATE,
            )
            == {k: packet["scores"][k] for k in batch},
            "Bad field score",
        )
    prompts = [
        json.loads(c["messages"][-1]["content"])
        for c in records(folder / "matrix-review/author_calls.jsonl")
        if c["messages"][0]["content"].startswith(ia.READ)
    ]
    generated = {}
    for pos, space in enumerate(packet["spaces"]):
        scope = dict(space, passages={k: docs[k] for k in space["passages"]})
        data, schema = ia.blind_input(query, req["field"], scope)
        require(
            data in prompts
            and data.keys() <= {"request", "field", "focus", "passages"},
            "Invalid reader prompt",
        )
        response = cache.get(
            snapshot_hash([journal["identity"], ia.READ, data, schema])
        )
        if response and (proposal := ia.proposal(response, scope)):
            generated[pos] = proposal
    if initial:
        generated["provisional"] = {
            "answer": initial["argument"].strip(),
            "subject": review["subject"],
            "refs": cites,
            "value_ids": list(cites),
        }
    table = review["ranking"]
    require(
        list(generated) == [x["origin"] for x in table if x["origin"] != "role"],
        "Unchecked proposal",
    )
    grades = []
    for candidate in generated.values():
        grades.append(ed.verify(req, candidate, checked, ask))
    incumbent = None
    if initial:
        incumbent = len(grades) - 1
        g = grades[incumbent]
        floor = (
            0
            if g["conflicts"] or g["value_check"]["verdict"] == "contradicted"
            else len(g["supported_conditions"])
        )
        for alt in grades[:-1]:
            if 0 <= alt["grade"] <= floor:
                alt.update(grade=-1, blocked_by_first=True)
    before = last("Role comparison")
    result = last("Candidate ranking")
    if before["prior_reason"] != "unresolved comparison format":
        index, reason = ia.select(
            query, list(generated.values()), grades, incumbent, ask
        )
        require(
            index == before["prior"] and reason == before["prior_reason"],
            "Prior mismatch",
        )
    else:
        require(before["prior"] == incumbent, "Fallback mismatch")
    readings = []
    decisions = []

    def emit(title, **data):
        (readings if title == "Source interpretations" else decisions).append(
            {"turn": 0, **data}
        )

    items = list(generated.values())
    origins = list(generated)
    role_inputs = [
        (
            e["messages"][0]["content"].splitlines()[0],
            json.loads(e["messages"][-1]["content"]),
        )
        for e in records(folder / "matrix-review/author_calls.jsonl")
        if e["messages"][0]["content"].startswith((roles.LABEL, roles.RESOLVE))
    ]
    supplied = []

    def adjudicate(policy, data, schema):
        if policy in (roles.LABEL, roles.RESOLVE):
            allowed = (
                {"field", "passage"}
                if policy == roles.LABEL
                else {"field", "passage", "request", "options"}
            )
            require(set(data) == allowed, "Unblinded role input")
            inp = (policy.splitlines()[0], data)
            require(inp in role_inputs, "Missing role call")
            supplied.append(inp)
        return ask(policy, data, schema)

    idx, reason = roles.review(
        query,
        req,
        items,
        grades,
        origins,
        before["prior"],
        before["prior_reason"],
        checked,
        adjudicate,
        emit,
        lambda *args: None,
    )
    require(all(x in supplied for x in role_inputs), "Unexpected role input")
    require(
        result["winner"] == idx and result["reason"] == reason, "Selection mismatch"
    )
    logged = {
        e["data"]["source"]: e["data"]
        for e in events
        if e["title"] == "Source interpretations"
    }
    require(
        logged == {x["source"]: x for x in readings} and decisions == [before],
        "Role trace mismatch",
    )
    for pos, (candidate, grade, entry) in enumerate(
        zip(items, grades, table, strict=True)
    ):
        expected = dict(
            origin=origins[pos],
            subject=candidate["subject"],
            answer=candidate["answer"],
            passages=list(candidate["refs"]),
            values=candidate["value_ids"],
            **grade,
        )
        require(expected == entry, "Candidate mismatch")
        if entry["origin"] == "role":
            pid = entry["role_source"]
            require(
                pid in docs
                and cm.contains(docs[pid]["quote"], entry["answer"])
                and entry["values"] == [pid],
                "Ungrounded role",
            )
    require(result["submitted"] == state["answer"], "Wrong submission")

    def passes(answer):
        return score(scorer, dict(state, answer=answer), row["answers"][-1])["passed"]

    earlier_value = "" if before["prior"] is None else table[before["prior"]]["answer"]
    multi = [x for x in readings if len(x["options"]) > 1]
    # Post-score diagnostics only. A matching string at this stage is neither
    # a verified proposal nor a submission. Include single-option reads.
    matching_labels = [
        {
            "source": entry["source"],
            "label": item,
            "option_count": len(entry["options"]),
            "resolution": entry["resolution"],
            "selected": (entry["resolution"] or {}).get("choice") == key,
        }
        for entry in readings
        for key, item in entry["options"].items()
        if passes(item["value"])
    ]
    first = (initial or {}).get("argument", "")
    good = [x["origin"] for x in table if passes(x["answer"])]
    old = read_json(PREV / f"task-{i}/step-0.json")
    # Attribute a new literal mention to its first successful open, never to
    # repeated hits. This diagnostic is downstream of all prediction calls.
    by_document = {v["docid"]: "history" for v in archive_pids.values()}
    probe_index = -1
    route = "actor"
    for action in state["history"]:
        if action["step"] >= review["first_step"] and action["action"] == "search":
            probe_index += 1
            route = review["probes"][probe_index]["kind"]
        if action["action"] == "get_document" and not action["error"]:
            by_document.setdefault(action["argument"], route)
    earlier = [
        " " + ed.canonical(p["quote"]) + " "
        for p in docs.values()
        if by_document.get(p["docid"]) in {"actor", "history"}
    ]
    pair_names = []
    for subject in rows:
        name = " " + ed.canonical(subject["name"]) + " "
        if not name.strip() or any(name in p for p in earlier):
            continue
        links = [
            m
            for m in subject["members"]
            if by_document.get(docs[m["pid"]]["docid"]) == "pair"
        ]
        if links:
            pair_names.append(
                {
                    "subject": subject["name"],
                    "links": links,
                    "confirmed": any(m["support"] >= ed.ec.THRESHOLD for m in links),
                    "selected": subject in review["intersections"],
                }
            )
    winner = result["winner"]
    chosen = table[winner] if isinstance(winner, int) else None

    def origin(candidate):
        x = candidate["origin"]
        return packet["spaces"][x]["origins"] if isinstance(x, int) else [x]

    return {
        "id": i,
        "role": req["role"],
        "prior_answer": earlier_value,
        "matching_labels": matching_labels,
        "prior_passed": passes(earlier_value),
        "role_review": before,
        "multi": multi,
        "passages_seen": len(readings),
        "resolved": sum(bool(x["resolution"]) for x in multi),
        "role_proposals": len(table) - len(generated),
        "role_calls": len(role_inputs),
        "rejected": sum(bool(q.get("error")) for q in state["history"]),
        "first_step": review["first_step"],
        "had_first": initial is not None,
        "pair_names": pair_names,
        "correct_paths": [origin(x) for x in table if x["origin"] in good],
        "winner": winner,
        "winner_path": origin(chosen) if chosen else [],
        "winner_values": [
            by_document.get(docs[v]["docid"]) for v in chosen["value_check"]["sources"]
        ]
        if chosen
        else [],
        "first": first,
        "first_passed": passes(first),
        "answer": state["answer"],
        "passed": passes(state["answer"]),
        "previous": passes(old["answer"]),
        "previous_proposed": any(
            passes(x["answer"]) for x in old["challenge"]["ranking"]
        ),
        "coverage": [len(supported), len(clues)],
        "triggered": weak,
        "probes": review["probes"],
        "pairs": len(pairs),
        "history_count": len(archive_pids),
        "clue_scan": len(all_pids),
        "field_scan": len(docs),
        "subjects": len(rows),
        "intersections": [x["name"] for x in rows if len(x["supported"]) >= 2],
        "reads": len(packet["spaces"]),
        "proposals": len(table),
        "correct_origins": good,
        "decision": result["selected"],
        "reason": result["reason"],
        "ranking": table,
        "steps": len(state["history"]),
        "rub": sum(e.get("cost_rub") or 0 for e in records(folder / "usage.jsonl")),
    }


def role_cost():
    """Match the extra reads and local checks to successful billed requests."""
    counts, charges = Counter(), Counter()
    for folder in TRIAL.glob("task-*"):
        ledger = {
            entry["request_id"]: entry
            for entry in records(folder / "usage.jsonl")
            if entry["request_status"] == "completed" and entry.get("request_id")
        }
        active = False
        for event in records(folder / "matrix-review/author_calls.jsonl"):
            prompt = event["messages"][0]["content"]
            active = active or prompt.startswith(roles.LABEL)
            if not active:
                continue
            kind = next(
                (
                    label
                    for label, identity in (
                        ("labels", roles.LABEL),
                        ("comparison", roles.RESOLVE),
                        ("verification", ed.VALUE),
                    )
                    if prompt.startswith(identity)
                ),
                None,
            )
            require(kind is not None, "Unexpected call during role check")
            usage_row = ledger.pop(event["request_id"])
            counts[kind] += 1
            charges[kind] += usage_row["cost_rub"] or 0
    return {
        "calls": dict(counts),
        "charges": dict(charges),
        "known_rub": sum(charges.values()),
    }


def usage():
    cost = Counter()
    models = Counter()
    errors = Counter()
    attempts = unsent = unknown = 0
    for p in TRIAL.glob("*/usage.jsonl"):
        pending = []
        for e in records(p):
            attempts += 1
            cost[e["operation"]] += e["cost_rub"] or 0
            unknown += e["cost_rub"] is None
            if e["request_status"] == "completed":
                models[e["model"]] += 1
                require(
                    all(x == e["operation"] for x in pending),
                    "Skipped provider failure",
                )
                pending.clear()
            else:
                pending.append(e["operation"])
                errors[e["error"]] += 1
                unsent += e.get("request_sent") is False
        require(not pending, "Unresolved attempt")
    base_models = {
        e["model"]
        for p in CONTROL.glob("*/usage.jsonl")
        for e in records(p)
        if e["request_status"] == "completed"
    }
    require(base_models == set(models), "Different model IDs")
    s = read_json(TRIAL / "progress.json")
    require(
        attempts == s["requests"]
        and unknown == s["unpriced"]
        and abs(sum(cost.values()) - s["known_rub"]) < 1e-5,
        "Cost mismatch",
    )
    timeline = records(TRIAL / "timeline.jsonl")
    first = next(timeline)
    last = first
    resumed = first
    for event in timeline:
        if event["title"] == "Search protocol registered":
            resumed = event
        last = event
    return {
        "attempts": attempts,
        "models": dict(models),
        "known_rub": sum(cost.values()),
        "cost_by_operation": dict(cost),
        "role_stage": role_cost(),
        "unknown": unknown,
        "unsent": unsent,
        "errors": dict(errors),
        "evaluation": s["elapsed"],
        "wall_since_resume": (
            datetime.fromisoformat(last["at"]) - datetime.fromisoformat(resumed["at"])
        ).total_seconds(),
        "wall_including_stopped_interval": (
            datetime.fromisoformat(last["at"]) - datetime.fromisoformat(first["at"])
        ).total_seconds(),
        "actions": s["actions"],
        "rejected": s["rejected"],
        "timeouts": s["timeouts"],
    }


def main():
    m = read_json(TRIAL / "manifest.json")
    hashes = m["source_sha256"]
    for k, v in hashes.items():
        require(
            sha256(
                (ROOT / "experiments/concept_subspaces" / k).read_bytes()
            ).hexdigest()
            == v,
            "Changed source " + k,
        )
    scorer = rm.runner.load_source()
    cohort = rm.runner.cohort(rm.runner.dataset(), m["task_ids"])
    verified = rm.audit(CONTROL, TRIAL, cohort, scorer, hashes, roles=True)
    require(verified == read_json(TRIAL / "gate.json"), "Incorrect gate")
    require(
        verified["qualified"] or not TRIAL.with_name(TRIAL.name + "-fresh").exists(),
        "Unqualified fresh run",
    )
    tasks = [check_task(row, scorer) for row in cohort]
    u = usage()
    counts = {
        k: sum(t[k] for t in tasks)
        for k in (
            "passages_seen",
            "resolved",
            "role_proposals",
            "role_calls",
            "pairs",
            "history_count",
            "clue_scan",
            "field_scan",
            "subjects",
            "reads",
            "proposals",
        )
    }
    counts.update(
        earlier_passes=[t["id"] for t in tasks if t["prior_passed"]],
        label_hits_on_misses=[
            t["id"] for t in tasks if t["matching_labels"] and not t["passed"]
        ],
        multiple_roles=sum(len(t["multi"]) for t in tasks),
        changed_by_role=[t["id"] for t in tasks if t["answer"] != t["prior_answer"]],
        role_gains=[t["id"] for t in tasks if t["passed"] and not t["prior_passed"]],
        role_losses=[t["id"] for t in tasks if not t["passed"] and t["prior_passed"]],
        triggered=[t["id"] for t in tasks if t["triggered"]],
        proposed=[t["id"] for t in tasks if t["correct_origins"]],
        new_proposals=[
            t["id"]
            for t in tasks
            if t["correct_origins"] and not t["previous_proposed"]
        ],
        rescues=[t["id"] for t in tasks if t["passed"] and not t["first_passed"]],
        regressions=[t["id"] for t in tasks if not t["passed"] and t["first_passed"]],
    )
    (HERE / "audit.json").write_text(
        json.dumps(
            {"gate": verified, "counts": counts, "usage": u, "tasks": tasks},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print({k: v for k, v in verified.items() if not k.endswith("sha256")})
    print(u)
    print(counts)


if __name__ == "__main__":
    main()
