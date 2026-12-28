"""Compare saved Web Search decisions on the intersection of scored questions."""

import argparse
import json
from pathlib import Path

from .lab_trace import read_json


def questions(folder):
    rows = {}
    for path in folder.glob("task-*/results.json"):
        for result in read_json(path):
            turn = result["turn"]
            key = path.parent.name, turn
            if key in rows:
                raise ValueError(f"Repeated score for {key}")
            state = read_json(path.parent / f"step-{turn}.json")
            history = state["history"]
            if result["answer"] != state["answer"] or len(history) != result["steps"]:
                raise ValueError(f"Checkpoint mismatch for {key}")
            rows[key] = {
                "correct": int(result["passed"]),
                "timeouts": int(not result["answer"]),
                "actions": len(history),
                "rejected": sum(bool(h["error"]) for h in history),
                "actor_rub": 0.0,
                "actor_unpriced": 0,
                "actor_input_tokens": 0,
            }
        with (path.parent / "usage.jsonl").open(encoding="utf-8") as usage:
            for line in usage:
                if not line.endswith("\n"):
                    continue
                call = json.loads(line)
                key = path.parent.name, call["traveler"]
                if call["operation"] == "agent" and key in rows:
                    rows[key]["actor_rub"] += call.get("cost_rub") or 0
                    rows[key]["actor_unpriced"] += int(call.get("cost_rub") is None)
                    rows[key]["actor_input_tokens"] += call.get("input_tokens") or 0
    return rows


def summary(rows, keys):
    if not keys:
        return {"questions": 0}
    out = {k: sum(rows[i][k] for i in keys) for k in rows[next(iter(keys))]}
    out["questions"] = len(keys)
    out["reject_rate"] = out["rejected"] / out["actions"] if out["actions"] else None
    return out


def final_record(folder, task, row, scorer, *, final_only=False):
    """Revalidate a completed task against its checkpoint and the pinned scorer."""
    from .websearch_actor import MAX_STEPS, score

    case = folder / f"task-{task}"
    results = read_json(case / "results.json", [])
    if len(results) < len(row["questions"]):
        return None
    if len(results) != len(row["questions"]):
        raise ValueError(f"Unexpected result count for {task}")
    for turn, result in enumerate(results):
        state = read_json(case / f"step-{turn}.json")
        expected = score(scorer, state, row["answers"][turn])
        if result["turn"] != turn or any(result[k] != v for k, v in expected.items()):
            raise ValueError(f"Score mismatch for task {task}, question {turn + 1}")
    costs = []
    with (case / "usage.jsonl").open(encoding="utf-8") as usage:
        for line in usage:
            call = json.loads(line) if line.endswith("\n") else {}
            if (
                final_only
                and call
                and (
                    call["traveler"] != turn
                    or call["operation"]
                    not in ("agent", "search-embedding", "system-one")
                )
            ):
                continue
            costs.append(call.get("cost_rub"))
    history = state["history"]
    checks = [i for i, h in enumerate(history) if h.get("probe") and not h.get("error")]
    inspected = any(
        entry["action"] == "get_document"
        and not entry.get("error")
        and entry["argument"] in history[i]["probe"]["results"]
        for i in checks
        for entry in history[i + 1 :]
    )
    return {
        "passed": result["passed"],
        "exact": result["exact"],
        "documents": len(state["docs"]),
        "probes": len(checks),
        "inspected": inspected,
        "fit": history[-1].get("verification", {}).get("fit") if history else None,
        "known_rub": sum(x for x in costs if x is not None),
        "unpriced": costs.count(None) if costs else 1,
        "actions": len(history),
        "rejected": sum(bool(h.get("error")) for h in history),
        "repeated_searches": sum(
            h["action"] == "search"
            and str(h.get("error")).startswith("This query already ran")
            for h in history
        )
        + len(state["queries"])
        - len(set(state["queries"])),
        "redirected_duplicates": sum(
            h.get("redirect", {}).get("reason") == "duplicate query" for h in history
        ),
        "blocked_finishes": sum(
            h.get("redirect", {}).get("reason") == "unresolved candidate evidence"
            for h in history
        ),
        "last_step": int(len(history) == MAX_STEPS),
        "fallback": int(any(h.get("fallback") for h in history)),
        "unanswered": int(not state["answer"]),
    }


def prior_searches(history, archive, query):
    """Measure literal reuse of prior answers, including both good and bad leads."""
    import re

    def norm(text):
        return " " + " ".join(re.findall(r"\w+", text.casefold())) + " "

    previous = set()
    for item in archive["entries"].values():
        if item["kind"] == "decision":
            answer = norm(item["text"].partition("Prior response (unverified): ")[2])
            if (
                len(answer.strip()) >= 6
                and answer.strip() != "unanswered"
                and answer not in norm(query)
            ):
                previous.add(answer)
    queries = [
        norm(h["argument"])
        for h in history
        if h["action"] == "search" and not h.get("error")
    ]
    return {
        "searches": len(queries),
        "prior_reuse": sum(any(a in q for a in previous) for q in queries),
    }


def linked_use(folder):
    """Conservative trace evidence. Do not equate prompt visibility with use."""
    from .websearch_actor import query_key

    route = read_json(folder / "linked-recall.json")
    selected = route["selected"]
    keys = {selected["primary"], selected["second"]} - {"none"}
    sources = {
        k: route["candidates"][k]["origin"]
        for k in keys
        if route["candidates"][k]["text"] and f" {k}, origin " in route["context"]
    }
    state = read_json(folder / "step-0.json")
    citations = {c["docid"] for c in state["citations"]}
    lookup = query_key(selected["lookup"][:165])
    return {
        "visible_records": sorted(sources),
        "cited_origins": sorted(citations.intersection(sources.values())),
        "exact_lookup_steps": [
            h["step"]
            for h in state["history"]
            if lookup
            and sources
            and h["action"] in ("search", "recall")
            and not h.get("error")
            and query_key(h["argument"]) == lookup
        ],
    }


def set_use(folder, *, relational=False):
    """Conservative automatic evidence of use, distinct from visibility or causality."""
    from .websearch_actor import query_key

    data = read_json(
        folder / ("relational-sets.json" if relational else "concept-sets.json")
    )
    state = read_json(folder / "step-0.json")
    sets = data["sets"]
    displayed = {
        query_key(t["query"])
        for t in data["plan"]["targets"]
        if f"[Missing link {t['entity']} / {t['clue']}] {t['query']}" in data["context"]
    }
    origins = {
        data["candidates"][r["record"]]["origin"]
        for r in sets["rows"]
        if sets["complete_conditions"]
        and r["entity"] in sets["intersection"]
        and r["state"] == "support"
        and f"[source {r['record']}, origin " in data["context"]
    }
    return {
        "entities": len(sets["union"]),
        "conditions": len(sets["clues"]),
        "missing_links": sum(map(len, sets["difference"].values())),
        "excluded": len(sets["excluded"]),
        "disputed": sum(
            v == "disputed" for row in sets["states"].values() for v in row.values()
        ),
        "matches": len(sets["intersection"]) if sets["complete_conditions"] else 0,
        "cited_match_origins": sorted(
            origins.intersection(c["docid"] for c in state["citations"])
        ),
        "exact_lookup_steps": [
            h["step"]
            for h in state["history"]
            if not h.get("error")
            and h["action"] in ("search", "recall")
            and query_key(h["argument"]) in displayed
        ],
    }


def overlap_use(folder, calls):
    from .overlap import excerpt

    result = read_json(folder / "overlap-recall.json")
    view = result["view"]
    entries = read_json(folder / "archive.json")["entries"]
    visible = json.loads(calls[0]["messages"][-1]["content"])["PCMS"]
    cited = {c["docid"] for c in read_json(folder / "step-0.json")["citations"]}
    selected = set(result["selected"])
    for key in selected:
        row = entries[key]
        if excerpt(key, dict(row, origin=row["docid"])) not in visible:
            raise ValueError("Selected observation missing from the actor prompt")
    shown = []
    origins = set()
    for g, ids in view["groups"].items():
        if view["judgments"][g] > 0.5 and selected.issuperset(ids):
            shown.append(g)
            origins.update(
                entries[k]["docid"] for k in ids if entries[k]["kind"] == "source"
            )
    return {
        "proposed": len(view["groups"]),
        "verified": sum(s > 0.5 for s in view["judgments"].values()),
        "shown": len(shown),
        "groups": shown,
        "cited_origins": sorted(origins & cited),
        "tokens": result["tokens"],
        "selected": len(selected),
    }


def membership_use(folder, control):
    from .overlap import canonical

    result = read_json(folder / "overlap-recall.json")
    info = result["memberships"]
    previous = set(read_json(control / "overlap-labels.json")["ids"])
    shown = set(result["selected"]) & set(info["promoted"])
    novel = shown - previous
    entries = read_json(folder / "archive.json")["entries"]
    cited = read_json(folder / "step-0.json")["citations"]
    used = []
    for k in sorted(novel):
        row = entries[k]
        source_text = canonical(row["text"])
        if any(
            c["docid"] == row["docid"]
            and (quote := canonical(c["quote"]))
            and (quote in source_text or source_text in quote)
            for c in cited
        ):
            used.append(k)
    if info["checks"] != info["sources"] * len(result["view"]["focus"]):
        raise ValueError("Incomplete source membership coverage")
    entity_stats = {}
    if "request" in result:
        request = result["request"]
        rows = request["entities"]
        targets = [e for e, r in rows.items() if r["wanted"]]
        if not targets or set(request["spans"]) != {
            s for r in rows.values() for s in r["spans"]
        }:
            raise ValueError("No requested field or incomplete request coverage")
        shown_sources = {
            k for k in result["selected"] if entries[k]["kind"] == "source"
        }
        entity_stats = {
            "entities": len(rows),
            "targets": targets,
            "unmatched": [e for e in rows if not info["matches"][e]],
            "visible_targets": [
                e
                for e in targets
                if shown_sources.intersection(result["view"]["matches"][e])
            ],
        }
    return {
        **entity_stats,
        "sources": info["sources"],
        "checks": info["checks"],
        "promoted": info["promoted"],
        "shown": sorted(shown),
        "new_to_both": sorted(novel),
        "cited": used,
    }


def relation_use(folder, calls):
    """Count only new, unique joins over this task's live direct projection."""
    from .relational_sets import path_quote

    direct = read_json(folder / "concept-sets.json")["sets"]
    result = read_json(folder / "relational-sets.json")
    view = result["sets"]
    visible = json.loads(calls[0]["messages"][-1]["content"])["PCMS"]
    cited = {item["docid"] for item in read_json(folder / "step-0.json")["citations"]}
    additions, multi, shown, origins = set(), set(), set(), set()
    for row in view["rows"]:
        if "via" not in row:
            continue
        e, k = row["entity"], row["clue"]
        if (
            (e, k) in additions
            or direct["states"].get(e, {}).get(k) == "supported"
            or view["states"][e][k] != "supported"
        ):
            raise ValueError("Duplicate or unsupported relation")
        additions.add((e, k))
        if list(view["states"][e].values()).count("supported") >= 2:
            multi.add(e)
        if path_quote(row) in visible:
            shown.add((e, k))
            for record in (row["record"], row["via"]["edge"]):
                origins.add(result["candidates"][record]["origin"])
    return {
        "proposed": len(view["paths"]),
        "new_memberships": len(additions),
        "multi_condition_subjects": sorted(multi),
        "shown": len(shown),
        "cited_origins": sorted(origins & cited),
    }


def working_retention(trial, calls):
    """Count supported candidates present before the final choice, never using the gold."""
    events = [json.loads(c["messages"][-1]["content"]) for c in calls]
    state = read_json(trial / "step-0.json")
    book = state.get("candidate_memory", {})
    menu = events[-1]
    visible = menu["passages"]
    rows = menu.get("candidate_memory", [])
    supported = {
        r["id"]: {
            cell["passage"]
            for cell in r["cells"]
            if cell["relation"] == "support" and cell["step"] < len(state["history"])
        }
        for r in book.get("subjects", {}).values()
    }
    active = {r["id"] for r in rows}
    eligible = {k: v for k, v in supported.items() if v}
    retained = sum(
        k in active and bool(pids.intersection(visible)) for k, pids in eligible.items()
    )
    return {
        "candidates": len(rows),
        "supported_candidates": len(eligible),
        "visible_support": retained,
    }


def visible_paths(trial, calls, *, semantic=False):
    """Count distinct links in delivered prompts, excluding unused cached reads."""
    cache = read_json(trial / "history-reads.json", {})
    delivered = set()
    for call in calls:
        menu = json.loads(call["messages"][-1]["content"])
        if not menu.get("history"):
            continue
        focus = menu["history"]["focus"]
        hop = cache[focus]["multihop"]
        if hop["selected"] is None:
            continue
        path = hop["paths"][hop["selected"]]
        a, b = path["start"], path["end"]
        if (
            (not semantic and a not in hop["direct"])
            or b in hop["direct"]
            or not {a, b} <= menu["history"]["hits"].keys()
            or not {a, b} <= menu["passages"].keys()
        ):
            raise ValueError("Invalid multi-hop handoff")
        delivered.add((a, b))
    return len(delivered)


def audit_discovery(trial, archive, query):
    """Reconstruct candidate sets from the complete saved scan without provider calls."""
    from .semantic_discovery import propose, sources
    from .websearch_replay import snapshot_hash
    from .websearch_semantic import PROTOCOL

    reads = read_json(trial / "history-reads.json", {})
    if not reads:
        return 0
    saved = read_json(trial / "semantic-index.json")
    scores = saved["scores"]
    rows = sources(archive["entries"])
    if (
        saved["identity"] != snapshot_hash([PROTOCOL, snapshot_hash(archive), query])
        or scores.keys() != rows.keys()
    ):
        raise ValueError("Missing or mismatched Jev discovery scan")
    for read in reads.values():
        hop = read["multihop"]
        expected = propose(rows, scores, hop["direct"])
        if (
            hop["mode"] != "semantic"
            or hop["scanned"] != len(rows)
            or expected.keys() != hop["paths"].keys()
            or any(
                not p.items() <= hop["paths"][k].items() for k, p in expected.items()
            )
        ):
            raise ValueError("Different semantic candidates")
        paths = hop["paths"]
        best = max(paths, key=lambda k: paths[k]["score"], default=None)
        if best and paths[best]["score"] < 0.1:
            best = None
        if hop["selected"] != best:
            raise ValueError("Incorrect Jev pair selection")
    return len(scores)


def paired_finals(original, retry, ids, *, replay=None):
    from .run_websearch import cohort, dataset, load_source

    scorer = load_source()
    pairs = {}
    progress = bool(replay and replay.get("progress_from"))
    for row in cohort(dataset(), ids):
        task = row["id"]
        final_row = {"questions": row["questions"][-1:], "answers": row["answers"][-1:]}
        before = final_record(
            original,
            task,
            final_row if progress else row,
            scorer,
            final_only=bool(replay),
        )
        if before is None:
            raise ValueError(f"Missing baseline for task {task}")
        if replay:
            from .websearch_replay import records as trace_rows
            from .websearch_replay import snapshot_hash

            turn = len(row["questions"]) - 1
            source = original / f"task-{task}"
            trial = retry / f"task-{task}"
            snapshot = read_json(trial / "snapshot.json")
            original_turn = 0 if progress else turn
            frozen = read_json(source / f"step-{original_turn}.json")["prior"]
            if (
                replay.get("concept_sets")
                or replay.get("overlap")
                or replay.get("persistent_subspaces")
            ):
                from .websearch_linked import audit as audit_control

                if replay.get("relational_sets"):
                    from .websearch_sets import audit as audit_control
                elif replay.get("memberships_first") or replay.get(
                    "persistent_subspaces"
                ):
                    from .websearch_overlap import audit as audit_control
                elif replay.get("overlap"):
                    from .websearch_relations import audit as audit_control
                for name in ("snapshot.json", "archive.json"):
                    if (source / name).read_bytes() != (trial / name).read_bytes():
                        raise ValueError("Frozen historical inputs differ")
                if frozen != audit_control(
                    source, snapshot, read_json(source / "archive.json")
                ):
                    raise ValueError("Invalid projected control")
                frozen = snapshot["context"]
            if progress and snapshot != read_json(source / "snapshot.json"):
                raise ValueError("Historical replay context changed")
            if (
                snapshot
                != {
                    "source_turn": turn,
                    "query": row["questions"][-1],
                    "context": frozen,
                }
                or snapshot_hash(snapshot) != replay["snapshot_sha256"][str(task)]
            ):
                raise ValueError(f"Different frozen input for task {task}")
            if not (trial / "results.json").exists():
                continue
            projected = frozen
            if replay.get("persistent_subspaces"):
                from .websearch_persistent import audit as audit_index

                projected = audit_index(
                    trial, snapshot, read_json(trial / "archive.json")
                )
            if replay.get("overlap"):
                from .websearch_overlap import audit as audit_overlap

                if replay.get("entity_subspaces"):
                    from .websearch_memberships import audit_entities as audit_overlap
                elif replay.get("memberships_first"):
                    from .websearch_memberships import audit as audit_overlap
                projected = audit_overlap(
                    trial, snapshot, read_json(trial / "archive.json")
                )
            if replay.get("concept_sets"):
                from .websearch_sets import audit as audit_sets

                if replay.get("relational_sets"):
                    from .websearch_relations import audit as audit_sets
                projected = audit_sets(
                    trial, snapshot, read_json(trial / "archive.json")
                )
            if replay.get("linked_recall"):
                from .websearch_linked import audit as audit_projection

                projected = audit_projection(
                    trial, snapshot, read_json(trial / "archive.json")
                )
            if read_json(trial / "step-0.json")["prior"] != projected:
                raise ValueError("Different context in replay checkpoint")
            control = next(
                x
                for x in trace_rows(source / "author_calls.jsonl")
                if x["turn"] == original_turn
            )
            calls = list(trace_rows(trial / "author_calls.jsonl"))
            competing = replay["actor_protocol"] == "competing-candidates-v1"
            historical = (
                progress or replay["actor_protocol"] == "historical-evidence-v1"
            )
            if historical:
                archive = read_json(trial / "archive.json")
                if (
                    snapshot_hash(archive) != replay["archive_sha256"][str(task)]
                    or archive["turns"] != turn
                    or any(
                        not 0 <= e["turn"] < turn for e in archive["entries"].values()
                    )
                ):
                    raise ValueError("Invalid history snapshot")
            if not calls or (
                not (competing or historical)
                and calls[0]["messages"] != control["messages"]
            ):
                raise ValueError(f"Different initial prompt for task {task}")
            initial = json.loads(control["messages"][-1]["content"])
            if (
                replay.get("linked_recall")
                or replay.get("concept_sets")
                or replay.get("overlap")
                or replay.get("persistent_subspaces")
            ):
                import re

                initial["PCMS"] = re.sub(r"(?m)^\[confirmed\]", "[source]", projected)
            offset = 0
            if replay.get("independent_clues"):
                from .websearch_clues import audit

                offset = audit(
                    trial,
                    snapshot["query"],
                    read_json(trial / "step-0.json")["history"],
                )
            if progress:
                decisions = [
                    x["data"]
                    for x in trace_rows(trial / "timeline.jsonl")
                    if x["title"] == "Recall progress"
                ]
                stalls = {x["step"] for x in decisions if x["stalled"]}
                inspections = 0
            for idx, call in enumerate(calls):
                menu = json.loads(call["messages"][-1]["content"])
                if (
                    replay.get("concept_sets")
                    or replay.get("overlap")
                    or replay.get("persistent_subspaces")
                ) and call["messages"][0] != control["messages"][0]:
                    raise ValueError("Actor instructions changed")
                if progress:
                    if menu.get("check_stage") == "inspect":
                        inspections += 1
                        if not menu["choices"] or any(
                            not c.startswith("open:") for c in menu["choices"]
                        ):
                            raise ValueError("Fresh source inspection bypassed")
                    if idx + offset in stalls and "recall" in menu["choices"]:
                        raise ValueError("Stale recall was immediately available")
                expected = dict(initial)
                if replay.get("epistemic"):
                    from .epistemic import classify
                    from .websearch_epistemic import project

                    expected["PCMS"] = project(frozen, archive["docs"])
                    for hit in menu.get("history", {}).get("hits", {}).values():
                        if hit.get("state") != classify(hit["kind"]):
                            raise ValueError("Incorrect evidence state")
                if historical:
                    if idx + offset == 0 and menu.get("history"):
                        raise ValueError("History supplied before first action")
                    for pid, item in menu.get("history", {}).get("hits", {}).items():
                        original_item = archive["entries"][pid]
                        if (
                            original_item["kind"] != item["kind"]
                            or original_item["turn"] + 1 != item["session"]
                            or (
                                menu["passages"].get(pid)
                                if item["kind"] == "source"
                                else item["text"]
                            )
                            != original_item["text"][:400]
                        ):
                            raise ValueError("Archived evidence changed")
                if competing:
                    route = replay["branches"][idx // 2] if idx < 6 else None
                    if menu.get("route") != route:
                        raise ValueError("Unexpected branch order")
                    if route in ("independent", "alternative"):
                        if set(menu) - {
                            "route",
                            "stage",
                            "PCMS",
                            "main_question",
                            "current_question",
                            "final",
                            "search",
                            "hits",
                        }:
                            raise ValueError(
                                "Unexpected information in an isolated branch"
                            )
                        expected["PCMS"] = ""
                if any(
                    menu[k] != expected[k]
                    for k in ("PCMS", "main_question", "current_question", "final")
                ):
                    raise ValueError(f"Replay input changed during task {task}")
            row = {"questions": row["questions"][-1:], "answers": row["answers"][-1:]}
        after = final_record(retry, task, row, scorer, final_only=bool(replay))
        if after is not None:
            if progress:
                after.update(inspect_menus=inspections, stalled_recalls=len(stalls))
                if replay.get("semantic"):
                    after["scanned"] = audit_discovery(
                        trial, archive, snapshot["query"]
                    )
                if replay.get("linked_recall"):
                    after["link_trace"] = linked_use(trial)
                if replay.get("persistent_subspaces"):
                    from .websearch_persistent import attribution

                    after["indexed"] = attribution(trial)
                if replay.get("concept_sets"):
                    after["set_trace"] = set_use(
                        trial, relational=replay.get("relational_sets", False)
                    )
                if replay.get("relational_sets"):
                    after["relations"] = relation_use(trial, calls)
                if replay.get("overlap"):
                    after["overlap"] = overlap_use(trial, calls)
                    if replay.get("memberships_first"):
                        after["memberships"] = membership_use(trial, source)
                    after["scanned"] = len(
                        read_json(trial / "semantic-index.json")["scores"]
                    )
                if replay.get("multihop") or replay.get("semantic"):
                    after["visible_paths"] = visible_paths(
                        trial, calls, semantic=replay.get("semantic", False)
                    )
                if replay.get("candidate_memory"):
                    after.update(working_retention(trial, calls))
                if replay.get("independent_clues"):
                    after["planned_searches"] = offset
                if replay.get("epistemic"):
                    for case, result in [(source, before), (trial, after)]:
                        history = read_json(case / "step-0.json")["history"]
                        result.update(
                            prior_searches(history, archive, snapshot["query"])
                        )
                if replay.get("contradiction_review"):
                    history = read_json(trial / "step-0.json")["history"]
                    reviews = [h for h in history if "review" in h]
                    if any(
                        (h["action"] == "finish") == h["review"]["blocked"]
                        for h in reviews
                    ):
                        raise ValueError(
                            "Conflict outcome disagrees with executed action"
                        )
                    if after["unanswered"] == 0 and (
                        not reviews or "review" not in history[-1]
                    ):
                        raise ValueError("Answer bypassed review")
                    after.update(
                        reviewed=len(reviews),
                        reviewed_blocked=sum(h["review"]["blocked"] for h in reviews),
                        review_invalid=sum(
                            h["review"]["verdict"]["status"] == "invalid"
                            for h in reviews
                        ),
                    )
            pairs[task] = {"baseline": before, "trial": after}
    report = {"completed": len(pairs), "target": len(ids), "pairs": pairs}
    for side in ("baseline", "trial"):
        records = [pair[side] for pair in pairs.values()]
        report[side] = {
            k: sum(r[k] for r in records)
            for k in (
                "passed",
                "exact",
                "inspected",
                "known_rub",
                "unpriced",
                "actions",
                "rejected",
                "repeated_searches",
                "redirected_duplicates",
                "blocked_finishes",
                "last_step",
                "fallback",
                "unanswered",
            )
        }
        report[side]["one_document_misses"] = sum(
            not r["passed"] and r["documents"] == 1 for r in records
        )
    report["recovered"] = [
        i
        for i, p in pairs.items()
        if p["trial"]["passed"] and not p["baseline"]["passed"]
    ]
    report["lost"] = [
        i
        for i, p in pairs.items()
        if p["baseline"]["passed"] and not p["trial"]["passed"]
    ]
    if replay and (replay.get("multihop") or replay.get("semantic")):
        report["recoveries_with_paths"] = [
            i for i in report["recovered"] if pairs[i]["trial"]["visible_paths"]
        ]
    if replay and replay.get("epistemic"):
        for side in ("baseline", "trial"):
            for name in ("searches", "prior_reuse"):
                report[side][name] = sum(p[side][name] for p in pairs.values())
    if replay and replay.get("candidate_memory"):
        trial = report["trial"]
        for metric in ("candidates", "supported_candidates", "visible_support"):
            trial[metric] = sum(p["trial"][metric] for p in pairs.values())
        trial["multiple_candidates"] = sum(
            p["trial"]["candidates"] > 1 for p in pairs.values()
        )
    if replay and len(pairs) == len(ids):
        baseline, trial = report["baseline"], report["trial"]
        report["targets"] = {
            "six_or_more": trial["passed"] >= 6,
            "retained": not report["lost"],
            "no_repeated_searches": trial["repeated_searches"] == 0,
            "cost_within_limit": None
            if baseline["unpriced"] or trial["unpriced"]
            else trial["known_rub"] < 1.10 * baseline["known_rub"],
        }
        if progress:
            report["targets"] = {
                "seven_or_more": trial["passed"] >= 7,
                "retained": not report["lost"],
                "recovered_two": len(report["recovered"]) >= 2,
                "at_most_one_at_limit": trial["last_step"] <= 1,
                "cost_within_limit": False
                if trial["known_rub"] > 40
                else None
                if trial["unpriced"]
                else True,
            }
        if replay.get("multihop") or replay.get("semantic"):
            report["targets"].pop("at_most_one_at_limit")
            report["targets"].update(
                two_recoveries_with_paths=len(report["recoveries_with_paths"]) >= 2,
                recorded_cost_under_15pct_growth=trial["known_rub"]
                < baseline["known_rub"] * 1.15,
                cost_within_limit=None
                if baseline["unpriced"] or trial["unpriced"]
                else trial["known_rub"] < baseline["known_rub"] * 1.15,
            )
        if replay.get("linked_recall"):
            # The predeclared mechanism here is the persistent link. Keep path
            # visibility and raw costs in the report as distinct diagnostics.
            report["recoveries_with_link_trace"] = [
                i
                for i in report["recovered"]
                if pairs[i]["trial"]["link_trace"]["cited_origins"]
                or pairs[i]["trial"]["link_trace"]["exact_lookup_steps"]
            ]
            report["targets"] = {
                "seven_or_more": trial["passed"] >= 7,
                "retained": not report["lost"],
                "recovered_two": len(report["recovered"]) >= 2,
                "two_recoveries_with_link_trace": len(
                    report["recoveries_with_link_trace"]
                )
                >= 2,
            }
        if replay.get("concept_sets"):
            report["recoveries_with_set_trace"] = [
                i
                for i in report["recovered"]
                if pairs[i]["trial"]["set_trace"]["cited_match_origins"]
                or pairs[i]["trial"]["set_trace"]["exact_lookup_steps"]
            ]
            report["targets"] = {
                "seven_or_more": trial["passed"] >= 7,
                "retained": not report["lost"],
                "recovered_two": len(report["recovered"]) >= 2,
                "two_recoveries_with_set_trace": len(
                    report["recoveries_with_set_trace"]
                )
                >= 2,
            }
        if replay.get("relational_sets"):
            traces = [p["trial"]["relations"] for p in pairs.values()]
            report["relations"] = {
                k: sum(t[k] for t in traces)
                for k in ("proposed", "new_memberships", "shown")
            }
            multi = sum(bool(t["multi_condition_subjects"]) for t in traces)
            report["relations"]["multi_condition_questions"] = multi
            report["targets"] = {
                "five_or_more": trial["passed"] >= 5,
                "six_new_memberships": report["relations"]["new_memberships"] >= 6,
                "three_multi_condition_questions": multi >= 3,
            }
        if replay.get("overlap"):
            traces = [pair["trial"]["overlap"] for pair in pairs.values()]
            report["overlap"] = {
                k: sum(t[k] for t in traces)
                for k in ("proposed", "verified", "shown", "selected", "tokens")
            }
            report["recoveries_with_overlap"] = [
                i
                for i in report["recovered"]
                if pairs[i]["trial"]["overlap"]["cited_origins"]
            ]
            report["targets"] = {
                "six_or_more": trial["passed"] >= 6,
                "retained": not report["lost"],
                "recovery_with_shared_evidence": bool(
                    report["recoveries_with_overlap"]
                ),
            }
        if replay.get("persistent_subspaces"):
            report["recoveries_with_indexed_sources"] = [
                i for i in report["recovered"] if pairs[i]["trial"]["indexed"]["cited"]
            ]
            report["targets"] = {
                "seven_or_more": trial["passed"] >= 7,
                "retained": not report["lost"],
                "recovery_cites_multi_passage_owner": bool(
                    report["recoveries_with_indexed_sources"]
                ),
            }
        if replay.get("memberships_first"):
            traces = [pair["trial"]["memberships"] for pair in pairs.values()]
            report["memberships"] = {
                k: sum(t[k] for t in traces) for k in ("sources", "checks")
            }
            report["memberships"].update(
                {
                    k: sum(len(t[k]) for t in traces)
                    for k in ("promoted", "shown", "new_to_both", "cited")
                }
            )
            report["recoveries_with_promoted_source"] = [
                i
                for i in report["recovered"]
                if pairs[i]["trial"]["memberships"]["cited"]
            ]
            report["targets"] = {
                "seven_or_more": trial["passed"] >= 7,
                "retained": not report["lost"],
                "recovery_with_promoted_source": bool(
                    report["recoveries_with_promoted_source"]
                ),
            }
        if replay.get("entity_subspaces"):
            report["entity_subspaces"] = {
                "extracted": sum(t["entities"] for t in traces),
                "without_matches": sum(len(t["unmatched"]) for t in traces),
                "targets": sum(len(t["targets"]) for t in traces),
                "visible_targets": sum(len(t["visible_targets"]) for t in traces),
            }
        if replay.get("candidate_memory"):
            report["targets"]["cost_within_limit"] = (
                None
                if baseline["unpriced"] or trial["unpriced"]
                else trial["known_rub"] < baseline["known_rub"] * 1.1
            )
            report["targets"]["visible_support_90pct"] = (
                trial["visible_support"] >= 0.9 * trial["supported_candidates"]
                if trial["supported_candidates"]
                else None
            )
        if replay.get("epistemic"):
            report["targets"]["less_prior_reuse"] = (
                trial["prior_reuse"] * baseline["searches"]
                < baseline["prior_reuse"] * trial["searches"]
                if trial["searches"] and baseline["searches"]
                else None
            )
        if replay["actor_protocol"] == "historical-evidence-v1":
            report["targets"].pop("no_repeated_searches")
            report["targets"].update(
                recovered_two=len(report["recovered"]) >= 2,
                within_steps=all(
                    p["trial"]["actions"] <= replay["max_steps"] for p in pairs.values()
                ),
                cost_within_limit=False
                if trial["known_rub"] >= 50
                else None
                if trial["unpriced"]
                else True,
            )
        if replay["actor_protocol"] == "competing-candidates-v1":
            report["targets"].pop("six_or_more")
            report["targets"].update(
                eight_or_more=trial["passed"] >= 8,
                recovered_four=len(report["recovered"]) >= 4,
                within_steps=all(
                    p["trial"]["actions"] <= replay["max_steps"] for p in pairs.values()
                ),
                cost_within_limit=None
                if trial["unpriced"]
                else trial["known_rub"] <= 50,
                stretch=trial["passed"] == 11
                and not trial["unpriced"]
                and trial["known_rub"] <= 40,
            )
    return report


def compare(original, retry):
    old, new = (read_json(p / "manifest.json") for p in (original, retry))
    for field in (
        "dataset_sha256",
        "search_env_sha256",
        "index_sha256",
        "model",
        "route",
        "max_steps",
        "memory_tokens",
        "pcms_read_mode",
        "seed",
        "temperature",
        "embedding_model",
        "jev_model",
        "actor_thinking",
        "actor_output_limit",
    ):
        if field not in old or old[field] != new[field]:
            raise ValueError(f"Incompatible {field}")
    if new.get("replay_from"):
        if new.get("persistent_subspaces"):
            from .websearch_persistent import register as register_persistent

            register_persistent(original, dict(new), retry)
        elif new.get("progress_from"):
            from .websearch_progress import register

            register(original, dict(new))
        if (
            new.get("progress_from", new["replay_from"]) != original.name
            or old["task_ids"] != new["task_ids"]
        ):
            raise ValueError("Replay requires the registered control and cohort")
        # Local turn zero represents the original last turn, never question one.
        return {
            "matched_finals": paired_finals(
                original, retry, new["task_ids"], replay=new
            )
        }
    a, b = questions(original), questions(retry)
    matched = a.keys() & b.keys()
    exposed = {p.parent.name for p in original.glob("task-*/step-*.json")}
    report = {
        "baseline_scored": summary(a, a.keys()),
        "paired_baseline": summary(a, matched),
        "paired_retry": summary(b, matched),
        "additional_on_attempted_tasks": summary(
            b, {i for i in b.keys() - matched if i[0] in exposed}
        ),
        "previously_unattempted_tasks": summary(
            b, {i for i in b if i[0] not in exposed}
        ),
    }
    if new.get("task_ids"):
        report["matched_finals"] = paired_finals(original, retry, new["task_ids"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("retry", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.original, args.retry), indent=2))
