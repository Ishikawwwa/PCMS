"""Replay a saved heading decision. A verified pass releases a separate empty-start cohort."""

import argparse
from hashlib import sha256
from pathlib import Path

from filelock import FileLock

from . import run_matrix as rm
from .lab_fresh_worker import publish
from .lab_trace import atomic_json, read_json
from .run_linked_fresh import FLAGS, FreshLinked
from .run_search_rival import EVIDENCE_PROTOCOL
from .websearch_actor import MAX_STEPS, query_key
from .websearch_online import seal
from .websearch_replay import records, snapshot_hash

SCREEN = "intersection-decision-replay-v1"
FRESH = "fresh-preview-intersection-v1"
FEATURES = (
    *FLAGS,
    "constraint_leads",
    "lead_coverage",
    "rival_followup",
    "cited_candidates",
    "constraint_evidence",
)
HYPOTHESIS = (
    "A only. Prior search winners can lose a single clue ranking and remain unread "
    "while a weak answer spends its last branch searching an unrelated heading. "
    "When fewer than two clues support the current winner, inspect the strongest "
    "prior winner also leading an unresolved clue among the remaining previews."
)
EXPECTED = (
    "Observe the displaced heading, direct opening, evidence used in proposals and "
    "final citations. The released scorer must pass the replay before any fresh "
    "task starts. Count the original actions toward 30. Fresh target at least "
    "7/11 final answers with all six control passes retained, including the pilot "
    "task started empty. Report costs and time separately. Development cohort."
)


def prefix(task, turn, archive):
    """Rebuild the state before the only automatic heading lookup, from committed actions."""
    events = [
        e for e in records(task / "timeline.jsonl") if e["data"].get("turn") == turn
    ]
    (branch,) = [e for e in events if e["title"] == "Pair search follow-up"]
    step = branch["data"]["step"]
    if not branch["data"]["scheduled"] or not 1 < step < MAX_STEPS:
        raise ValueError("No scheduled follow-up to replay")
    (ranking,) = [
        e["data"]
        for e in events
        if e["seq"] < branch["seq"] and e["title"] == "Candidate ranking"
    ]
    saved = read_json(task / f"step-{turn}.json")
    pairs = saved["pair_search"]
    if (
        pairs["start"] != ranking["step"]
        or pairs["initial"]["review"]["winner"] != ranking["winner"]
        or pairs["initial"]["argument"] != ranking["submitted"]
        or saved["history"][step - 1]["argument"] != branch["data"]["query"]
        or "independent" in pairs
    ):
        raise ValueError("Inconsistent original decision")
    # These fields were fixed before this branch. Never copy a later review,
    # submitted answer, tool result, or the model caches of the completed run.
    state = {
        k: saved[k]
        for k in (
            "prior",
            "competition",
            "local_winners",
            "restored_candidates",
            "lead_review",
            "history_focus",
            "recall_stalled",
            "delivered_evidence",
            "discovery_searches",
        )
    }
    challenge = saved["challenge"]
    state["challenge"] = {
        k: challenge[k]
        for k in (
            "original",
            "subject",
            "roles",
            "probes",
            "first_step",
            "done",
            "rival_check",
            "request",
        )
        if k in challenge
    }
    state["challenge"]["ranking"] = ranking["rows"]
    state["pair_search"] = {
        k: pairs[k] for k in ("initial", "start", "pairs", "exploration_checked")
    }
    state["pair_search"]["done"] = False
    state.update(
        history=saved["history"][: step - 1],
        seen={},
        docs={},
        queries=[],
        pinned={},
        pending=None,
        answer="",
        citations=[],
    )
    entries = archive["entries"]
    for doc, key in state["competition"]["leads"].items():
        state["seen"][doc] = entries[key]["text"]
    actions = [
        e["data"]
        for e in records(task / "actions.jsonl")
        if e["data"]["turn"] == turn and e["data"]["step"] < step
    ]
    if len(actions) != step - 1:
        raise ValueError("Incomplete prefix")
    for j, (h, e) in enumerate(zip(state["history"], actions, strict=True), 1):
        move, result = e["decision"], e["observation"]
        if (
            j != h["step"]
            or j != e["step"]
            or any(move.get(k) != h[k] for k in ("action", "argument"))
        ):
            raise ValueError("Action journal does not match checkpoint")
        if j == state["lead_review"]["step"]:
            for entry in entries.values():
                doc = entry.get("docid")
                if entry["kind"] == "lead" and doc in state["lead_review"]["selected"]:
                    state["seen"].setdefault(doc, " ".join(entry["text"].split()))
        if h["error"]:
            continue
        if h["action"] == "search":
            state["queries"].append(query_key(h["argument"]))
            state["latest_hits"] = [str(x["docid"]) for x in result]
            state["seen"].update({str(x["docid"]): x["snippet"] for x in result})
        elif h["action"] == "get_document":
            doc = h["argument"]
            if (
                doc not in state["seen"]
                or str(result["docid"]) != doc
                or saved["docs"][doc] != result["text"]
            ):
                raise ValueError("Unverified opened source in prefix")
            state["docs"][doc] = result["text"]
        for key, value in move.get("keep", {}).items():
            state["pinned"].pop(key, None)
            state["pinned"][key] = value
        state["pinned"] = dict(list(state["pinned"].items())[-5:])
    if state["queries"] != saved["queries"][:-1] or any(
        doc not in state["docs"] for p in pairs["pairs"] for doc in p["hits"] or []
    ):
        raise ValueError("Incomplete historical branch")
    return state


def restore(base, out, row, write):
    frozen, hashes = rm.freeze(base, out, [row], write=write)
    original = base / f"task-{row['id']}"
    task = out / original.name
    turn = len(row["questions"]) - 1
    state = prefix(original, turn, read_json(task / "archive.json"))
    reads = read_json(original / f"online-{turn}" / "history-reads.json", {})
    # Only recall requests actually made in this prefix may supply evidence.
    focuses = {
        query_key(h["argument"])
        for h in state["history"]
        if h["action"] in ("search", "recall") and not h["error"]
    }
    if not reads.keys() <= focuses:
        raise ValueError("Post-decision recall result")
    path = task / "step-0.json"
    if write:
        seal(task / "history-reads.json", reads)
        seal(task / "decision-prefix.json", state)
        if not path.exists():
            atomic_json(path, state)
    restored = read_json(path)
    count = len(state["history"])
    if (
        read_json(task / "decision-prefix.json") != state
        or read_json(task / "history-reads.json") != reads
        or restored["history"][:count] != state["history"]
    ):
        raise ValueError("Replay history changed")
    hashes.update(prefix_sha256=snapshot_hash([state, reads]), prefix_steps=count)
    return frozen, hashes


def audit(base, screen, row, files):
    cfg = read_json(screen / "manifest.json")
    frozen, hashes = restore(base, screen, row, False)
    if (
        cfg["actor_protocol"] != SCREEN
        or cfg["source_sha256"] != files
        or cfg["replay_from"] != base.name
        or any(cfg[k] != v for k, v in hashes.items())
    ):
        raise ValueError("Different replay or reader")
    passed, exact = rm.rescore(screen, frozen, rm.runner.load_source())
    task = screen / f"task-{row['id']}"
    final = read_json(task / "step-0.json")
    actions = [e["data"] for e in records(task / "actions.jsonl")]
    tail = final["history"][hashes["prefix_steps"] :]
    if (
        not tail
        or final["pending"]
        or len(final["history"]) > MAX_STEPS
        or len(actions) != len(tail)
    ):
        raise ValueError("Invalid continuation")
    for num, (event, h) in enumerate(
        zip(actions, tail, strict=True), hashes["prefix_steps"] + 1
    ):
        if (
            num != event["step"]
            or num != h["step"]
            or any(h[k] != event["decision"].get(k) for k in ("action", "argument"))
        ):
            raise ValueError("Unverified replay action")
    choice = final["pair_search"].get("intersection")
    opened = choice and any(
        h["action"] == "get_document"
        and h["argument"] == choice["source"]
        and h["step"] == choice["step"]
        and not h["error"]
        for h in tail
    )
    if choice and not opened:
        raise ValueError("Expected direct opening missing")
    result = {
        "qualified": passed == [row["id"]],
        "passed": passed,
        "exact": exact,
        "prefix_steps": hashes["prefix_steps"],
        "new_steps": len(tail),
        "intersection": choice,
        "opened": bool(opened),
        "cited": sorted({x["docid"] for x in final["citations"]}),
        "final_sha256": snapshot_hash(final),
        "source_sha256": snapshot_hash(files),
    }
    costs = {"qualified": False}
    rm.check_replay_cost(screen, costs)
    result.update(known_rub=costs["known_rub"], unpriced=costs["unpriced"])
    return result


class IntersectionTrial(FreshLinked):
    def __init__(self, base, pilot, screen=None):
        self.control, self.pilot, self.screen = base, pilot, screen
        self.config = cfg = read_json(base / "manifest.json")
        self.ids = cfg["task_ids"]
        if (
            cfg["status"] != "complete"
            or cfg["actor_protocol"] != EVIDENCE_PROTOCOL
            or not all(cfg.get(k) for k in FEATURES)
            or cfg.get("replay_from")
            or pilot not in self.ids
            or len(set(self.ids)) != 11
            or len(self.ids) != 11
        ):
            raise ValueError("Expected the completed constraint evidence cohort")

    def register(self, out, rows, manifest):
        cfg = self.config
        rm.check_match(cfg, manifest)
        if (
            MAX_STEPS != 30
            or manifest["actor_protocol"] != rm.V2
            or rows != rm.runner.cohort(rm.runner.dataset(), self.ids)
            or out in (self.control, self.screen)
            or any(
                k in manifest for k in ("replay_from", "matrix_gate", "progress_from")
            )
        ):
            raise ValueError("Different trial settings")
        files = manifest["source_sha256"]
        for name in (
            *cfg["source_sha256"],
            "websearch_preview_intersection.py",
            Path(__file__).name,
        ):
            current = sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            if files.get(name, current) != current or (
                name != "run_websearch.py"
                and cfg["source_sha256"].get(name, current) != current
            ):
                raise ValueError("Changed source: " + name)
            files[name] = current
        self.identity = snapshot_hash(files)
        self.previous, _ = rm.rescore(self.control, rows, rm.runner.load_source())
        self.row = next(r for r in rows if r["id"] == self.pilot)
        manifest.update(
            **dict.fromkeys(FEATURES, True),
            preview_intersection=True,
            online_protocol=rm.V2,
            comparison_run=self.control.name,
            hypothesis=HYPOTHESIS,
            expected_results=EXPECTED,
            final_recall="Constraint evidence with one unread source intersection",
            verifier=cfg["verifier"],
            quoted_role_check=False,
            transport_reuse=cfg["transport_reuse"],
        )
        if self.screen is None:
            frozen, hashes = restore(self.control, out, self.row, True)
            manifest.update(
                actor_protocol=SCREEN,
                case="Web Search · A · Decision replay",
                task_ids=[self.pilot],
                total_tasks=1,
                total_questions=1,
                replay_from=self.control.name,
                history_scope="Original final up to the heading follow-up",
                source_index="Original pre-final archive and committed tool observations",
                **hashes,
            )
            return frozen
        gate = audit(self.control, self.screen, self.row, files)
        if not gate["qualified"] or gate != read_json(self.screen / "gate.json"):
            raise ValueError("Fresh work requires a verified passing replay")
        if (
            any(out.glob("task-*/snapshot.json"))
            or any(out.glob("task-*/decision-prefix.json"))
            or (not (out / "manifest.json").exists() and any(out.glob("task-*")))
        ):
            raise ValueError("Expected isolated empty initial memories")
        self.rows = rows
        manifest.update(
            actor_protocol=FRESH,
            case="Web Search · A · Fresh cohort",
            fresh_linked=True,
            matrix_gate=self.screen.name,
            gate_sha256=snapshot_hash(gate),
            retain_passes=self.previous,
            target_passes=7,
        )
        return rows

    def verify(self, out, manifest):
        if self.screen is not None:
            return super().verify(out, manifest)
        result = audit(self.control, out, self.row, manifest["source_sha256"])
        seal(out / "gate.json", result)
        print("Verified replay", result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lab-control", type=Path, required=True)
    parser.add_argument("--intersection-from", required=True)
    parser.add_argument("--decision-gate")
    parser.add_argument("--task-ids", nargs=1, type=int, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    base = rm.validate_folder(out.parent, args.intersection_from)
    screen = (
        rm.validate_folder(out.parent, args.decision_gate)
        if args.decision_gate
        else None
    )
    with FileLock(str(out / ".worker.lock"), timeout=0):
        trial = IntersectionTrial(base, args.task_ids[0], screen)
        original = rm.runner.atomic_json
        try:
            rm.runner.atomic_json = publish
            rm.runner.run(
                out,
                args.lab_control,
                trial.config["workers"],
                task_ids=trial.ids,
                candidate_check=True,
                persistent_subspaces=True,
                matrix_trial=trial,
            )
        finally:
            rm.runner.atomic_json = original
        manifest = read_json(out / "manifest.json")
        if manifest["status"] == "complete":
            trial.verify(out, manifest)


if __name__ == "__main__":
    main()
