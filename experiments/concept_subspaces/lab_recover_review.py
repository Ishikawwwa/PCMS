"""Recover a refused independent proposal without repeating a denied request.

The frozen runner cannot register a hold inside a pending review. Keep its saved
actions, the refusal and the other independent proposals. Never replace a
required action or use the expected answer to choose a candidate.
"""

import json
from contextlib import contextmanager
from hashlib import sha256

from filelock import FileLock, Timeout

from . import independent_answers as ia
from . import run_websearch as w
from . import websearch_constraint_evidence as evidence
from .websearch_independent import FORMAT_ERROR
from .websearch_online import seal
from .websearch_replay import records, snapshot_hash


PENDING_ERROR = "Unexpected pending action for chat refusal"


def review_hold(run, row):
    task = run / f"task-{row['id']}"
    turn = len(w.read_json(task / "results.json", []))
    path = task / f"step-{turn}.json"
    state = w.read_json(path)
    if (turn != len(row["questions"]) - 1 or not state or state["answer"]
            or state.get("pending") != {"review_stage": "Reading independent subspaces",
                                        "review_input": {}}
            or len(state["history"]) >= w.MAX_STEPS):
        raise ValueError("Expected a pending final independent review")
    progress, failure = list(records(task / "timeline.jsonl"))[-2:]
    data = failure["data"]
    if (progress["title"] != "Independent review progress"
            or progress["data"]["stage"] != "Independent answers"
            or progress["data"]["turn"] != turn
            or failure["title"] != "Polza request failed"
            or data["scope"] != {"group": f"search-{row['id']}", "turn": turn, "operation": "agent"}
            or "HTTP 403 for /api/v1/chat/completions (content restriction)" not in data["error"]):
        raise ValueError("No matching independent read refusal")
    for event in records(run / "timeline.jsonl"):
        if event["seq"] != data["request"]:
            continue
        prompt = event["data"]
        messages = prompt["payload"]["messages"]
        if (event["kind"] != "prompt" or prompt["search_task"] != row["id"]
                or prompt["scope"] != data["scope"] or len(messages) != 2
                or messages[0] != {"role": "system", "content": ia.READ}
                or messages[1]["role"] != "user"):
            raise ValueError("The rejected call was not an independent proposal")
        query = json.loads(messages[1]["content"])
        if query["request"] != row["questions"][turn]:
            raise ValueError("Changed review question")
        return {
            "id": row["id"], "turn": turn, "step": len(state["history"]) + 1,
            "remaining": 1, "endpoint": "chat", "stage": "independent_review",
            "reason": "Chat content restriction (HTTP 403)",
            "checkpoint_sha256": sha256(path.read_bytes()).hexdigest(),
            "journal_sha256": sha256((task / "pcms_memory.jsonl").read_bytes()).hexdigest(),
            "original_request": event["seq"], "input_hash": snapshot_hash(query),
            "position": progress["data"]["completed"] - 1,
            "spaces": progress["data"]["total"],
        }
    raise ValueError("Original refusal request not found")


def reader_for(hold, task):
    """Only the isolated repair process uses this reader. The ranker is unchanged."""
    audit = task / "review-gap.json"

    class Reviewed(evidence.ConstraintEvidenceReader):
        def read_spaces(self, request, spaces):
            batch = [ia.blind_input(self.query, request["field"], space) for space in spaces]
            hashes = [snapshot_hash(data) for data, _ in batch]
            receipt = w.read_json(audit)
            if receipt is None:
                pos = hold["position"]
                if (self.turn != hold["turn"] or len(batch) != hold["spaces"]
                        or not 0 <= pos < len(batch) or hashes[pos] != hold["input_hash"]):
                    raise ValueError("Independent review inputs changed")
                receipt = {"hold": hold, "unavailable": [hold["input_hash"]]}
                seal(audit, receipt)
            if receipt["hold"] != hold:
                raise ValueError("Refusal receipt changed")
            candidates, origins = [], []
            for pos, (data, schema) in enumerate(batch):
                self.progress("Independent answers", pos + 1, len(batch))
                refs = list(spaces[pos]["passages"])
                if hashes[pos] not in receipt["unavailable"]:
                    try:
                        raw = self.ask(ia.READ, data, schema)
                        candidate = ia.proposal(raw, spaces[pos])
                    except w.ChatRefused as exc:
                        if exc.reason != "content restriction":
                            raise
                        receipt["unavailable"].append(hashes[pos])
                        w.atomic_json(audit, receipt)
                    except ValueError as exc:
                        if str(exc) != FORMAT_ERROR:
                            raise
                        raw, candidate = {"format_error": str(exc)}, None
                if hashes[pos] in receipt["unavailable"]:
                    self.trace.emit("memory", "Independent proposal unavailable",
                                    turn=self.turn, space=pos, input_hash=hashes[pos],
                                    passages=refs, reason=hold["reason"])
                    continue
                self.trace.emit("memory", "Independent answer", turn=self.turn, space=pos,
                                response=raw, accepted=candidate is not None, passages=refs)
                if candidate:
                    candidates.append(candidate)
                    origins.append(pos)
            if batch and all(digest in receipt["unavailable"] for digest in hashes):
                raise RuntimeError("No independent reviews available")
            return candidates, origins

    return Reviewed


@contextmanager
def isolated_reader(hold, task):
    # run_task imports its reader inside the final turn. Only bind it in the
    # one-task helper process. No changes to the registered experiment files.
    original = evidence.ConstraintEvidenceReader
    evidence.ConstraintEvidenceReader = reader_for(hold, task)
    try:
        yield
    finally:
        evidence.ConstraintEvidenceReader = original


def reconcile_hold(run, row, hold):
    """After the frozen runner exits, turn its known pending-state error into
    the missing hold. Never write the primary report while it owns the lock.
    """
    try:
        with FileLock(str(run / ".worker.lock"), timeout=0):
            manifest = w.read_json(run / "manifest.json")
            if manifest["status"] != "failed" or manifest.get("error") != PENDING_ERROR:
                return False
            report = w.read_json(run / "progress.json")
            if report["workers"] or review_hold(run, row) != hold:
                raise ValueError("The interrupted review changed")
            holds = [item for item in report["blocked"] if item["id"] != row["id"]] + [hold]
            if (report["tasks"] + len(holds) != manifest["total_tasks"]
                    or report["questions"] + sum(h["remaining"] for h in holds)
                    != manifest["total_questions"]):
                raise ValueError("Additional unfinished questions require review")
            report.update(phase="blocked", blocked=holds)
            manifest["recovered_review_error"] = manifest.pop("error")
            manifest["status"] = "blocked"
            w.atomic_json(run / "progress.json", report)
            w.atomic_json(run / "partial-summary.json", report)
            w.atomic_json(run / "manifest.json", manifest)
            return True
    except Timeout:
        return False
