"""One fresh pilot. Only its verified final pass releases the rest of the cohort."""

import argparse
from hashlib import sha256
from pathlib import Path

from filelock import FileLock

from . import run_matrix as rm
from . import run_search_stability as control
from .lab_fresh_worker import publish
from .lab_trace import read_json
from .run_linked_fresh import FLAGS, FreshLinked
from .websearch_actor import MAX_STEPS, passages
from .websearch_online import seal
from .websearch_replay import records, snapshot_hash

PROTOCOL = "fresh-rival-followup-v1"
CITED_PROTOCOL = "fresh-cited-rival-v1"
EVIDENCE_PROTOCOL = "fresh-constraint-evidence-v1"
QUESTION_FIRST = "fresh-question-first-v1"
ELIGIBLE_RIVAL = "fresh-eligible-rival-v1"
ELIGIBLE_HYPOTHESIS = (
    "An ineligible first entry stopped review even though a lower-ranked "
    "alternative had supporting evidence. Walk the existing ranking until the "
    "first eligible rival can use the same single follow-up slot. Keep the "
    "independent opening search, nomination rules, verification and budgets fixed."
)
ELIGIBLE_EXPECTED = (
    "Look for a skipped entry followed by a reserved and executed lookup, an "
    "opened document and a citation supporting the final answer. Distinguish a "
    "pass without activation. Only a verified pilot final pass releases ten "
    "more fresh tasks. Target at least 7/11 retaining all six control passes. "
    "One trajectory per task, 30 actions per question. Report exact matches, "
    "known cost, missing prices and time. Development cohort."
)
QUESTION_HYPOTHESIS = (
    "An unsupported interpretation of the overall task distorted the initial "
    "query and kept relevant sources out of memory. For each question, form "
    "one extractive query in isolation before showing the actor the rest of the "
    "task. Keep preview intersection, incremental memory and verification fixed."
)
QUESTION_EXPECTED = (
    "Every first search uses the current question alone and consumes action 1 "
    "of 30. Check the actor input, returned IDs, opened sources and final citations "
    "separately. A verified pilot final pass releases ten fresh tasks once. "
    "Target 7/11 or better and retain the six passes from the last complete "
    "control. Report costs, unpriced requests, time and strict matches separately. "
    "One trajectory per task on this development cohort."
)
EVIDENCE_HYPOTHESIS = (
    "A + B. In the cited pilot the initial read contained both parts of an "
    "identifying fact. The final review dropped a passage and ranked the wrong "
    "subject first. Preserve retrieved and cited source passages in their own "
    "subspaces. Use Jev to find support and counterevidence for each identifying "
    "constraint independently, with adjacent context from the same opened source."
)
EVIDENCE_EXPECTED = (
    "Require a verified final pilot pass before releasing the other ten tasks. "
    "Target at least 7/11 final passes and retention of all six earlier successes. "
    "Check the added source IDs in Preserved source passages, changes in supported "
    "clues in Independent constraint evidence and the submitted citations. Look for "
    "the winner to gain a second identifying clue through preserved evidence. A "
    "pass alone cannot attribute a gain. Measure cost, time, unpriced requests and "
    "exact matches. Empty memory per task, 30 actions per question. Development only."
)
CITED_HYPOTHESIS = (
    "The last pilot restored a promising article but the planner omitted its subject. "
    "Let a prior answer nominate the missing candidate for the existing rival search "
    "when the same task's opened source verifies both its quote and its identity. "
    "Keep the normal ranking, verifier, final evidence requirements and action budget."
)
CITED_EXPECTED = (
    "Require a verified pilot final pass to unlock ten isolated fresh tasks. "
    "Target at least 7/11 final passes and retention of all six earlier successes. "
    "Trace the decision and citation link, reserved query, actual actions, opened "
    "sources, final citations and any change from the provisional answer. A pass "
    "without a cited nomination does not demonstrate this mechanism. Track exact "
    "matches, elapsed time, cost and unpriced requests. Development sample only."
)
HYPOTHESIS = (
    "A + B. In the previous fresh trial an opened article displaced its preview. "
    "A competing entity remained in memory but became ineligible for a follow-up. "
    "Preserve the original search membership and reuse the scored evidence. For "
    "a single-source answer reserve one existing probe for the leading unresolved "
    "rival, opening previously returned unread sources when available."
)
EXPECTED = (
    "Require the pilot's final answer to pass the released scorer before running "
    "the remaining ten. Target 7/11 or higher with all earlier passes retained. "
    "Look for a reserved rival, documents opened and a citation supporting a "
    "changed answer. Report a pass without activation separately. Empty memory "
    "per task, 30 actions per question, no score retries. Record exact matches, "
    "known cost, missing prices and time. Development sample only."
)


def branch_actions(task, turn, state, choice):
    """Attribute only committed final actions on the reserved branch, once per step."""
    if not choice:
        return []
    decisions = {}
    for event in records(task / "actions.jsonl"):
        data = event["data"]
        if data["turn"] == turn:
            decisions[data["step"]] = data["decision"]
    steps = []
    for h in state["history"]:
        action = decisions.get(h["step"], {})
        if (
            action.get("branch") == choice["slot"]
            and action.get("choice") in {"test_lead", "test_source"}
            and action.get("action") == h["action"]
            and action.get("argument") == h["argument"]
            and not h.get("error")
        ):
            steps.append({k: h[k] for k in ("step", "action", "argument")})
    return steps


class RivalTrial(control.FreshStability):
    def __init__(self, base, pilot):
        from .run_preview_intersection import FRESH

        cfg = self.config = read_json(base / "manifest.json")
        # A stability cohort is the control for A + B. Its completed pilot,
        # in turn, is the control for the isolated citation change.
        self.eligible_rival = cfg["actor_protocol"] == QUESTION_FIRST
        self.question_first = cfg["actor_protocol"] == FRESH or self.eligible_rival
        self.evidence = cfg["actor_protocol"] == CITED_PROTOCOL or self.question_first
        self.cited = cfg["actor_protocol"] == PROTOCOL or self.evidence
        if self.question_first and not self.eligible_rival:
            # An interrupted cohort still defines the settings and task order.
            # Never import its memory, partial scores or preview replay.
            ids = cfg["task_ids"]
            if (
                cfg["status"] not in {"complete", "failed", "blocked", "stopped"}
                or cfg["total_tasks"] != len(ids)
                or not all(cfg.get(k) for k in (
                    "lead_coverage", "constraint_leads", "rival_followup",
                    "cited_candidates", "constraint_evidence", "preview_intersection",
                ))
                or not set(cfg["retain_passes"]).issubset(ids)
            ):
                raise ValueError("Expected the preceding fresh intersection cohort")
        elif self.cited:
            ids = cfg["planned_ids"]
            if (
                cfg["status"] != "complete"
                or not cfg.get("rival_followup")
                or cfg.get("first_wave") != [pilot]
                or cfg["task_ids"] != [pilot]
                or cfg["total_tasks"] != 1
                or cfg.get("followup_unlocked") is not False
                or (self.evidence and not cfg.get("cited_candidates"))
                or (self.eligible_rival and not all(cfg.get(k) for k in (
                    "question_first", "constraint_evidence", "preview_intersection",
                    "constraint_leads", "lead_coverage", "retention_control",
                )))
                or not set(cfg["retain_passes"]).issubset(ids)
            ):
                raise ValueError(
                    "Expected the completed pilot and its planned cohort"
                )
        else:
            ids = cfg["task_ids"]
            if (
                cfg["actor_protocol"] != control.PROTOCOL
                or cfg["status"] not in {"complete", "stopped", "blocked"}
                or not cfg.get("search_stability")
                or cfg["total_tasks"] != len(ids)
            ):
                raise ValueError("Expected the preceding fresh cohort")
        if (
            cfg.get("replay_from")
            or not cfg.get("fresh_linked")
            or cfg["online_protocol"] != rm.V2
            or not all(cfg.get(k) for k in FLAGS)
            or len(ids) != 11
            or len(set(ids)) != len(ids)
            or pilot not in ids
        ):
            raise ValueError("Expected the preceding fresh cohort and one pilot ID")
        self.base = base
        self.first = [pilot]
        self.ids = self.first + [i for i in ids if i != pilot]
        self.released = False

    def register(self, out, rows, manifest):
        rm.check_match(
            {**self.config, "task_ids": self.ids, "total_tasks": len(self.ids)},
            manifest,
        )
        old = read_json(out / "manifest.json", {})
        if (
            MAX_STEPS != 30
            or manifest["actor_protocol"] != rm.V2
            or any(
                k in manifest for k in ("replay_from", "progress_from", "matrix_gate")
            )
            or rows != rm.runner.cohort(rm.runner.dataset(), self.ids)
            or any("snapshot" in row or len(row["questions"]) < 2 for row in rows)
            or any(out.glob("task-*/snapshot.json"))
            or any(out.glob("task-*/decision-prefix.json"))
            or (not old and any(out.glob("task-*")))
            or out.resolve() == self.base.resolve()
        ):
            raise ValueError("An isolated online trial is required")
        files = manifest["source_sha256"]
        prior = self.config["source_sha256"]
        changed = {"run_websearch.py"}
        extra = ["websearch_rival.py", Path(__file__).name]
        if self.evidence:
            changed.add(Path(__file__).name)
            extra.extend(("constraint_evidence.py", "websearch_constraint_evidence.py"))
        elif self.cited:
            changed.update(("websearch_rival.py", Path(__file__).name))
        if self.question_first:
            changed.add("websearch_rival.py" if self.eligible_rival else "websearch_actor.py")
            extra.extend(("websearch_question_first.py", "clues.py"))
        for name in dict.fromkeys((*prior, *extra)):
            digest = sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            if (name not in changed and prior.get(name, digest) != digest) or files.get(
                name, digest
            ) != digest:
                raise ValueError("Changed control source: " + name)
            files[name] = digest
        self.identity = snapshot_hash(files)
        self.rows, self.rest = rows[:1], rows[1:]
        if old:
            self.previous = old["retain_passes"]
        elif self.cited:
            self.previous = list(self.config["retain_passes"])
        else:
            # Evaluation metadata only. The reader receives no prior scores or history.
            self.previous = [
                t["id"]
                for t in read_json(self.base / "progress.json")["taskRows"]
                if t["id"] in self.ids
                and len(t["scores"]) == t["count"]
                and t["scores"][-1]
            ]
        manifest.update(
            case="Progressive Web Search · A + B · Fresh pilot",
            rival_followup=True,
            actor_protocol=PROTOCOL,
            online_protocol=rm.V2,
            hypothesis=HYPOTHESIS,
            expected_results=EXPECTED,
            comparison_run=self.base.name,
            fresh_linked=True,
            lead_coverage=True,
            constraint_leads=True,
            first_wave=self.first,
            planned_ids=self.ids,
            followup_unlocked=False,
            task_ids=self.first,
            total_tasks=1,
            total_questions=len(rows[0]["questions"]),
            retain_passes=self.previous,
            target_passes=7,
            quoted_role_check=False,
            final_recall="Preserve discovery opportunities and reserve one rival follow-up",
            verifier=self.config["verifier"],
            transport_reuse=self.config["transport_reuse"],
            **dict.fromkeys(FLAGS, True),
        )
        if self.cited:
            manifest.update(
                case="Progressive Web Search · Cited candidates · Fresh pilot",
                actor_protocol=CITED_PROTOCOL,
                cited_candidates=True,
                hypothesis=CITED_HYPOTHESIS,
                expected_results=CITED_EXPECTED,
                final_recall="Allow source-linked earlier decisions to nominate a missing rival",
            )
        if self.evidence:
            manifest.update(
                case="Progressive Web Search · Constraint evidence · Fresh pilot",
                actor_protocol=EVIDENCE_PROTOCOL,
                constraint_evidence=True,
                hypothesis=EVIDENCE_HYPOTHESIS,
                expected_results=EVIDENCE_EXPECTED,
                final_recall="Preserve retrieved and cited passages in candidate subspaces",
                verifier="Independent Jev support and conflict retrieval per subject and constraint",
            )
        if self.question_first:
            manifest.update(
                case="Web Search · Independent first search · Fresh pilot",
                actor_protocol=QUESTION_FIRST,
                question_first=True,
                preview_intersection=True,
                hypothesis=QUESTION_HYPOTHESIS,
                expected_results=QUESTION_EXPECTED,
                final_recall=self.config["final_recall"],
                verifier=self.config["verifier"],
                retention_control=self.config["comparison_run"],
            )
        if self.eligible_rival:
            manifest.update(
                case="Web Search · First eligible rival · Fresh pilot",
                actor_protocol=ELIGIBLE_RIVAL,
                eligible_rival=True,
                hypothesis=ELIGIBLE_HYPOTHESIS,
                expected_results=ELIGIBLE_EXPECTED,
                final_recall="Scan ranked alternatives for one eligible follow-up",
                retention_control=self.config["retention_control"],
            )
        if old.get("followup_unlocked"):
            if not (out / "first-wave.json").is_file() or not self.qualified(
                out, rm.runner.load_source()
            ):
                raise ValueError(
                    "Cannot resume the cohort without a verified pilot pass"
                )
            self.unlock(manifest)
        elif any((out / f"task-{r['id']}").exists() for r in self.rest):
            raise ValueError("Follow-up data exists before the gate")
        return self.rows

    def qualified(self, out, mod):
        # Reconstruct pilot scores from every saved step. Seal the verdict and
        # verify it again on recovery, including a crash during the transition.
        if self.question_first:
            audit_openings(out, self.rows[0])
        self.check_first(out, mod)
        result = read_json(out / "first-wave.json")["scores"][0]
        return result["passed"] is True

    def unlock(self, manifest):
        self.released = True
        self.rows = self.rows[:1] + self.rest
        manifest.update(
            case=(
                "Web Search · First eligible rival · Fresh cohort"
                if manifest.get("eligible_rival")
                else "Web Search · Independent first search · Fresh cohort"
                if manifest.get("question_first")
                else "Progressive Web Search · Constraint evidence · Fresh cohort"
                if manifest.get("constraint_evidence")
                else "Progressive Web Search · Cited candidates · Fresh cohort"
                if manifest.get("cited_candidates")
                else "Progressive Web Search · A + B · Fresh cohort"
            ),
            followup_unlocked=True,
            task_ids=self.ids,
            total_tasks=len(self.rows),
            total_questions=sum(len(r["questions"]) for r in self.rows),
        )

    def followup(self, out, manifest, mod, summary):
        if self.released:
            return []
        if summary["blocked"] or summary["tasks"] != 1:
            raise ValueError("The pilot has not finished")
        passed = self.qualified(out, mod)
        if int(passed) != summary["success"]:
            raise ValueError("Pilot score disagrees with the pinned evaluator")
        if not passed:
            return []
        self.unlock(manifest)
        return self.rest

    def verify(self, out, manifest):
        if self.qualified(out, rm.runner.load_source()) != self.released:
            raise ValueError("Unexpected follow-up state")
        if not self.released:
            # No retention check was run. Do not count unattempted tasks as losses.
            self.previous = []
        FreshLinked.verify(self, out, manifest)
        result = read_json(out / "verified-finals.json")
        costs = {"qualified": False}
        rm.check_replay_cost(out, costs)
        evidence = []
        for row in self.rows:
            i = row["id"]
            task = out / f"task-{i}"
            turn = len(row["questions"]) - 1
            state = read_json(task / f"step-{turn}.json")
            review = state.get("challenge", {})
            choice = review.get("rival_check")
            branch = review["probes"][choice["slot"]] if choice else {}
            steps = branch_actions(task, turn, state, choice)
            opened = [
                doc
                for doc in branch.get("hits") or []
                if any(
                    h["action"] == "get_document" and h["argument"] == doc
                    for h in steps
                )
            ]
            cited = {c["docid"] for c in state["citations"]}
            original = (review.get("original") or {}).get("argument")
            evidence.append(
                {
                    "id": i,
                    "passed": i in result["passed"],
                    "reserved": choice,
                    "cited_nomination": bool(choice and choice.get("source_link")),
                    "executed": steps,
                    "opened": opened,
                    "cited": sorted(cited.intersection(opened)),
                    "changed_answer": original is not None
                    and original != state["answer"],
                }
            )
            if self.evidence:
                submitted = {
                    pid
                    for doc in cited
                    for pid, row in passages(doc, state["docs"][doc]).items()
                    if row in state["citations"]
                }
                evidence[-1]["constraint_checks"] = [
                    {
                        "subject": candidate["subject"],
                        "answer": candidate["answer"],
                        **candidate["constraint_evidence"],
                        "submitted_additions": [
                            pid for pid in candidate["constraint_evidence"]["added"]
                            if pid in submitted
                        ],
                    }
                    for candidate in review.get("ranking", [])
                    if "constraint_evidence" in candidate
                ]
            if self.question_first:
                evidence[-1]["first_searches"] = audit_openings(out, row)
            if self.eligible_rival:
                evidence[-1]["rival_scan"] = review.get("rival_scan", [])
        seal(
            out / "rival-audit.json",
            {
                "pilot_passed": self.released,
                "tested": len(self.rows),
                "passed": result["passed"],
                "exact": result["exact"],
                "retained": result["retained"] if self.released else None,
                "target_met": (
                    result["accuracy_target"] and (not self.question_first or not result["lost"])
                    if self.released else None
                ),
                "evidence": evidence,
                "known_rub": costs["known_rub"],
                "unpriced": costs["unpriced"],
            },
        )


def audit_openings(out, row):
    """Reconstruct each committed first action from its actual isolated prompt."""
    from .websearch_question_first import POLICY, opening, prompt

    folder = out / f"task-{row['id']}"
    calls = {
        r["turn"]: r for r in records(folder / "author_calls.jsonl")
        if r["messages"][0]["content"] == POLICY
    }
    actions = {
        r["data"]["turn"]: r["data"] for r in records(folder / "actions.jsonl")
        if r["title"] == "Search action" and r["data"]["step"] == 1
    }
    audit = []
    for turn, question in enumerate(row["questions"]):
        call = calls[turn]
        decision = opening(question, call["response"])
        event = actions[turn]
        state = read_json(folder / f"step-{turn}.json")
        first = state["history"][0]
        if (
            call["messages"] != [
                {"role": "system", "content": POLICY},
                {"role": "user", "content": prompt(question)},
            ]
            or {k: v for k, v in event["decision"].items() if k != "recall_progress"} != decision
            or not isinstance(event["observation"], list)
            or first["step"] != 1 or first["error"]
            or first["action"] != "search" or first["argument"] != decision["argument"]
        ):
            raise ValueError("Unverified independent first search")
        hits = [str(h["docid"]) for h in event["observation"]]
        audit.append({
            "turn": turn, "query": decision["argument"], "source": decision["source"],
            "hits": hits,
            "opened": [doc for doc in hits if doc in state["docs"]],
            "cited": sorted(set(hits) & {c["docid"] for c in state["citations"]}),
        })
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lab-control", type=Path, required=True)
    parser.add_argument(
        "--rival-from",
        required=True,
        help="Use a stability cohort, rival pilot, fresh intersection cohort or question-first pilot.",
    )
    parser.add_argument("--task-ids", type=int, nargs=1, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    base = rm.validate_folder(out.parent, args.rival_from)
    with FileLock(str(out / ".worker.lock"), timeout=0):
        trial = RivalTrial(base, args.task_ids[0])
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
