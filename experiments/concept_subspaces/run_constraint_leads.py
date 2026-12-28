"""Test one unread-source branch on two matched finals before seven isolated tasks."""

import argparse
from hashlib import sha256
from pathlib import Path

from filelock import FileLock

from . import run_matrix as rm
from .lab_fresh_worker import publish
from .lab_trace import read_json
from .run_linked_fields import PROTOCOL as CONTROL
from .run_linked_fresh import FLAGS, FreshLinked
from .websearch_actor import MAX_STEPS
from .websearch_online import seal
from .websearch_replay import records, snapshot_hash

PROTOCOL = "constraint-leads-v1"
COVERAGE = "entity-clue-coverage-v1"
COVERAGE_HYPOTHESIS = (
    "The previous two finals missed an observed profile ranked sixth globally "
    "and an unseen subject whose preview won its clue below the cutoff. Rank "
    "the requested field within each established subject's previews, select "
    "the strongest local winner, and let every unresolved condition nominate "
    "its top preview regardless of absolute score. Spend existing actions on "
    "unique nominees and keep the original evidence checks."
)
COVERAGE_EXPECTED = (
    "Require 2/2 released passes on the identical frozen histories before seven "
    "fresh tasks. In the trace, look for an entity-specific field winner and a "
    "low-scoring clue winner opened and used in final citations. Report actual "
    "opens, citations, strict matches, costs, unknown prices and wall time. "
    "Target 7/7 from empty memory retaining all five prior successes. Keep "
    "the same models, index and 30 actions per question. Selected development "
    "tasks only. No extra attempts after an incorrect answer."
)
HYPOTHESIS = (
    "In the fresh 5/11 trial, two lost answers had relevant previews in the "
    "task history or current search, but the actor never opened the documents. "
    "Replace only the last planned search branch with up to three direct opens "
    "chosen by Jev for the requested field and individual unresolved conditions. "
    "Keep the original reader, verifier, models and action allowance otherwise fixed."
)
EXPECTED = (
    "Both missed finals must pass the released scorer on exactly the recorded "
    "pre-final histories before the seven full tasks may start. Target 7/7 fresh, "
    "retaining all five previous successes. For each recovery look for a newly "
    "selected document opened and cited in the final answer. Report strict "
    "matches separately, enforce 30 actions per question and aim for at most 10% "
    "more known task charges than the matching control. Report setup and unknown "
    "charges separately. One trajectory per task. These are selected development cases."
)
MODULES = (
    "constraint_leads.py",
    "websearch_constraint_leads.py",
    "lab_fresh_worker.py",
    Path(__file__).name,
)


def select_tasks(cohort, previous, misses, qualified=None):
    if (
        len(cohort) != 11
        or len(set(cohort)) != 11
        or len(set(previous)) != 5
        or len(misses) != 2
        or len(set(misses)) != 2
        or set(misses) & set(previous)
        or not set(previous + misses) <= set(cohort)
    ):
        raise ValueError("Select exactly two different misses of the five-pass control")
    if qualified is None:
        return list(misses)
    if qualified != misses:
        raise ValueError("Both matched finals must pass before fresh sessions")
    return [task for task in cohort if task in previous or task in misses]


def charges(folder, rows, *, finals):
    total, unknown, count = 0.0, 0, 0
    for row in rows:
        turn = len(row["questions"]) - 1
        for line in records(folder / f"task-{row['id']}" / "usage.jsonl"):
            if finals and line["traveler"] != turn:
                continue
            count += 1
            total += float(line["cost_rub"] or 0)
            unknown += line["cost_rub"] is None
    return {"known_rub": round(total, 6), "unpriced": unknown, "requests": count}


def evidence(folder, row):
    turn = len(row["questions"]) - 1
    state = read_json(folder / f"task-{row['id']}" / f"step-{turn}.json")
    if state["pending"] or len(state["history"]) > MAX_STEPS:
        raise ValueError("Invalid final action history")
    lead = state.get("lead_review", {})
    selected = list(lead.get("selected", {}))
    opened = [
        a["argument"]
        for a in state["history"]
        if a["action"] == "get_document"
        and a["argument"] in selected
        and not a.get("error")
        and a["step"] >= lead["step"]
    ]
    cited = sorted({c["docid"] for c in state["citations"]} & set(opened))
    return {
        "id": row["id"],
        "actions": len(state["history"]),
        "evaluated": bool(lead),
        "selected": selected,
        "opened": opened,
        "cited": cited,
    }


class LeadTrial:
    def __init__(self, source, misses, screen=None, *, coverage_from=None):
        self.source = source
        self.screen = screen
        self.coverage_from = coverage_from
        self.protocol = COVERAGE if coverage_from else PROTOCOL
        self.misses = misses
        self.config = read_json(source / "manifest.json")
        cfg = self.config
        receipt = read_json(source / "verified-finals.json")
        if (
            cfg["actor_protocol"] != CONTROL
            or not cfg.get("fresh_linked")
            or cfg.get("replay_from")
            or cfg["online_protocol"] != rm.V2
            or not all(cfg.get(k) for k in FLAGS)
            or snapshot_hash(cfg["source_sha256"]) != receipt["source_sha256"]
        ):
            raise ValueError("Expected an audited fresh linked-fields control")
        self.control_rows = rm.runner.cohort(rm.runner.dataset(), cfg["task_ids"])
        self.previous, exact = rm.rescore(
            source, self.control_rows, rm.runner.load_source()
        )
        if self.previous != receipt["passed"] or exact != receipt["exact"]:
            raise ValueError("Control audit disagrees with released scores")
        self.ids = select_tasks(cfg["task_ids"], self.previous, misses)
        if coverage_from:
            baseline = read_json(coverage_from / "manifest.json")
            if (
                baseline.get("actor_protocol") != PROTOCOL
                or baseline.get("replay_from") != source.name
                or baseline["task_ids"] != self.ids
                or baseline.get("fresh_linked")
            ):
                raise ValueError("Coverage needs the previous matched two-final replay")
            rm.check_match(
                {**cfg, "task_ids": self.ids, "total_tasks": len(self.ids)}, baseline
            )
            original = rm.runner.cohort(self.control_rows, self.ids)
            saved, inputs = rm.freeze(source, coverage_from, original, write=False)
            if any(baseline[k] != h for k, h in inputs.items()):
                raise ValueError("Reference archive changed")
            rm.rescore(coverage_from, saved, rm.runner.load_source())
            self.reference = baseline
        if screen is not None:
            checked = self.verify_screen(screen)
            self.ids = select_tasks(
                cfg["task_ids"], self.previous, misses, checked["passed"]
            )
            self.approval = snapshot_hash(checked)

    def verify_screen(self, path):
        mf = read_json(path / "manifest.json")
        if (
            mf.get("replay_from") != self.source.name
            or mf["task_ids"] != self.misses
            or mf["actor_protocol"] != self.protocol
            or mf.get("coverage_from")
            != (self.coverage_from.name if self.coverage_from else None)
            or bool(mf.get("lead_coverage")) != bool(self.coverage_from)
            or not mf.get("constraint_leads")
            or mf.get("fresh_linked")
            or not all(mf.get(k) for k in FLAGS)
        ):
            raise ValueError("Different screen or source")
        rm.check_match(
            {**self.config, "task_ids": self.misses, "total_tasks": len(self.misses)},
            mf,
        )
        rows = rm.runner.cohort(self.control_rows, self.misses)
        frozen, hashes = rm.freeze(self.source, path, rows, write=False)
        if any(mf[k] != h for k, h in hashes.items()):
            raise ValueError("Frozen inputs changed")
        self.compare_inputs(path)
        for row in frozen:
            state = read_json(path / f"task-{row['id']}" / "step-0.json")
            if state["prior"] != row["snapshot"]["context"]:
                raise ValueError("Pre-final memory changed")
        return self.report(path, mf, frozen, rows, screen=True)

    def compare_inputs(self, path):
        if not self.coverage_from:
            return
        for task in self.misses:
            for name in ("snapshot.json", "archive.json", "indexed-recall.json"):
                relative = Path(f"task-{task}") / name
                if (path / relative).read_bytes() != (
                    self.coverage_from / relative
                ).read_bytes():
                    raise ValueError(f"Different replay input: {relative}")

    def register(self, out, rows, manifest):
        fresh = self.screen is not None
        rm.check_match(
            {**self.config, "task_ids": self.ids, "total_tasks": len(self.ids)},
            manifest,
        )
        if (
            out.resolve() in (self.source, self.screen, self.coverage_from)
            or manifest["actor_protocol"] != rm.V2
            or MAX_STEPS != 30
            or rows != rm.runner.cohort(self.control_rows, self.ids)
            or any(
                k in manifest for k in ("replay_from", "progress_from", "matrix_gate")
            )
            or any("snapshot" in row or len(row["questions"]) < 2 for row in rows)
            or fresh
            and any(out.glob("task-*/snapshot.json"))
        ):
            raise ValueError("Unexpected history or action allowance")
        hashes = manifest["source_sha256"]
        modules = (
            (*MODULES, "constraint_coverage.py") if self.coverage_from else MODULES
        )
        for file in (*self.config["source_sha256"], *modules):
            current = sha256(Path(__file__).with_name(file).read_bytes()).hexdigest()
            if (
                file != "run_websearch.py"
                and self.config["source_sha256"].get(file, current) != current
            ):
                raise ValueError("Control source changed: " + file)
            if hashes.get(file, current) != current:
                raise ValueError("Inconsistent source digest: " + file)
            hashes[file] = current
        if self.coverage_from:
            allowed = {
                "run_websearch.py",
                "run_constraint_leads.py",
                "websearch_constraint_leads.py",
            }
            for name, digest in self.reference["source_sha256"].items():
                if name not in allowed and hashes.get(name) != digest:
                    raise ValueError("Different source from prior replay: " + name)
        self.identity = snapshot_hash(hashes)
        manifest.update(
            case="Progressive Web Search · Unread sources · "
            + ("Seven fresh tasks" if fresh else "Two frozen finals"),
            actor_protocol=self.protocol,
            online_protocol=rm.V2,
            hypothesis=HYPOTHESIS,
            expected_results=EXPECTED,
            comparison_run=self.source.name,
            constraint_leads=True,
            fresh_linked=fresh,
            retain_passes=self.previous if fresh else [],
            target_passes=len(self.ids),
            final_recall=self.config["final_recall"]
            + " with per-condition unread source selection",
            verifier=self.config["verifier"],
            quoted_role_check=False,
            transport_reuse=self.config["transport_reuse"],
            **dict.fromkeys(FLAGS, True),
        )
        if self.coverage_from:
            manifest.update(
                case="Progressive Web Search · A + B · "
                + ("Seven fresh tasks" if fresh else "Two frozen finals"),
                hypothesis=COVERAGE_HYPOTHESIS,
                expected_results=COVERAGE_EXPECTED,
                lead_coverage=True,
                coverage_from=self.coverage_from.name,
                final_recall=self.config["final_recall"]
                + " with entity-local fields and one nomination per unresolved clue",
            )
        self.rows = rows
        if fresh:
            if read_json(self.screen / "manifest.json")["source_sha256"] != hashes:
                raise ValueError("Screen code and fresh trial differ")
            manifest.update(
                passed_screen=self.screen.name, screen_audit_sha256=self.approval
            )
            return rows
        frozen, inputs = rm.freeze(self.source, out, rows, write=True)
        self.compare_inputs(out)
        manifest.update(
            replay_from=self.source.name,
            total_questions=len(rows),
            history_scope="Identical pre-final context, archive and discovery per task. New final actions only.",
            source_index="Read-only frozen v2. No new historical writes.",
            **inputs,
        )
        return frozen

    def report(self, out, manifest, rows, controls, *, screen):
        passed, exact = rm.rescore(out, rows, rm.runner.load_source())
        totals = {"qualified": False}
        rm.check_replay_cost(
            out, totals
        )  # Only reconcile the ledger. This trial gates on accuracy.
        cost = charges(out, rows, finals=False)
        control = charges(self.source, controls, finals=screen)
        if self.coverage_from and screen:
            control = charges(self.coverage_from, rows, finals=False)
        result = {
            "passed": passed,
            "exact": exact,
            "target_met": len(passed) == len(rows),
            "source_sha256": snapshot_hash(manifest["source_sha256"]),
            "evidence": [evidence(out, row) for row in rows],
            "cost": cost,
            "control_cost": control,
            "known_rub": totals["known_rub"],
            "unpriced": totals["unpriced"],
        }
        if not self.coverage_from:
            result["cost_target_met"] = cost["known_rub"] <= control["known_rub"] * 1.10
        receipt = out / "lead-audit.json"
        if screen and self.screen is not None:
            if read_json(receipt) != result:
                raise ValueError("Missing or altered screen audit")
        else:
            seal(receipt, result)
        return result

    def verify(self, out, manifest):
        if snapshot_hash(manifest["source_sha256"]) != self.identity:
            raise ValueError("Changed trial")
        if self.screen is None:
            result = self.verify_screen(out)
        else:
            FreshLinked.verify(self, out, manifest)
            result = self.report(out, manifest, self.rows, self.rows, screen=False)
        print("Verified unread-source trial", result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lab-control", type=Path, required=True)
    parser.add_argument("--leads-from", required=True)
    parser.add_argument("--task-ids", nargs=2, type=int, required=True)
    parser.add_argument("--passed-screen")
    parser.add_argument("--coverage-from")
    args = parser.parse_args()
    out = args.out.resolve()
    source = rm.validate_folder(out.parent, args.leads_from)
    screen = (
        rm.validate_folder(out.parent, args.passed_screen)
        if args.passed_screen
        else None
    )
    reference = (
        rm.validate_folder(out.parent, args.coverage_from)
        if args.coverage_from
        else None
    )
    if out in (source, screen, reference):
        raise ValueError("Use a separate run")
    with FileLock(str(out / ".worker.lock"), timeout=0):
        trial = LeadTrial(source, args.task_ids, screen, coverage_from=reference)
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
