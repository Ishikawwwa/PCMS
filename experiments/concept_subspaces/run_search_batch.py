"""Extend the frozen Web Search evaluation to untouched tasks, without a pilot."""

import argparse
from hashlib import sha256
from pathlib import Path

from filelock import FileLock

from .lab_recover_labels import reader_flags
from .run_search_rival import (
    ELIGIBLE_RIVAL, FreshLinked, audit_openings, branch_actions, publish,
    read_json, rm, seal, snapshot_hash,
)


HYPOTHESIS = (
    "The development result may reflect repeated exposure to the same tasks. "
    "Test whether the unchanged independent search and evidence-linked reader "
    "can reach the same final accuracy on previously untouched tasks."
)
EXPECTED = (
    "Target at least 7/11 official finals on the new batch. Check empty starts, "
    "independent first queries and whether skipped candidates lead to an executed "
    "lookup with a newly opened source cited in the final answer. Report exact "
    "matches, elapsed time, cost and unpriced requests. No score-driven retries."
)


class SearchBatch:
    def __init__(self, base, ids):
        cfg = self.config = read_json(base / "manifest.json")
        if (
            cfg["status"] != "complete" or cfg["actor_protocol"] != ELIGIBLE_RIVAL
            or cfg["online_protocol"] != rm.V2 or not cfg.get("fresh_linked")
            or cfg.get("replay_from") or cfg.get("progress_from")
            or len(ids) != 11 or len(set(ids)) != len(ids)
            or set(ids).intersection(cfg["task_ids"])
        ):
            raise ValueError("Expected a complete fresh reference and 11 different tasks")
        self.base, self.ids = base, ids
        self.rows = rm.runner.cohort(rm.runner.dataset(), ids)
        self.previous = []  # No matched baseline on these tasks.
        self.identity = snapshot_hash(cfg["source_sha256"])
        self.flags = reader_flags(cfg)

    def register(self, out, rows, manifest):
        cfg = self.config
        rm.check_match({**cfg, "task_ids": self.ids, "total_tasks": len(rows)}, manifest)
        if (
            rows != self.rows or out.resolve() == self.base.resolve()
            or manifest["actor_protocol"] != rm.V2 or not manifest["persistent_subspaces"]
            or manifest["max_steps"] != 30 or manifest.get("replay_from")
            or manifest.get("progress_from") or any(out.glob("task-*/snapshot.json"))
            or any(out.glob("task-*/decision-prefix.json"))
        ):
            raise ValueError("Expected isolated online tasks with the original settings")
        if not (out / "manifest.json").exists():
            used = {p.name for p in out.parent.glob("*websearch*/task-*") if p.is_dir()}
            if any(f"task-{i}" in used for i in self.ids):
                raise ValueError("Task already attempted in the lab")
        files = dict(manifest["source_sha256"])
        for name, digest in cfg["source_sha256"].items():
            if Path(name).name != name or sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() != digest:
                raise ValueError("Changed experiment source: " + name)
            files.setdefault(name, digest)
        if files != cfg["source_sha256"]:
            raise ValueError("Changed Web Search sources")
        manifest.update(
            case="Web Search · Unseen tasks · First eligible rival",
            batch_from=self.base.name,
            comparison_run=self.base.name,
            batch_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
            source_sha256=files,
            hypothesis=HYPOTHESIS,
            expected_results=EXPECTED,
            target_passes=7,
            **{k: cfg[k] for k in (
                "actor_protocol", "online_protocol", "fresh_linked", "final_recall",
                "quoted_role_check", "verifier", "transport_reuse",
            )},
            **self.flags,
        )
        return rows

    def verify(self, out, manifest):
        FreshLinked.verify(self, out, manifest)
        result = read_json(out / "verified-finals.json")
        cost = {"qualified": False}
        rm.check_replay_cost(out, cost)
        evidence = []
        for row in self.rows:
            folder = out / f"task-{row['id']}"
            turn = len(row["questions"]) - 1
            state = read_json(folder / f"step-{turn}.json")
            review = state.get("challenge", {})
            choice = review.get("rival_check")
            steps = branch_actions(folder, turn, state, choice)
            hits = review["probes"][choice["slot"]].get("hits") if choice else []
            opened = [doc for doc in hits or [] if any(
                s["action"] == "get_document" and s["argument"] == doc for s in steps
            )]
            evidence.append({
                "id": row["id"], "passed": row["id"] in result["passed"],
                "first_searches": audit_openings(out, row),
                "rival_scan": review.get("rival_scan", []), "reserved": choice,
                "executed": steps, "opened": opened,
                "cited": sorted(set(opened).intersection(c["docid"] for c in state["citations"])),
            })
        seal(out / "rival-audit.json", {
            "tested": len(self.rows), "passed": result["passed"], "exact": result["exact"],
            "target_met": result["accuracy_target"], "evidence": evidence,
            "known_rub": cost["known_rub"], "unpriced": cost["unpriced"],
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lab-control", type=Path, required=True)
    parser.add_argument("--batch-from", required=True)
    parser.add_argument("--task-ids", type=int, nargs=11, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    base = rm.validate_folder(out.parent, args.batch_from)
    with FileLock(str(out / ".worker.lock"), timeout=0):
        trial = SearchBatch(base, args.task_ids)
        original = rm.runner.atomic_json
        try:
            rm.runner.atomic_json = publish
            rm.runner.run(
                out, args.lab_control, trial.config["workers"], task_ids=trial.ids,
                candidate_check=True, persistent_subspaces=True, matrix_trial=trial,
            )
        finally:
            rm.runner.atomic_json = original
        manifest = read_json(out / "manifest.json")
        if manifest["status"] == "complete":
            trial.verify(out, manifest)


if __name__ == "__main__":
    main()
