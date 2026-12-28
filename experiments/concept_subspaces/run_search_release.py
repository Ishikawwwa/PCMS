"""One managed run for a variable-size extension of the frozen Web Search evaluation."""

import argparse
from hashlib import sha256
from pathlib import Path

from filelock import FileLock

from .lab_publish_recovery import verified
from .lab_recover_labels import reader_flags
from .run_search_batch import SearchBatch
from .run_search_rival import (
    ELIGIBLE_RIVAL, audit_openings, branch_actions, publish, read_json,
    rm, seal, snapshot_hash,
)


class ReleaseBatch(SearchBatch):
    """Keep the original batch and its fixed 11-task verification reproducible."""

    def __init__(self, base, ids):
        cfg = self.config = read_json(base / "manifest.json")
        if (cfg["status"] != "complete" or cfg["actor_protocol"] != ELIGIBLE_RIVAL
                or cfg["online_protocol"] != rm.V2 or not cfg.get("fresh_linked")
                or cfg.get("replay_from") or cfg.get("progress_from")
                or set(ids).intersection(cfg["task_ids"])):
            raise ValueError("Expected a complete fresh reference and distinct new tasks")
        self.base, self.ids = base, ids
        self.rows = rm.runner.cohort(rm.runner.dataset(), ids)
        self.identity = snapshot_hash(cfg["source_sha256"])
        self.flags = reader_flags(cfg)

    def register(self, out, rows, manifest):
        super().register(out, rows, manifest)
        n = len(rows)
        target = (7 * n + 10) // 11
        manifest.update(
            release_driver_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
            target_passes=target,
            expected_results=(
                f"Target at least {target}/{n} official finals on previously untouched tasks. "
                "Check empty starts, independent first queries, and whether a skipped "
                "candidate leads to an executed lookup and a newly cited document. "
                "Report exact matches, elapsed time, cost and unpriced requests. "
                "No score-driven retries."
            ),
        )
        return rows

    def verify(self, out, manifest):
        # The pilot verifier hardcodes seven successes and matched retention.
        # New tasks have no paired baseline. Use the same official scorer.
        if snapshot_hash(manifest["source_sha256"]) != self.identity:
            raise ValueError("Changed experiment sources")
        scorer = rm.runner.load_source()
        passed, exact = rm.rescore(out, self.rows, scorer)
        cost = {"qualified": False}
        rm.check_replay_cost(out, cost)
        checks, evidence = [], []
        for row in self.rows:
            key = row["id"]
            folder = out / f"task-{key}"
            results = verified(scorer, row, folder)
            turn = len(row["questions"]) - 1
            states = [read_json(folder / f"step-{i}.json") for i in range(turn+1)]
            final = states[-1]
            if (len(results) != turn+1 or states[0]["prior"]
                    or any(s["pending"] or len(s["history"]) > manifest["max_steps"] for s in states)
                    or (folder / "snapshot.json").exists()):
                raise ValueError(f"Unexpected history for task {key}")
            events = {}
            for entry in rm.records(folder / "actions.jsonl"):
                action = entry["data"]
                if action["turn"] < turn:
                    events[action["turn"], action["step"]] = action
            archive = rm.build_history(folder, turn, events)
            path = folder / f"online-{turn}"
            if (read_json(path / "archive.json") != archive
                    or read_json(path / "indexed-recall.json")["context"] != final["prior"]
                    or sum(1 for _ in rm.records(folder / "pcms_memory.jsonl")) != turn):
                raise ValueError(f"Unverified final memory for task {key}")
            decision = final.get("linked_fields", {}).get("decision")
            if decision and decision["after"] != final["answer"]:
                raise ValueError("Final decision disagrees with submission")
            checks.append(dict(
                id=key, questions=turn+1, initial_context_empty=True,
                archive_sha256=snapshot_hash(archive), documents=len(archive["docs"]),
                actions=[len(s["history"]) for s in states], decision=decision, passed=key in passed,
            ))
            review = final.get("challenge", {})
            choice = review.get("rival_check")
            steps = branch_actions(folder, turn, final, choice)
            hits = review["probes"][choice["slot"]].get("hits") if choice else []
            opened = [doc for doc in hits or [] if any(
                s["action"] == "get_document" and s["argument"] == doc for s in steps
            )]
            evidence.append(dict(
                id=key, passed=key in passed, first_searches=audit_openings(out, row),
                rival_scan=review.get("rival_scan", []), reserved=choice, executed=steps,
                opened=opened, cited=sorted(set(opened) & {c["docid"] for c in final["citations"]}),
            ))
        target = manifest["target_passes"]
        common = dict(tested=len(self.rows), passed=passed, exact=exact, target_passes=target,
                      known_rub=cost["known_rub"], unpriced=cost["unpriced"])
        seal(out / "rival-audit.json", dict(common, evidence=evidence, target_met=len(passed) >= target))
        seal(out / "verified-finals.json", dict(common, checks=checks, source_sha256=self.identity,
                                                accuracy_target=len(passed) >= target))
        print("Verified fresh finals", passed, "exact", exact, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lab-control", type=Path, required=True)
    parser.add_argument("--batch-from", required=True)
    parser.add_argument("--task-ids", type=int, nargs="+", required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    base = rm.validate_folder(out.parent, args.batch_from)
    with FileLock(str(out / ".worker.lock"), timeout=0):
        trial = ReleaseBatch(base, args.task_ids)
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
