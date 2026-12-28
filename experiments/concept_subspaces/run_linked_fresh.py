"""Run the linked-fields reader with a new, private incremental journal per task."""

import argparse
from hashlib import sha256
from pathlib import Path

from filelock import FileLock

from . import run_matrix as rm
from .lab_trace import read_json
from .run_linked_fields import PROTOCOL
from .websearch_actor import MAX_STEPS, score
from .websearch_online import seal
from .websearch_replay import records, snapshot_hash

HYPOTHESIS = (
    "The 7/11 result reused pre-final memory. The live reader should recover the "
    "same level of final accuracy when each task builds its own evidence from zero. "
    "Earlier answers and sources may differ, including the passages needed at submission."
)
EXPECTED = (
    "At least 7 of 11 final answers pass the released scorer. Separately report "
    "which passes repeat, gains, losses and exact matches. Verify empty first reads, "
    "reconstruct each final archive from that task's actions and journal, and check "
    "the before and after answers for both field rules. Limit every question to 30 "
    "actions. Count all sessions, retries and setup in cost and wall time."
)
FLAGS = (
    "matrix",
    "evidence_challenge",
    "independent_answers",
    "corroborated_answers",
    "constraint_pairs",
    "supported_constraints",
    "linked_fields",
)


class FreshLinked:
    """The control supplies settings and evaluation targets only. Never copy a task."""

    def __init__(self, control):
        self.control = control
        self.config = read_json(control / "manifest.json")
        if (
            not self.config
            or self.config.get("status") != "complete"
            or self.config.get("actor_protocol") != PROTOCOL
            or not self.config.get("replay_from")
            or not all(self.config.get(key) for key in FLAGS)
        ):
            raise ValueError("Expected a complete linked-fields replay")
        report = read_json(control / "search-summary.json")
        self.ids = self.config["task_ids"]
        seen = {t["id"]: t["scores"] for t in report["taskRows"]}
        if (
            len(set(self.ids)) != 11
            or len(self.ids) != 11
            or set(seen) != set(self.ids)
            or report["tasks"] != 11
            or len(report["taskRows"]) != 11
            or report["blocked"]
            or any(len(scores) != 1 for scores in seen.values())
        ):
            raise ValueError("Incomplete control")
        self.previous = [i for i in self.ids if seen[i][-1]]
        if self.previous != read_json(control / "linked-fields.json")["passed"]:
            raise ValueError("Inconsistent control scores")

    def register(self, out, rows, manifest):
        rm.check_match(self.config, manifest)
        if (
            out.resolve() == self.control.resolve()
            or manifest["actor_protocol"] != rm.V2
            or MAX_STEPS != 30
            or manifest["max_steps"] != MAX_STEPS
            or [row["id"] for row in rows] != self.ids
            or any(
                key in manifest
                for key in ("replay_from", "progress_from", "matrix_gate")
            )
            or any("snapshot" in row or len(row["questions"]) < 2 for row in rows)
            or any(out.glob("task-*/snapshot.json"))
        ):
            raise ValueError("Expected full online tasks with private memory")
        hashes = manifest["source_sha256"]
        for file, expected in self.config["source_sha256"].items():
            current = sha256(Path(__file__).with_name(file).read_bytes()).hexdigest()
            if current != expected or hashes.get(file, current) != current:
                raise ValueError("Changed trial source: " + file)
            hashes[file] = current
        hashes[Path(__file__).name] = sha256(Path(__file__).read_bytes()).hexdigest()
        self.identity = snapshot_hash(hashes)
        manifest.update(
            case="Progressive Web Search · Linked fields · From scratch",
            actor_protocol=PROTOCOL,
            online_protocol=rm.V2,
            hypothesis=HYPOTHESIS,
            expected_results=EXPECTED,
            fresh_linked=True,
            comparison_run=self.control.name,
            retain_passes=self.previous,
            target_passes=7,
            final_recall=self.config["final_recall"],
            verifier=self.config["verifier"],
            quoted_role_check=False,
            transport_reuse=self.config["transport_reuse"],
            **dict.fromkeys(FLAGS, True),
        )
        self.rows = rows
        return rows

    def verify(self, out, manifest):
        if snapshot_hash(manifest["source_sha256"]) != self.identity:
            raise ValueError("Changed fresh trial")
        scorer = rm.runner.load_source()
        passed, exact = rm.rescore(out, self.rows, scorer)
        checks = []
        for row in self.rows:
            folder = out / f"task-{row['id']}"
            turn = len(row["questions"]) - 1
            states = [read_json(folder / f"step-{t}.json") for t in range(turn + 1)]
            if (
                states[0]["prior"]
                or any(s["pending"] or len(s["history"]) > MAX_STEPS for s in states)
                or (folder / "snapshot.json").exists()
            ):
                raise ValueError("Unexpected initial read or action history")
            events = {}
            for event in records(folder / "actions.jsonl"):
                data = event["data"]
                if data["turn"] < turn:
                    events[data["turn"], data["step"]] = data
            archive = rm.build_history(folder, turn, events)
            path = folder / f"online-{turn}"
            final = states[-1]
            if (
                read_json(path / "archive.json") != archive
                or read_json(path / "indexed-recall.json")["context"] != final["prior"]
                or sum(1 for _ in records(folder / "pcms_memory.jsonl")) != turn
            ):
                raise ValueError("Unverified final memory")
            decision = final.get("linked_fields", {}).get("decision")
            before = None
            if decision:
                if final["answer"] != decision["after"]:
                    raise ValueError("Final decision disagrees with submission")
                before = score(
                    scorer, {**final, "answer": decision["before"]}, row["answers"][-1]
                )["passed"]
            checks.append(
                {
                    "id": row["id"],
                    "questions": turn + 1,
                    "initial_context_empty": True,
                    "archive_sha256": snapshot_hash(archive),
                    "documents": len(archive["docs"]),
                    "actions": [len(s["history"]) for s in states],
                    "decision": decision,
                    "before_passed": before,
                    "passed": row["id"] in passed,
                }
            )
        summary = read_json(out / "search-summary.json")
        result = {
            "passed": passed,
            "exact": exact,
            "previous": self.previous,
            "retained": [i for i in self.previous if i in passed],
            "gained": [i for i in passed if i not in self.previous],
            "lost": [i for i in self.previous if i not in passed],
            "accuracy_target": len(passed) >= 7,
            "same_passes": set(passed) == set(self.previous),
            "checks": checks,
            "source_sha256": self.identity,
            "known_rub": summary["known_rub"],
            "unpriced": summary["unpriced"],
        }
        seal(out / "verified-finals.json", result)
        print("Verified fresh finals", passed, "exact", exact, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lab-control", type=Path, required=True)
    parser.add_argument("--fresh-linked-from", required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    control = rm.validate_folder(out.parent, args.fresh_linked_from)
    if out == control:
        raise ValueError("Use a separate folder")
    trial = FreshLinked(control)
    with FileLock(str(out / ".worker.lock"), timeout=0):
        rm.runner.run(
            out,
            args.lab_control,
            trial.config["workers"],
            task_ids=trial.ids,
            candidate_check=True,
            persistent_subspaces=True,
            matrix_trial=trial,
        )
        manifest = read_json(out / "manifest.json")
        if manifest["status"] == "complete":
            trial.verify(out, manifest)


if __name__ == "__main__":
    main()
