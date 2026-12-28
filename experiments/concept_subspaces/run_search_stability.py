"""One fresh development cohort, in two ordered waves under one run ID."""

import argparse
from hashlib import sha256
from pathlib import Path

from filelock import FileLock

from . import run_matrix as rm
from .lab_fresh_worker import publish
from .lab_trace import read_json
from .run_constraint_leads import COVERAGE
from .run_linked_fresh import FLAGS, FreshLinked
from .websearch_actor import MAX_STEPS
from .websearch_online import seal
from .websearch_replay import snapshot_hash

PROTOCOL = "fresh-search-stability-v1"
HYPOTHESIS = (
    "The previous fresh reader displaced a planned entity search, retained an "
    "unsupported proposal, and repeated a single source across sessions. Preserve "
    "exact subject probes. Break an unsupported tie only for a unique grounded "
    "value with an adjacent field term. When a single cited source repeats across "
    "decisions with unresolved clues, explore independent and competing searches "
    "and judge semantic hits before opening documents."
)
EXPECTED = (
    "Target 3/3 recoveries and retention of 4/4 previous passes, with at least "
    "7/11 released final passes. Check named search hits, verbatim replacement "
    "evidence and new cited documents from independent probes. Run all 11 once "
    "from empty memory, with 30 actions per question. Release the next eight "
    "after three verified finals irrespective of accuracy. Report exact matches, "
    "costs including setup, unknown charges and time. Development sample only."
)


class FreshStability:
    def __init__(self, base, first):
        cfg = self.config = read_json(base / "manifest.json")
        previous = read_json(base / "verified-finals.json")
        if (
            cfg["actor_protocol"] != COVERAGE
            or cfg["status"] != "complete"
            or not cfg["fresh_linked"]
            or cfg.get("replay_from")
            or cfg["online_protocol"] != rm.V2
            or not all(cfg.get(k) for k in FLAGS)
            or snapshot_hash(cfg["source_sha256"]) != previous["source_sha256"]
        ):
            raise ValueError("Expected the audited fresh coverage control")
        source = rm.validate_folder(base.parent, cfg["comparison_run"])
        full = read_json(source / "manifest.json")
        cohort = full["task_ids"]
        rm.check_match({**cfg, "task_ids": cohort, "total_tasks": len(cohort)}, full)
        if (
            len(cohort) != 11
            or len(set(cohort)) != 11
            or len(set(first)) != 3
            or len(first) != 3
            or full.get("replay_from")
            or full["status"] != "complete"
            or not set(cfg["task_ids"]) <= set(cohort)
            or set(first) != set(cfg["task_ids"]) - set(previous["passed"])
        ):
            raise ValueError("The first wave must cover the three earlier misses")
        self.previous = previous["passed"]
        self.base = base
        self.first = first
        self.ids = first + [i for i in cohort if i not in first]
        self.released = False

    def register(self, out, rows, manifest):
        rm.check_match(
            {**self.config, "task_ids": self.ids, "total_tasks": len(self.ids)},
            manifest,
        )
        if (
            MAX_STEPS != 30
            or manifest["actor_protocol"] != rm.V2
            or any(
                k in manifest for k in ("replay_from", "progress_from", "matrix_gate")
            )
            or rows != rm.runner.cohort(rm.runner.dataset(), self.ids)
            or any("snapshot" in row or len(row["questions"]) < 2 for row in rows)
            or any(out.glob("task-*/snapshot.json"))
            or (not (out / "manifest.json").exists() and any(out.glob("task-*")))
            or out.resolve() == self.base.resolve()
        ):
            raise ValueError("Expected isolated full tasks in a dedicated directory")
        files = manifest["source_sha256"]
        original = self.config["source_sha256"]
        for name in (
            *original,
            "search_stability.py",
            "websearch_stability.py",
            Path(__file__).name,
        ):
            digest = sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            if (
                name != "run_websearch.py" and original.get(name, digest) != digest
            ) or files.get(name, digest) != digest:
                raise ValueError("Unexpected change to the control: " + name)
            files[name] = digest
        self.identity = snapshot_hash(files)
        manifest.update(
            case="Progressive Web Search · Fresh 3 + 8",
            search_stability=True,
            actor_protocol=PROTOCOL,
            online_protocol=rm.V2,
            hypothesis=HYPOTHESIS,
            expected_results=EXPECTED,
            comparison_run=self.base.name,
            fresh_linked=True,
            lead_coverage=True,
            constraint_leads=True,
            first_wave=self.first,
            retain_passes=self.previous,
            target_passes=7,
            quoted_role_check=False,
            final_recall="Entity search preservation and independent discovery on repeated sources",
            verifier="Supported constraints, linked fields and unique direct role on unsupported ties",
            transport_reuse=self.config["transport_reuse"],
            **dict.fromkeys(FLAGS, True),
        )
        self.rows = rows
        self.rest = rows[len(self.first) :]
        if (out / "first-wave.json").exists():
            self.check_first(out, rm.runner.load_source())
            self.released = True
            return rows
        if any((out / f"task-{r['id']}").exists() for r in self.rest):
            raise ValueError("Unverified second wave")
        return rows[: len(self.first)]

    def check_first(self, out, mod):
        scores = []
        for row in self.rows[: len(self.first)]:
            i = row["id"]
            detail = rm.final_record(out, i, row, mod)
            d = out / f"task-{i}"
            if (
                detail is None
                or read_json(d / "step-0.json")["prior"]
                or (d / "snapshot.json").exists()
            ):
                raise ValueError("Incomplete or nonempty first wave")
            for t in range(len(row["questions"])):
                state = read_json(d / f"step-{t}.json")
                if state["pending"] or len(state["history"]) > MAX_STEPS:
                    raise ValueError("Invalid action history before wave two")
            scores.append(
                {"id": i, "passed": detail["passed"], "exact": detail["exact"]}
            )
        seal(
            out / "first-wave.json", {"scores": scores, "source_sha256": self.identity}
        )

    def followup(self, out, manifest, mod, summary):
        if self.released:
            return []
        if summary["blocked"] or summary["tasks"] != len(self.first):
            raise ValueError("Cannot advance before completion of the first wave")
        self.check_first(out, mod)
        self.released = True
        return self.rest

    def verify(self, out, manifest):
        self.check_first(out, rm.runner.load_source())
        FreshLinked.verify(self, out, manifest)
        result = read_json(out / "verified-finals.json")
        costs = {"qualified": False}
        rm.check_replay_cost(out, costs)
        audit = []
        for row in self.rows:
            i = row["id"]
            state = read_json(
                out / f"task-{i}" / f"step-{len(row['questions']) - 1}.json"
            )
            branch = state.get("pair_search", {})
            opened = set(branch.get("openings", {})) & set(state["docs"])
            cited = {c["docid"] for c in state["citations"]}
            audit.append(
                {
                    "id": i,
                    "preserved": state.get("preserved_search"),
                    "rule": state.get("linked_fields", {})
                    .get("decision", {})
                    .get("rule"),
                    "independent": branch.get("independent", []),
                    "opened": sorted(opened),
                    "newly_cited": sorted(cited & opened),
                }
            )
        recovered = [t for t in self.first if t in result["passed"]]
        seal(
            out / "stability-audit.json",
            {
                "recovered": recovered,
                "reached_target": result["accuracy_target"],
                "retained": result["retained"],
                "all_seven": set(self.first + self.previous) <= set(result["passed"]),
                "evidence": audit,
                "known_rub": costs["known_rub"],
                "unpriced": costs["unpriced"],
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lab-control", type=Path, required=True)
    parser.add_argument("--stability-from", required=True)
    parser.add_argument("--task-ids", type=int, nargs=3, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    base = rm.validate_folder(out.parent, args.stability_from)
    with FileLock(str(out / ".worker.lock"), timeout=0):
        trial = FreshStability(base, args.task_ids)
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
