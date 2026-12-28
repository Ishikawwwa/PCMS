"""Verify finals from saved answers with no model, search or actor access."""

import argparse
import time
from pathlib import Path

from .compare_websearch import final_record
from .lab_trace import atomic_json, read_json
from .run_websearch import DATA_SHA, ENV_SHA, cohort, dataset, load_source


def verify(folder, manifest, rows, scorer):
    """Recheck completed checkpoints. Never treat missing finals as failures."""
    ids = manifest["task_ids"]
    if (
        manifest["dataset_sha256"] != DATA_SHA
        or manifest["search_env_sha256"] != ENV_SHA
        or manifest.get("replay_from")
        or len(set(ids)) != len(ids)
        or len(ids) != manifest["total_tasks"]
        or set(ids) != set(rows)
    ):
        raise ValueError("Unexpected release or cohort")
    passed, missed, pending, exact = [], [], [], []
    for key in ids:
        recorded = final_record(folder, key, rows[key], scorer)
        if recorded is None:
            pending.append(key)
            continue
        (passed if recorded["passed"] else missed).append(key)
        if recorded["exact"]:
            exact.append(key)
    return dict(passed=passed, missed=missed, unscored=pending, exact=exact)


def audit(folder, baseline, watch=False):
    target = read_json(folder / "final-target.json")
    original = read_json(baseline / "manifest.json")
    current = read_json(folder / "manifest.json")
    ids = current["task_ids"]
    if (
        target["run"] != folder.name
        or target["total"] != len(ids)
        or not 1 <= target["minimum"] <= len(ids)
        or original["task_ids"] != ids
        or original["status"] != "complete"
    ):
        raise ValueError("Target or control does not match the trial")
    rows = {r["id"]: r for r in cohort(dataset(), ids)}
    scorer = load_source()
    control = verify(baseline, original, rows, scorer)
    if control["unscored"]:
        raise ValueError("Baseline is incomplete")
    last = None
    while True:
        current = read_json(folder / "manifest.json")
        progress = read_json(folder / "progress.json")
        key = (current["status"], progress["tasks"])
        if key != last:
            outcome = verify(folder, current, rows, scorer)
            hits = set(outcome["passed"])
            pending = set(outcome["unscored"])
            previous = set(control["passed"])
            if current["status"] == "complete" and (
                pending or progress["success"] != len(hits)
                or progress["strict"] != len(outcome["exact"])
                or progress["tasks"] != len(ids)
            ):
                raise ValueError("Final summary disagrees with saved checkpoints")
            report = dict(
                **outcome,
                run=folder.name, baseline=baseline.name,
                status=current["status"], total=len(ids), correct=len(hits),
                target=target["minimum"],
                target_met=None if pending else len(hits) >= target["minimum"],
                retained=sorted(hits & previous),
                gained=sorted(hits - previous),
                lost=sorted(previous - hits - pending),
                baseline_passes=sorted(previous),
            )
            atomic_json(folder / "verified-finals.json", report)
            print(report, flush=True)
            last = key
        if not watch or current["status"] in {"complete", "stopped", "failed", "blocked"}:
            return report
        time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.baseline, args.watch)
