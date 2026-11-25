"""Report paired MAGE and PCMS results from a completed travel benchmark."""

import argparse
import json
from pathlib import Path

from constraint_memory.evaluation.statistics import compare_runs

from .run_live import ROOT


def paired_report(manifest, benchmark, split):
    arms = ("mage", "pcms")
    groups = benchmark["groups"]
    group_ids = {row["group"] for row in groups}
    if (manifest.get("benchmark") != "travel" or manifest.get("status") != "complete"
            or manifest.get("conditions") != list(arms)):
        raise ValueError("Expected a completed paired MAGE and PCMS travel benchmark")
    if not groups or len(groups) != len(group_ids) or len(groups) != manifest["groups"]:
        raise ValueError("Expected one result for every planned group")

    rows, usage = [], {arm: {"known_tokens": 0, "records_missing_tokens": 0} for arm in arms}
    for group in groups:
        group_id = group["group"]
        if group["status"] != "complete" or any(arm not in group for arm in arms):
            raise ValueError(f"Group {group_id} is missing a completed pair")
        source = split["groups"][str(group_id)]
        for arm in arms:
            arm_data = group[arm]
            scores = arm_data["sub_successes"]
            if (group["travelers"] != source["traveler_count"] or len(scores) != group["travelers"]
                    or not scores or any(value not in (0, 1) for value in scores)
                    or arm_data["task_success"] != all(scores)):
                raise ValueError(f"Group {group_id} has inconsistent traveler scores for {arm}")
            rows.append({"variant": arm, "group_id": group_id, "base_template_id": source["base_template_id"],
                         "SR": arm_data["task_success"], "PS": sum(scores) / len(scores)})
            counts = arm_data["usage"]
            usage[arm]["known_tokens"] += counts["tokens"]
            usage[arm]["records_missing_tokens"] += counts["unknown_tokens"]

    report = compare_runs(rows, *arms, requested_metrics=("SR", "PS"),
                          primary_contrast=arms, primary_endpoint="SR")
    for totals in usage.values():
        totals["tokens_per_group"] = (None if totals["records_missing_tokens"]
                                      else totals["known_tokens"] / len(groups))
    report["inference_usage"] = usage
    report["settings"] = {key: manifest[key] for key in ("model", "route", "max_steps", "memory_tokens")}
    report["group_ids"] = sorted(group_ids)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory containing manifest.json and benchmark.json")
    args = parser.parse_args()
    try:
        report = paired_report(
            json.loads((args.run / "manifest.json").read_bytes()),
            json.loads((args.run / "benchmark.json").read_bytes()),
            json.loads((ROOT / "data/manifests/splits.json").read_bytes()),
        )
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
