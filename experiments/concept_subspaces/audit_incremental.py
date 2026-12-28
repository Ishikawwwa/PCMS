"""Replay committed online-v1 writer requests without network access or answer keys."""

import argparse
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from .lab_trace import LabTrace, read_json
from .live_memory import Evidence
from .subspace_index import SubspaceIndex, digest
from .websearch_incremental import OnlineMemory


def lines(path):
    with path.open("rb") as stream:
        for line in stream:
            if line.endswith(b"\n"):
                yield json.loads(line)


class WriterReplay:
    """Fail closed if a new prompt lacks an identical response at that cutoff."""

    def __init__(self, path, limit):
        self.paid = {}
        self.used = set()
        self.turn = 0
        self.answers = {}
        file = path / "memory-router" / "author_calls.jsonl"
        usage = {
            row["request_id"]: row
            for row in lines(path / "usage.jsonl")
            if row.get("request_id")
        }
        for row in lines(file) if file.exists() else ():
            if row["turn"] >= limit:
                continue
            if "excerpts" not in json.loads(row["messages"][1]["content"]):
                continue
            key = row["request_id"]
            self.paid[key] = (
                row["turn"],
                usage[key]["cost_rub"],
                usage[key].get("finish_reason"),
            )
            self.answers.setdefault(digest(row["messages"]), row)

    def run(self, prompt, instruction, *, response_schema):
        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": prompt},
        ]
        row = self.answers.get(digest(messages))
        if not row or row["turn"] > self.turn:
            raise AssertionError(f"No matching writer call at session {self.turn + 1}")
        self.used.add(row["request_id"])
        return row["response"]


def compare_task(path, directory, limit):
    router = WriterReplay(path, limit)
    directory.mkdir()
    trace = LabTrace(directory)
    journal = directory / "pcms_memory.jsonl"

    def restore():
        return OnlineMemory(journal, None, len, trace, router=router, judge=object())

    saved = lines(path / "pcms_memory.jsonl")
    actions = iter(lines(path / "actions.jsonl"))
    action = next(actions, None)
    memory = restore()
    rows = []
    for turn in range(limit):
        commit = path / f"online-{turn + 1}"
        meta = read_json(commit / "commit.json")
        entry = next(saved)
        with journal.open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry, ensure_ascii=False) + "\n")
        # Use the already committed writer journal. Never regenerate a decision.
        event = Evidence(**entry["event"])
        memory._apply(event, entry["extraction"])
        with (directory / "actions.jsonl").open("a", encoding="utf-8") as file:
            while action and action["data"]["turn"] == turn:
                file.write(json.dumps(action, ensure_ascii=False) + "\n")
                action = next(actions, None)
        step = f"step-{turn}.json"
        (directory / step).write_bytes((path / step).read_bytes())
        before = set(router.used)
        memory.observe(event)
        actual = memory.committed()["coverage"]
        if not actual["new"] and before != router.used:
            raise AssertionError("Owner-only edit reindexed a passage")
        if memory.archive != read_json(commit / "archive.json"):
            raise AssertionError("Changed evidence history")
        original = SubspaceIndex.load(commit / "indexed-sources.json", meta["index"])
        if (
            memory.index.text != original.text
            or memory.index.records != original.records
        ):
            raise AssertionError("Changed passage text or journal references")
        rows.append(
            {
                "task": path.name,
                "session": turn + 1,
                "v1_examined": meta["coverage"]["examined"],
                "new": actual["new"],
                "v2_examined": actual["examined"],
                "relinked": actual["relinked"],
                "identical_postings": original.export() == memory.index.export(),
            }
        )
    again = restore()
    if again.archive != memory.archive or again.index.export() != memory.index.export():
        raise AssertionError("Cold recovery changed the committed state")
    for item in rows:
        turn = item["session"] - 1
        billed = {k: v for k, v in router.paid.items() if v[0] == turn}
        for mode, keys in (
            ("before", set(billed)),
            ("after", router.used.intersection(billed)),
        ):
            item[mode + "_calls"] = len(keys)
            item[mode + "_rub"] = sum(Decimal(str(billed[k][1] or 0)) for k in keys)
            item[mode + "_unknown"] = sum(billed[k][1] is None for k in keys)
            item[mode + "_truncated"] = sum(billed[k][2] == "length" for k in keys)
    return rows


def matched_spend(timeline, rows):
    """Include other calls up to each task's last matched intermediate score."""
    limits = {}
    for row in rows:
        task = int(row["task"].removeprefix("task-"))
        limits[task] = max(row["session"], limits.get(task, 0))
    if not limits or not timeline.exists():
        return None
    known, unknown = Decimal(0), 0
    seen = set()
    for line in lines(timeline):
        data = line["data"]
        task = data.get("search_task")
        if task not in limits:
            continue
        if line["kind"] == "usage":
            key = data.get("request_id")
            if key and key in seen:
                continue
            if key:
                seen.add(key)
            known += Decimal(str(data["cost_rub"] or 0))
            unknown += int(data["cost_rub"] is None)
        if line["title"] == "Question scored" and data["turn"] + 1 == limits[task]:
            del limits[task]
            if not limits:
                saved = sum(r["before_rub"] - r["after_rub"] for r in rows)
                return {
                    "scope": "Matched intermediate sessions only. All other calls held fixed.",
                    "before_known_rub": known,
                    "after_estimated_rub": known - saved,
                    "unknown": unknown,
                    "saved_rub": saved,
                    "saved_percent": round(100 * saved / known, 2) if known else None,
                }
    # A running worker can still be between commit and score.
    return None


def audit(run, tmp):
    if (
        read_json(run / "manifest.json")["actor_protocol"]
        != "online-persistent-subspaces-v1"
    ):
        raise ValueError("Expected the original online writer")
    cutoff = {
        p: len(list(p.glob("online-*/commit.json"))) for p in sorted(run.glob("task-*"))
    }
    rows = []
    for folder, count in cutoff.items():
        if count:
            rows.extend(compare_task(folder, tmp / folder.name, count))
    totals = Counter()
    for row in rows:
        totals.update({k: v for k, v in row.items() if k not in ("task", "session")})
    return {
        "run": run.name,
        "sessions": len(rows),
        "totals": dict(totals),
        "matched_spend": matched_spend(run / "timeline.jsonl", rows),
        "writes": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        report = audit(args.run, Path(tmp))
    if args.out:
        args.out.write_text(
            json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8"
        )
    print(json.dumps(report["totals"], default=str))
