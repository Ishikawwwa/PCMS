"""Audit every completed Web Search question against the dashboard debugger, offline."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
NODE = """
const {webSearchDebug} = require("./experiments/concept_subspaces/lab_ui/lab.js");
if (typeof webSearchDebug !== "function") throw Error("Missing webSearchDebug export");
const {turns, ...task} = JSON.parse(require("fs").readFileSync(0, "utf8"));
const rows = turns.map(turn => {
  const d = webSearchDebug({...task, turn});
  return {
    turn:d.turn, packed:d.packed, tokens:d.tokens, answer:d.answer, sourceCount:d.sourceCount,
    ranked:d.ranked.map(r => [r.id, r.score]),
    steps:d.steps.map(s => [s.step, s.hits])
  };
});
process.stdout.write(JSON.stringify(rows));
"""


def records(path):
    with path.open("rb") as stream:
        # A concurrent worker may still be appending its next event.
        return [json.loads(line) for line in stream if line.endswith(b"\n")]


def expected(task, turn, result):
    last = {}
    hits = {}
    for event in task["events"]:
        data = event["data"]
        if data.get("turn") != turn:
            continue
        last[event["title"]] = data
        if event["title"] == "Historical evidence retrieved":
            hits[data["step"]] = list(data["hits"])
    score = last["Question scored"]
    steps = sorted({row["data"]["step"] for row in task["actions"] if row["data"]["turn"] == turn})
    if steps != list(range(1, result["steps"] + 1)) or result["steps"] > task["limit"]:
        raise ValueError(f"Question {turn+1} has inconsistent action numbers")
    if (score["answer"], score["steps"]) != (result["answer"], result["steps"]):
        raise ValueError(f"Question {turn+1} has conflicting saved scores")
    pack = last.get("Packed actor context", {})
    discovery = last.get("PCMS indexed intersections", {}).get("discovery", {})
    sources = {
        key
        for delta in task["deltas"] if delta["session"]["turn"] < turn
        for key, entry in delta["session"]["entries"].items()
        if entry["kind"] == "source"
    }
    return {
        "turn": turn, "answer": score["answer"], "sourceCount": len(sources),
        "steps": [[step, hits.get(step, [])] for step in steps],
        "packed": pack.get("delivered_ids", []), "tokens": pack.get("tokens"),
        "ranked": sorted(([key, score] for key, score in discovery.items()), key=lambda pair: -pair[1]),
    }


def mismatches(want, got):
    for key, value in want.items():
        if key not in got:
            yield f"{key} missing"
            continue
        actual = got[key]
        if key == "ranked":
            # Ties may use any order. Keep duplicates visible and check descending scores.
            if sorted(value) != sorted(actual):
                yield f"discovery IDs or scores differ ({len(value)} expected, {len(actual)} shown)"
            elif any(a[1] < b[1] for a, b in zip(actual, actual[1:])):
                yield "discovery scores out of order"
        elif key == "steps":
            if [x[0] for x in value] != [x[0] for x in actual]:
                yield f"action numbers differ ({len(value)} expected, {len(actual)} shown)"
            else:
                for (step, keys), (_, shown) in zip(value, actual, strict=True):
                    if sorted(keys) != sorted(shown):
                        yield f"step {step} recall IDs differ ({len(keys)} expected, {len(shown)} shown)"
        elif value != actual:
            yield f"{key} differs (expected {str(value)[:80]!r}, got {str(actual)[:80]!r})"


def verify(folder, limit):
    results_file = folder / "results.json"
    results = json.loads(results_file.read_bytes()) if results_file.is_file() else []
    if not results:
        print("SKIP", folder.name, "no completed questions")
        return 0, 0
    turns = [r["turn"] for r in results]
    if turns != list(range(len(turns))):
        raise ValueError(f"Missing or duplicate questions in {results_file}")
    commits = sorted(folder.glob("online-*/commit.json"), key=lambda f: int(f.parent.name[7:]))
    task = {
        "events": records(folder / "timeline.jsonl"), "actions": records(folder / "actions.jsonl"),
        "deltas": [json.loads(cp.with_name("delta.json").read_bytes()) for cp in commits],
        "limit": limit,
    }
    if [d["session"]["turn"] for d in task["deltas"]] != list(range(len(commits))) or len(commits) < max(turns):
        raise ValueError(f"Incomplete index history in {folder}")
    want = [expected(task, turn, result) for turn, result in zip(turns, results, strict=True)]
    got = json.loads(subprocess.check_output(
        ["node", "-e", NODE], cwd=ROOT, input=json.dumps(dict(task, turns=turns)).encode("utf-8")))
    passed = 0
    for reference, actual in zip(want, got, strict=True):
        errors = list(mismatches(reference, actual))
        if errors:
            print(f"FAIL {folder.name} Q{reference['turn']+1}", ", ".join(errors))
        else:
            passed += 1
    print(f"{folder.name} {passed}/{len(want)} questions match "
          f"({sum(len(w['steps']) for w in want)} actions, "
          f"{sum(len(w['ranked']) for w in want)} discovery scores)", flush=True)
    return passed, len(want)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Web Search run folders")
    parser.add_argument("--tasks", type=int, nargs="+", help="Optional task numbers, e.g. 46 47 48")
    args = parser.parse_args()
    matched = total = 0
    seen = set()
    for run in args.runs:
        print(run.name)
        limit = json.loads((run / "manifest.json").read_bytes())["max_steps"]
        folders = [p for p in run.glob("task-*") if p.is_dir() and p.name[5:].isdigit()]
        for folder in sorted(folders, key=lambda p: int(p.name[5:])):
            number = int(folder.name[5:])
            if args.tasks and number not in args.tasks:
                continue
            passed, checked = verify(folder, limit)
            if checked:
                seen.add(number)
            matched += passed
            total += checked
    missing = set(args.tasks or []) - seen
    if missing:
        print("No completed questions for requested tasks", sorted(missing))
    print(f"{matched}/{total} completed questions match")
    return 0 if total and matched == total and not missing else 1


if __name__ == "__main__":
    sys.exit(main())
