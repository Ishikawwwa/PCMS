"""Compare the Overview's JS subspace graph to committed PCMS Python indexes, offline."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.concept_subspaces.incremental_index import MembershipIndex
from experiments.concept_subspaces.subspace_index import digest

NODE = """
const {buildTaskGraph} = require("./experiments/concept_subspaces/lab_ui/lab.js");
const deltas = JSON.parse(require("fs").readFileSync(0, "utf8"));
const data = buildTaskGraph([], [], deltas);
if (!(data.spaces instanceof Map)) throw new Error("buildTaskGraph has no spaces Map yet");
const out = [];
for (const [name, s] of data.spaces) {
  if (!(s.passages instanceof Map) || !Array.isArray(s.aliases)) throw new Error("Unexpected shape of " + name);
  out.push([name, s.aliases, Array.from(s.passages, ([key, item]) => {
    if (!(item.owners instanceof Set)) throw new Error("Expected owners Set for " + name + " " + key);
    return [key, [...item.owners]];
  })]);
}
process.stdout.write(JSON.stringify(out));
"""

def verify(folder):
    files = sorted(folder.glob("online-*/commit.json"), key=lambda f: int(f.parent.name[7:]))
    if not files:
        return None
    index = MembershipIndex()
    previous = None
    deltas = []
    for turn, cp in enumerate(files, 1):
        commit = json.loads(cp.read_bytes())
        delta = json.loads(cp.with_name("delta.json").read_bytes())
        if (cp.parent.name != f"online-{turn}" or commit["turns"] != turn or
                delta["session"]["turn"] != turn - 1 or commit["previous"] != digest(previous)
                or commit["delta"] != digest(delta)):
            raise RuntimeError(f"Bad commit chain or digest at {cp}")
        previous = commit
        fresh = {k: (v["docid"], v["text"]) for k,v in delta["session"]["entries"].items()
                 if v["kind"] == "source"}
        index.apply(fresh, delta["memberships"])
        deltas.append(delta)
    js = json.loads(subprocess.check_output(
        ["node", "-e", NODE], cwd=ROOT, input=json.dumps(deltas).encode("utf-8")))
    expected = {
        "spaces": set(index.spaces),
        "passages": {(c,k) for c,ids in index.spaces.items() for k in ids},
        "owners": {(c,k,o) for c,group in index.owners.items() for o,ids in group.items() for k in ids},
        "aliases": {(c,a) for c in index.spaces for a in index.aliases.get(c,())},
    }
    actual = {
        "spaces": {c for c,_,_ in js},
        "passages": {(c,k) for c,_,pairs in js for k,_ in pairs},
        "owners": {(c,k,o) for c,_,pairs in js for k,owners in pairs for o in owners},
        "aliases": {(c,a) for c,aliases,_ in js for a in aliases},
    }
    ok = actual == expected
    print(("PASS" if ok else "FAIL"), folder.name, f"{len(files)} commits",
          " ".join(f"{key}={len(actual[key])}/{len(values)}" for key,values in expected.items()), flush=True)
    for key,values in expected.items():
        for label,diff in [("missing", values-actual[key]), ("extra", actual[key]-values)]:
            if diff:
                print(f"  {key} {label} {len(diff)} e.g. {sorted(diff)[:3]!r}")
    return ok

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Web Search run folders")
    parser.add_argument("--tasks", type=int, nargs="+", help="Optional task numbers")
    args = parser.parse_args()
    results = []
    for run in args.runs:
        print(run.name)
        folders = [p for p in run.glob("task-*") if p.is_dir() and p.name[5:].isdigit()]
        for task in sorted(folders, key=lambda p: int(p.name[5:])):
            if args.tasks and int(task.name[5:]) not in args.tasks:
                continue
            result = verify(task)
            if result is not None:
                results.append(result)
    print(f"{sum(results)}/{len(results)} committed tasks match")
    sys.exit(0 if results and all(results) else 1)
