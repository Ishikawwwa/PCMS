"""Read existing local records. No model clients or online search are used."""

import json
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from experiments.concept_subspaces.run_matrix import runner
from experiments.concept_subspaces.websearch_actor import score

RUNS = ROOT / "runs"
PREFIX = "concept-subspaces-lab-websearch-"
V2 = RUNS / (PREFIX + "20261222-162203-incremental-v2")
AB = RUNS / (PREFIX + "20261223-120210-matrix-ab")
OLDER = RUNS / (PREFIX + "20261222-121111-overlap")
CACHE = ROOT / "tmp" / "websearch-assessment-20261223"


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def task(base, i):
    return base / f"task-{i}"


def norm(s):
    s = unicodedata.normalize("NFKD", s.casefold())
    return " ".join(
        re.findall(r"[^\W_]+", "".join(c for c in s if not unicodedata.combining(c)))
    )


def queries():
    ids = sorted(read(AB / "manifest.json")["task_ids"])
    result = {x["id"]: x["questions"] for x in runner.dataset() if x["id"] in ids}
    assert sorted(result) == ids and len(ids) == 11
    return result


def events(base, i):
    by_key = {}
    for item in lines(task(base, i) / "actions.jsonl"):
        d = item["data"]
        key = (d["turn"], d["step"])
        if key in by_key:
            assert d == by_key[key]
        by_key[key] = d
    return [by_key[k] for k in sorted(by_key)]


def clauses(q):
    chunks = re.split(r"(?<=[.!?])\s+|\s+-\s+|(?:^|\s)\d+\.\s+|:\s{2,}", q)
    return list(dict.fromkeys(x.strip() for x in chunks if len(norm(x).split()) >= 3))


def releases(mod):
    # This file is used only for scoring completed choices, never query construction.
    qs = queries()
    return {r["id"]: r["answers"][-1] for r in runner.dataset() if r["id"] in qs}


def judge(mod, text, ref):
    result = score(mod, {"answer": text, "history": [], "citations": []}, ref)
    return int(result["passed"]), int(result["exact"])
