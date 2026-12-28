"""Explore one uniform fallback condition across all matched pairs.

Answers never move between tasks, or between the old and v2 histories.
This is selection on logged completions. A second branch whose completion
is unavailable in the remaining step budget cannot change the first answer.
"""

import itertools
from collections import Counter

from decisions import aggregate
from inputs import (
    AB,
    HERE,
    PREFIX,
    RUNS,
    V2,
    lines,
    norm,
    queries,
    read,
    releases,
    runner,
    task,
    write,
)


def branch(directory, i, turn, prior):
    z = read(task(directory, i) / "results.json")[turn]
    eligible = set()
    unseen = set()
    ans = set(norm(z["answer"]).split())
    for c in z["citations"]:
        if c["docid"] in prior:
            continue
        unseen.add(c["docid"])
        if ans and ans <= set(norm(c["quote"]).split()):
            eligible.add(c["docid"])
    return {
        "answer": z["answer"],
        "steps": z["steps"],
        "new": len(unseen),
        "grounded": len(eligible),
    }


def select(a, b, method="new", limit=30):
    decisions = {}
    for i, x in a.items():
        y = b[i]
        fits = x["steps"] + y["steps"] <= limit
        choose = bool(
            fits and y["answer"] and (not x["answer"] or y[method] > x[method])
        )
        decisions[i] = {
            "value": (y if choose else x)["answer"],
            "used_second": choose,
            "changed": choose and x["answer"] != y["answer"],
            "fits": fits,
            "steps": min(limit, x["steps"] + y["steps"]),
            "sources": [x[method], y[method]],
        }
    return decisions


def tally(mod, refs, out):
    predictions = {i: v["value"] for i, v in out.items()}
    return {
        **aggregate(mod, refs, predictions),
        "switched": [i for i, v in out.items() if v["changed"]],
        "incomplete_second": [i for i, v in out.items() if not v["fits"]],
        "steps": sum(x["steps"] for x in out.values()),
    }


def sweep(mod, refs, branches, method, limit, keep):
    all_scores = {}
    for a, b in itertools.permutations(branches, 2):
        out = select(branches[a], branches[b], method, limit)
        r = tally(mod, refs, out)
        all_scores[a + " then " + b] = r
    wins = {
        k: v
        for k, v in all_scores.items()
        if len(v["pass"]) >= 7 and keep.issubset(v["pass"])
    }
    return {
        "hist": dict(
            sorted(Counter(len(o["pass"]) for o in all_scores.values()).items())
        ),
        "exact_max": max(len(o["exact"]) for o in all_scores.values()),
        "retained_all": sum(keep.issubset(v["pass"]) for v in all_scores.values()),
        "qualifying": wins,
    }


def with_spans(branches, spans):
    results = {}
    for name, rows in branches.items():
        res = {}
        for i, b in rows.items():
            override = spans[name]["changes"].get(str(i))
            if override:
                assert b["answer"] == override["base"]
                # Selection is still on the unmodified model proposal and original citations.
                res[i] = {**b, "answer": override["selected"]}
            else:
                res[i] = b
        results[name] = res
    return results


def run():
    mod = runner.load_source()
    qs = queries()
    refs = releases(mod)
    keep = set(read(AB / "gate.json")["baseline_passes"])
    names = list(read(HERE / "decisions.json")["older"]["individual"])
    # Membership and pre-final archive hashes are checked in decisions.py.
    old = {}
    charges = {}
    for name in names:
        root = RUNS / (PREFIX + name)
        old[name] = {
            i: branch(root, i, 0, read(task(root, i) / "archive.json")["docs"])
            for i in qs
        }
        ledger = [x for f in root.glob("task-*/usage.jsonl") for x in lines(f)]
        charges[name] = {
            "rub": round(sum(x.get("cost_rub") or 0 for x in ledger), 5),
            "unknown": sum(x.get("cost_rub") is None for x in ledger),
        }
    fresh = {}
    for directory, key in [(V2, "v2"), (AB, "matrix")]:
        fresh[key] = {
            i: branch(
                directory,
                i,
                0 if directory == AB else len(q) - 1,
                read(task(AB, i) / "archive.json")["docs"],
            )
            for i, q in qs.items()
        }
    summary = {
        "charges": charges,
        "v2": sweep(mod, refs, fresh, "new", 30, keep),
        "old": {
            str(limit): sweep(mod, refs, old, "new", limit, keep)
            for limit in [15, 20, 25, 30, 60]
        },
        "strict_evidence": sweep(mod, refs, old, "grounded", 30, keep),
    }
    repaired = with_spans(old, read(HERE / "spans.json"))
    summary["spans"] = {
        str(k): sweep(mod, refs, repaired, "grounded", k, keep)
        for k in [15, 20, 25, 30, 60]
    }
    print("v2", summary["v2"])
    for k, obj in summary["old"].items():
        print(k, obj["hist"], len(obj["qualifying"]))
    print("30 step gate", summary["old"]["30"]["qualifying"])
    print("stricter", summary["strict_evidence"]["hist"])
    for k, obj in summary["spans"].items():
        print(
            "span option",
            k,
            obj["hist"],
            sum(len(o["exact"]) == 7 for o in obj["qualifying"].values()),
        )
    print(
        "7 exact",
        [
            (k, v)
            for k, v in summary["spans"]["30"]["qualifying"].items()
            if len(v["exact"]) == 7
        ],
    )
    write(HERE / "pairs.json", summary)


if __name__ == "__main__":
    run()
