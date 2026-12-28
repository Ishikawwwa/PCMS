"""Follow the winners of each archived search. Inputs exclude references and new model calls."""

import json
import re
from collections import Counter, defaultdict
from statistics import mean, pstdev

from inputs import AB, CACHE, lines, norm, queries, read, runner, task, write
from rank import rotate


def local_ranks(i, origins, archive=None):
    a = archive or read(task(AB, i) / "archive.json")
    entries = a["entries"]
    jev = {
        entries[k]["docid"]: v
        for k, v in origins.items()
        if entries[k]["kind"] == "lead"
    }
    results = defaultdict(list)
    for item in entries.values():
        if item["kind"] == "lead" and item["docid"] in jev:
            results[item["turn"], item["step"]].append(item["docid"])
    wins = defaultdict(list)
    seen = set()
    for (turn, step), group in results.items():
        # Distinct candidate pools only. Comparing with a single rival is noisy.
        key = tuple(sorted(set(group)))
        if key in seen or len(key) < 3:
            continue
        seen.add(key)
        order = sorted(group, key=jev.get, reverse=True)
        for doc in order:
            others = [jev[d] for d in order if d != doc]
            x = jev[doc]
            if x < max(others):
                break
            gap = round(x - max(others), 5)
            z = (x - mean(others)) / max(0.01, pstdev(others))
            wins[doc].append((turn, step, gap, z))
    out = {}
    for rule in [
        "absolute",
        "win_count",
        "turn_count",
        "gap",
        "z",
        "total_gap",
        "total_z",
    ]:
        scores = {}
        for d, groups in wins.items():
            gaps = [v[2] for v in groups]
            zs = [v[3] for v in groups]
            scores[d] = (
                {
                    "absolute": jev[d],
                    "win_count": len(groups),
                    "turn_count": len({g[0] for g in groups}),
                    "gap": max(gaps),
                    "z": max(zs),
                    "total_gap": round(sum(gaps), 6),
                    "total_z": sum(zs),
                }[rule],
                jev[d],
            )
        out[rule] = sorted(scores, key=scores.get, reverse=True)
    return out, dict(wins)


def pivot(parts, frequency):
    """Keep up to three distinctive title words repeated in the saved clips."""
    lines = list(dict.fromkeys(parts))
    title = re.search(r"(?im)^title:\s*([^\n]+)", lines[0])
    title = title[1] if title else lines[0].split("\n")[0][:100]
    nouns = re.findall(r"\b[A-Z][^\W\d_]{2,}\b", title)
    if not nouns:
        return None
    counts = Counter(norm(" ".join(lines)).split())
    unique = list(dict.fromkeys(x for x in nouns if counts[norm(x)] > 1))
    top = sorted(
        unique, key=lambda x: counts[norm(x)] / max(1, frequency[norm(x)]), reverse=True
    )[:3]
    return " ".join(x for x in unique if x in top)


def prepare():
    origins = {
        e["data"]["search_task"]: e["data"]["origin_scores"]
        for e in lines(AB / "timeline.jsonl")
        if e["title"] == "Competing candidate subspaces"
    }
    by_task = {}
    for i in queries():
        ranks, wins = local_ranks(i, origins[i])
        seen = read(task(AB, i) / "archive.json")["entries"]
        rankings = read(CACHE / "ranks.json")[str(i)]
        # Alternate one-off distinctive leads with recurring winners.
        ranks["balanced"] = rotate([ranks["gap"], ranks["turn_count"]])
        ranks["preserve"] = list(dict.fromkeys(rankings["actual"] + ranks["balanced"]))
        pivots = {}
        frequency = Counter()
        for x in seen.values():
            if x["kind"] == "lead":
                frequency.update(set(norm(x["text"]).split()))
        for d in ranks["balanced"]:
            snippets = [
                x["text"]
                for x in seen.values()
                if x["kind"] == "lead" and x["docid"] == d
            ]
            name = pivot(snippets, frequency)
            if name:
                pivots[d] = name
        by_task[i] = {"ranks": ranks, "wins": wins, "pivots": pivots}
    write(CACHE / "local.json", by_task)
    return by_task


def gather():
    bank = prepare()
    mod = runner.load_source()
    env = runner.build_env(mod)
    six = mod.DEFAULT_SEARCH_TOP_K // 2 + 1
    # Uniform depth for every task. Search with a lead token only.
    batches = {}
    documents = {}
    for i, row in bank.items():
        results = {}
        for d, q in row["pivots"].items():
            hits = json.loads(env.bm25_search(q, six))
            results[d] = hits
            for hit in hits:
                doc = str(hit["docid"])
                if doc not in documents:
                    documents[doc] = json.loads(env.get_document(doc))["text"]
        batches[i] = results
        print(i, len(results), flush=True)
    write(CACHE / "links.json", {"documents": documents, "batches": batches})


if __name__ == "__main__":
    gather()
