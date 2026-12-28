import math
import re
from collections import Counter

from evidence import cites
from inputs import (
    AB,
    CACHE,
    HERE,
    OLDER,
    norm,
    queries,
    read,
    releases,
    runner,
    task,
    write,
)


def rank_docs(question, candidates):
    """Fixed, task-independent evidence proxies. No reference docs or answers as inputs."""
    words = {
        w for w in norm(question).split() if len(w) >= 4 or w.isdigit() and len(w) > 1
    }
    freq = Counter()
    for parts in candidates.values():
        freq.update(set(norm(" ".join(parts)).split()))
    idf = {k: math.log((1 + len(candidates)) / (1 + freq[k])) for k in words}
    by_method = {}
    for d, parts in candidates.items():
        terms = [set(norm(x).split()) & words for x in parts]
        whole = set.union(*terms)
        repeat = {token for token in whole if sum(token in ts for ts in terms) > 1}
        for mode, score in {
            "overlap": len(whole),
            "idf": sum(idf[w] for w in sorted(whole)),
            "agreement": len(repeat),
            "independent_idf": sum(idf[w] for w in sorted(repeat)),
        }.items():
            by_method.setdefault(mode, {})[d] = round(score, 6)
    return {
        method: sorted(table, key=table.get, reverse=True)
        for method, table in by_method.items()
    }


def calendar(question, docs):
    """Source consensus on explicit calendar anchors. This does not verify event semantics."""
    constraints = set(re.findall(r"\b(?:1[0-9]{3}|20[0-9]{2})s?\b", question))
    available = [
        set(re.findall(r"\b(?:1[0-9]{3}|20[0-9]{2})\b", text)) for text in docs
    ]
    votes = Counter(y for ys in available for y in ys)
    return {
        c: sorted(
            y
            for y, n in votes.items()
            if n >= 2 and (y == c or c.endswith("0s") and y[:3] == c[:3])
        )
        for c in sorted(constraints)
    }


def propose(i, question, x, links):
    s = read(task(AB, i) / "step-0.json")
    h = next(h for h in s["history"] if h.get("review"))
    cited = list(dict.fromkeys(k.split(":")[0] for k in h["kept"]))
    archive = read(task(AB, i) / "archive.json")
    source = {**archive["docs"], **s["docs"]}
    candidates = {"first": [source[d] for d in cited]}
    anchors = {"first": calendar(question, candidates["first"])}
    for path in x["branches"]:
        # Give each branch only its archived snippets and the top two returned documents.
        # If both hits point back to the archived lead, count that source only once.
        d = path["anchor"]
        seen = list(
            dict.fromkeys(
                v["text"]
                for v in archive["entries"].values()
                if v["kind"] == "lead" and v["docid"] == d
            )
        )
        docs = {doc: links["documents"][doc] for doc in path["opened"]}
        anchors[d] = calendar(question, docs.values())
        if d not in docs:
            docs[d] = " ".join(seen)
        candidates[d] = list(docs.values())
    priorities = {
        d: sum(bool(years) for years in vote.values()) for d, vote in anchors.items()
    }
    ranking = rank_docs(question, candidates)
    ranking["time"] = sorted(ranking["idf"], key=lambda d: -priorities[d])
    strongest = ranking["time"][0]
    unique = (
        sum(priority == priorities[strongest] for priority in priorities.values()) == 1
    )
    suggestion = (
        strongest
        if unique and priorities[strongest] >= 2 and strongest != "first"
        else None
    )
    return {
        "cited": cited,
        "ranking": ranking,
        "anchors": anchors,
        "suggest": suggestion,
        "added_steps": 3 * len(x["branches"]),
    }


def main():
    qs = queries()
    evidence = read(HERE / "evidence.json")["tasks"]
    links = read(CACHE / "links.json")
    records = {i: propose(i, q[-1], evidence[str(i)], links) for i, q in qs.items()}
    active = [i for i, r in records.items() if len(r["cited"]) <= 1]
    first = sum(evidence[str(i)]["base_steps"] for i in qs)
    steps = first + sum(records[i]["added_steps"] for i in active)
    refs = releases(runner.load_source())
    historic = read(HERE / "decisions.json")["older"]["individual"]
    runs = [OLDER.parent / ("concept-subspaces-lab-websearch-" + n) for n in historic]
    hits = {}
    for i, r in records.items():
        targets = cites(refs[i])
        paths = evidence[str(i)]["branches"]
        # The main criterion is at least one referenced document reached.
        useful = {v["anchor"] for v in paths if targets.intersection(v["opened"])}
        if targets.intersection(r["cited"]):
            useful.add("first")
        r["reaches"] = sorted(useful)
        r["relevant_rank"] = {
            method: next((j + 1 for j, d in enumerate(rank) if d in useful), None)
            for method, rank in r["ranking"].items()
        }
        ids = {d for v in paths for d in v["opened"] if d in targets}
        if ids:
            counts = Counter()
            for run in runs:
                docs = read(task(run, i) / "step-0.json")["docs"]
                key = "visited" if ids.intersection(docs) else "other"
                counts[key] += 1
                counts[key + "_pass"] += int(
                    read(task(run, i) / "results.json")[-1]["passed"]
                )
            hits[i] = {"source_ids": sorted(ids), "counts": dict(counts)}
    out = {
        "triggered": active,
        "steps": steps,
        "base": first,
        "records": records,
        "previous": hits,
    }
    print("triggered", active, steps, first)
    for i, r in records.items():
        print(i, r["suggest"], r["relevant_rank"], r["anchors"].get(r["suggest"]))
    print("earlier", hits)
    write(HERE / "challenge.json", out)


if __name__ == "__main__":
    main()
