"""Label-free reranking on exactly the frozen v2 observations.

The lexical policies only measure passage reachability in the analysis. They
are not substitute Jev calls. All tie breaks follow insertion order.
"""

from collections import Counter, defaultdict
from math import log

from inputs import AB, CACHE, clauses, lines, norm, queries, read, task, write


def tokens(s):
    return {t for t in norm(s).split() if len(t) >= 4 or t.isdigit()}


def sort(scores):
    return sorted(scores, key=scores.get, reverse=True)


def rotate(groups):
    output = {}
    for step in range(max(map(len, groups), default=0)):
        for group in groups:
            if len(group) > step:
                output[group[step]] = None
    return list(output)


def topical(texts, q, earlier):
    counts = Counter()
    for parts in texts.values():
        counts.update(set().union(*parts))
    weights = {w: log((1 + len(texts)) / (1 + n)) for w, n in counts.items()}

    def similarity(q, x):
        return sum(weights[t] for t in sorted(q & x))

    def cover(s):
        return {
            k: max(similarity(tokens(s), x) for x in parts)
            for k, parts in texts.items()
        }

    def joined(s):
        ts = tokens(s)
        return {k: similarity(ts, set().union(*parts)) for k, parts in texts.items()}

    def diversify(sources):
        ranks = []
        for s in sources:
            match = cover(s)
            ranks.append([k for k in sort(match) if match[k] > 0])
        return rotate(ranks)

    return {
        "first": sort(
            {k: similarity(tokens(q), parts[0]) for k, parts in texts.items()}
        ),
        "best": sort(cover(q)),
        "merged": sort(joined(q)),
        "clue": diversify(clauses(q)),
        "earlier": diversify(earlier),
    }


def rank(qs, a, board, origins):
    exposed = a["docs"]
    entries = a["entries"]
    ls = defaultdict(list)
    for k, item in entries.items():
        if item["kind"] == "lead" and item["docid"] not in exposed:
            ls[item["docid"]].append((k, item))
    jev = {
        entries[k]["docid"]: x
        for k, x in origins.items()
        if entries[k]["kind"] == "lead"
    }
    assert set(jev) == set(ls)
    policies = {"actual": list(board["leads"]), "jev": sort(jev)}
    rr, dense, turns, rich = {}, {}, {}, {}
    for doc, obs in ls.items():
        # l identifiers contain zero-based positions. Hybrid emits the lexical six first.
        positions = [int(k.rsplit("_", 1)[1]) for k, x in obs]
        rr[doc] = sum(1 / (61 + p) for p in positions)
        dense[doc] = sum(1 / (p - 5) for p in positions if p >= 6)
        turns[doc] = len({x["turn"] for k, x in obs})
        rich[doc] = len({x["text"] for k, x in obs})
    policies.update(
        rrf=sort(rr),
        dense=sort(dense),
        repeat=sort({k: (turns[k], rich[k], dense[k]) for k in ls}),
        distinct=sort({k: (rich[k], turns[k], dense[k]) for k in ls}),
    )
    policies.update(
        topical(
            {k: [tokens(x["text"]) for _, x in obs] for k, obs in ls.items()},
            qs[-1],
            qs[:-1],
        )
    )
    # Preserve query provenance instead of giving each doc a single first snippet.
    for name in ["by_turn", "by_turn_dense"]:
        arms = []
        for turn in range(len(qs) - 1):
            values = Counter()
            for doc, obs in ls.items():
                for key, x in obs:
                    if x["turn"] != turn:
                        continue
                    p = int(key.rsplit("_", 1)[1])
                    if name == "by_turn":
                        values[doc] += 1 / (p + 1)
                    elif p >= 6:
                        values[doc] += 1 / (p - 5)
            arms.append(sort(values))
        policies[name] = rotate(arms)
    return policies


def run():
    trace = {
        e["data"]["search_task"]: e["data"]["origin_scores"]
        for e in lines(AB / "timeline.jsonl")
        if e["title"] == "Competing candidate subspaces"
    }
    rankings = {}
    for i, qs in queries().items():
        a = read(task(AB, i) / "archive.json")
        board = read(task(AB, i) / "step-0.json")["competition"]
        rankings[i] = rank(qs, a, board, trace[i])
        assert all(len(set(ds)) == len(ds) for ds in rankings[i].values())
    write(CACHE / "ranks.json", rankings)
    return rankings


if __name__ == "__main__":
    run()
