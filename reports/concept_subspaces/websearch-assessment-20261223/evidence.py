"""Report input-only paths and score reachability independently of decisions."""

import re
from collections import Counter, defaultdict
from json import loads as json_load
from math import log

from inputs import (
    AB,
    CACHE,
    HERE,
    OLDER,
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
from rank import rotate


def portfolio_scores(archive, pivots):
    # All variants are exploratory. Each alternates rare anchors and repeated anchors.
    pool = defaultdict(list)
    for x in archive["entries"].values():
        if x["kind"] == "lead":
            pool[x["docid"]].append(x["text"])
    df = Counter()
    for parts in pool.values():
        df.update(set(norm(" ".join(parts)).split()))

    def stats(d):
        parts = list(dict.fromkeys(pool[d]))
        tf = Counter(norm(" ".join(parts)).split())
        names = norm(pivots[d]).split()
        idf = [log((len(pool) + 1) / (df[k] + 1)) for k in names]
        val = [(1 + log(tf[k])) * x for k, x in zip(names, idf)]
        body = [re.sub("(?im)^title:.*", "", p) for p in parts]
        cnt = Counter(norm(" ".join(body)).split())
        return {
            "total": sum(val),
            "peak": max(val),
            "rarest": max(idf),
            "commonest": min(idf),
            "body": sum((log(cnt[k] + 1)) * x for k, x in zip(names, idf)),
        }

    return {d: stats(d) for d in pivots}


def portfolio(archive, pivots):
    scores = portfolio_scores(archive, pivots)

    def order(k):
        return sorted(scores, key=lambda d: scores[d][k], reverse=True)

    combos = {
        f"{one}_{two}": rotate([order(one), order(two)])
        for one in ["rarest", "commonest"]
        for two in ["total", "peak", "body"]
    }
    return dict(**combos, original=list(pivots))


def make_plan(i, qs, bank, local, linked):
    a = read(task(AB, i) / "archive.json")
    older = read(task(OLDER, i) / "archive.json")
    control = read(task(V2, i) / f"step-{len(qs) - 1}.json")
    run = read(task(AB, i) / "step-0.json")
    first = next(h["step"] for h in run["history"] if h.get("review"))
    plans = portfolio(a, local["pivots"])
    trace = list(lines(task(AB, i) / "author_calls.jsonl"))
    prompts = [json_load(x["messages"][-1]["content"]) for x in trace]
    scopes = {
        "archive": bank["saved"],
        "opened": sorted(a["docs"]),
        "older_opened": sorted(older["docs"]),
        "v2_final": sorted(control["docs"]),
        "matrix_final": sorted(run["docs"]),
        "v2_search": [h["docid"] for hits in bank["actual"].values() for h in hits],
        "prompt": list(
            {k.split(":")[0] for prompt in prompts for k in prompt["passages"]}
        ),
    }
    common = min(len(bank["pools"][k]) for k in ["split", "earlier", "actual"])
    for k, group in bank["pools"].items():
        for count, desc in [(len(group), k), (common, "matched_" + k)]:
            scopes[desc] = [
                str(h["docid"]) for q in group[:count] for h in bank["lexical"][q]
            ]
    # Each branch uses 1 search + at most 2 opens, even if a hit is a duplicate.
    # This never borrows a document from a different case's log.
    branches = {
        d: [str(hit["docid"]) for hit in linked[d][:2]] for d in local["pivots"]
    }
    return {
        "scopes": scopes,
        "planned": plans,
        "branches": branches,
        "budget": max(0, (30 - first) // 3),
        "first": first,
        "matched": common,
        "prompts": prompts,
    }


def cites(ref):
    return set(re.findall(r"\d+", " ".join(re.findall(r"\[[\d,\s]+\]", ref))))


def scan(mod, ref, visible):
    names = mod._split_gold_alternatives(mod.extract_exact_answer(ref))
    return any(" " + norm(x) + " " in " " + norm(visible) + " " for x in names)


def evaluate(i, plan, ref, mod, local, links, ranks):
    targets = cites(ref)
    trace = plan["prompts"]
    report = {
        "reference_docs": sorted(targets),
        "base_steps": plan["first"],
        "matched_count": plan["matched"],
        "scopes": {
            k: sorted(targets.intersection(ds)) for k, ds in plan["scopes"].items()
        },
    }
    report["literal_in_actor"] = [
        j + 1
        for j, p in enumerate(trace)
        if any(scan(mod, ref, x) for x in p["passages"].values())
    ]
    eligible = (targets & set(plan["scopes"]["archive"])) - set(
        plan["scopes"]["opened"]
    )
    report["eligible"] = sorted(eligible)
    report["rank"] = {
        k: min((j for j, d in enumerate(lst, 1) if d in eligible), default=None)
        for k, lst in {**ranks, **local["ranks"]}.items()
    }
    report["title_probe_ranks"] = {}
    for k, ordered in plan["planned"].items():
        report["title_probe_ranks"][k] = next(
            (
                j + 1
                for j, d in enumerate(ordered)
                if targets.intersection(plan["branches"][d])
            ),
            None,
        )
    order = plan["planned"]["rarest_total"]
    report["branches"] = []
    for n, d in enumerate(order[: min(5, plan["budget"])], 1):
        ids = plan["branches"][d]
        literals = [h for h in ids if scan(mod, ref, links["documents"][h])]
        # Check for split fields in a short passage, as a diagnostic only.
        names = mod._split_gold_alternatives(mod.extract_exact_answer(ref))
        word_sets = [set(norm(x).split()) for x in names]

        def near(text, terms_needed=word_sets):
            terms = norm(text).split()
            for j in range(len(terms)):
                window = set(terms[j : j + 24])
                if any(s <= window for s in terms_needed):
                    return True
            return False

        report["branches"].append(
            {
                "number": n,
                "anchor": d,
                "query": local["pivots"][d],
                "opened": ids,
                "ref_hits": sorted(targets.intersection(ids)),
                "literal": literals,
                "words_in_24": [h for h in ids if near(links["documents"][h])],
            }
        )
    report["capped_actions"] = plan["first"] + 3 * len(report["branches"])
    return report


def summary(by_task):
    result = {}
    for scope in next(iter(by_task.values()))["scopes"]:
        result[scope] = {
            "any": [i for i, r in by_task.items() if r["scopes"][scope]],
            "hits": sum(len(r["scopes"][scope]) for r in by_task.values()),
        }
    by_rank = {}
    for k in next(iter(by_task.values()))["rank"]:
        by_rank[k] = {
            str(n): [i for i, r in by_task.items() if (r["rank"][k] or 99999) <= n]
            for n in (1, 3, 5, 10, 20)
        }
    variants = {}
    for k in next(iter(by_task.values()))["title_probe_ranks"]:
        variants[k] = {
            str(n): [
                i
                for i, r in by_task.items()
                if (r["title_probe_ranks"][k] or 99999)
                <= min(n, (30 - r["base_steps"]) // 3)
            ]
            for n in (1, 3, 5, 10)
        }
    hit = lambda field: [
        i for i, r in by_task.items() if any(p[field] for p in r["branches"])
    ]
    return {
        "scopes": result,
        "unopened": by_rank,
        "sensitivity": variants,
        "hits": {k: hit(k) for k in ["ref_hits", "literal", "words_in_24"]},
        "total_actions": sum(x["capped_actions"] for x in by_task.values()),
        "common_queries": sum(x["matched_count"] for x in by_task.values()),
    }


def run():
    data = read(CACHE / "probe.json")
    loc = read(CACHE / "local.json")
    links = read(CACHE / "links.json")
    ranks = read(CACHE / "ranks.json")
    tasks = queries()
    plans = {
        i: make_plan(i, q, data["banks"][str(i)], loc[str(i)], links["batches"][str(i)])
        for i, q in tasks.items()
    }
    # Score the plans only after all choices are frozen.
    mod = runner.load_source()
    refs = releases(mod)
    result = {
        i: evaluate(i, plan, refs[i], mod, loc[str(i)], links, ranks[str(i)])
        for i, plan in plans.items()
    }
    overview = summary(result)
    print(
        overview["scopes"],
        overview["sensitivity"],
        overview["hits"],
        overview["total_actions"],
        overview["common_queries"],
    )
    print("Capped per case", [(i, x["capped_actions"]) for i, x in result.items()])
    write(HERE / "evidence.json", {"summary": overview, "tasks": result})


if __name__ == "__main__":
    run()
