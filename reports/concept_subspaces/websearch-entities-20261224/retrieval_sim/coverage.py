"""Freeze passage IDs and plans first. Match target values afterward."""

from functools import lru_cache
from hashlib import sha256

from replay import HERE, TMP, keywords, norm, read, save, select

from experiments.concept_subspaces.websearch_actor import passages


@lru_cache(maxsize=1024)
def spans(doc, text):
    return [
        (pid, set(keywords(rec["quote"]))) for pid, rec in passages(doc, text).items()
    ]


def pack(job, actions, documents):
    field = set(keywords(job["request"]["field"]))
    clues = set(keywords(" ".join(job["request"]["conditions"].values())))
    ranked, first, by_query = [], [], []
    for group in actions:
        anchor = set(keywords(group["query"])) - field
        local = []
        for doc in group["opened"]:
            for index, (pid, tokens) in enumerate(spans(doc, documents[doc])):
                if index == 0:
                    first.append(pid)
                weight = (
                    2 * len(tokens & anchor)
                    + 2 * len(tokens & field)
                    + len(tokens & clues)
                )
                local.append((weight, pid))
        local.sort(key=lambda it: -it[0])
        ranked.extend(local)
        if local:
            by_query.append(local[0][1])
    global_top = [pid for _, pid in sorted(ranked, key=lambda it: -it[0])]

    def take(*lists):
        return list(dict.fromkeys(pid for ids in lists for pid in ids))[:5]

    return {
        "balanced": take(by_query, global_top),
        "headers": take(first, global_top),
        "ranked": take(global_top),
        "one": take(global_top)[:1],
        # Added after examining the lexical and document-first extremes.
        **{f"head{i}": take(first[:i], global_top) for i in range(1, 5)},
    }


def freeze(job):
    trials = {}
    for kind, qs in job["plans"].items():
        for depth in (1, 2):
            for limit in range(1, min(5, len(qs)) + 1):
                actions, cost = select(
                    qs, job["hits"], job["prefix"], job["base"], depth, limit
                )
                name = f"{kind}/{depth}/{limit}"
                trials[name] = {
                    "actions": actions,
                    "cost": cost,
                    "packs": pack(job, actions, job["docs"]),
                }
    return trials


def reference_parts(text):
    # Split only a comma-separated pair of short values. Longer titles stay intact.
    split = text.split(",")
    return [
        norm(t)
        for t in (
            split
            if len(split) == 2 and all(len(t.split()) <= 2 for t in split)
            else [text]
        )
    ]


def grade(job, trials, ref):
    parts = reference_parts(ref)

    def hit(text):
        words = " " + norm(text) + " "
        return all(f" {target} " in words for target in parts)

    docs = {**job["docs"], **job["base"], **job["logged"]}
    raw = {doc for doc, text in docs.items() if hit(text)}
    quotes = {
        pid: p["quote"]
        for doc, text in docs.items()
        if doc in raw
        for pid, p in passages(doc, text).items()
        if hit(p["quote"])
    }

    def inspect(ids):
        return [k for k in ids if k in raw]

    prefix = inspect(job["base"])
    actual = inspect(job["observed"])
    for row in trials.values():
        opened = [k for action in row["actions"] for k in action["opened"]]
        row["target_docs"] = inspect(opened)
        row["packed_hits"] = {
            name: [pid for pid in pids if pid in quotes]
            for name, pids in row["packs"].items()
        }
    report = {
        "leader": job["leader"],
        "prefix_actions": job["prefix"],
        "prefix_hits": prefix,
        "logged_actions": job["actual"],
        "logged_new_hits": actual,
        "inputs": job["hashes"],
        "target": ref,
        "trials": trials,
    }
    return report, quotes


def run():
    jobs = read(TMP / "replay.json")
    plans = {k: freeze(job) for k, job in jobs.items()}
    plan = TMP / "frozen.json"
    save(plan, plans)
    digest = sha256(plan.read_bytes()).hexdigest()
    refs = {
        str(r["id"]): r["reference"]
        for r in read(HERE.parent / "audit.json")["reviewed"]
    }
    assert set(refs) == set(plans)
    reports, clips = {}, {}
    for key, rows in plans.items():
        reports[key], clips[key] = grade(jobs[key], rows, refs[key])
        r = reports[key]
        print(key, r["prefix_hits"], r["logged_new_hits"], len(clips[key]))
    save(TMP / "quotes.json", clips)
    compact = {"plan_sha256": digest, "cases": reports}
    save(HERE / "coverage.json", compact)
    for policy in jobs[next(iter(jobs))]["plans"]:
        for depth in (1, 2):
            hits, quote, headers, ranked, actions = [], [], [], [], []
            for key, r in reports.items():
                rows = [
                    v
                    for k, v in r["trials"].items()
                    if k.startswith(f"{policy}/{depth}/")
                ]
                if not rows:
                    continue
                row = rows[-1]
                actions.append(row["cost"])
                for lst, present in [
                    (hits, row["target_docs"]),
                    (quote, row["packed_hits"]["balanced"]),
                    (headers, row["packed_hits"]["headers"]),
                    (ranked, row["packed_hits"]["ranked"]),
                ]:
                    if present:
                        lst.append(key)
            print(
                policy,
                depth,
                min(actions, default=0),
                max(actions, default=0),
                hits,
                quote,
                headers,
                ranked,
            )


if __name__ == "__main__":
    run()
