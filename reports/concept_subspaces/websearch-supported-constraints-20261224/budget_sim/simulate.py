"""Bounded local retrieval stress test. See PLAN.md for scope and assumptions."""

import json
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.concept_subspaces import constraint_pairs as pairs
from experiments.concept_subspaces import evidence_challenge as ec
from experiments.concept_subspaces import websearch_env as env
from experiments.concept_subspaces.corroborated_answers import normalize
from experiments.concept_subspaces.websearch_actor import MAX_STEPS, query_key

ROOT_RUN = (
    ROOT
    / "runs"
    / "concept-subspaces-lab-websearch-20261224-113402-supported-constraints"
)


def read(path):
    return json.loads(path.read_bytes())


def save(file, value):
    (HERE / file).write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def job(i, base):
    folder = ROOT_RUN / f"task-{i}"
    d = base / folder.name
    direct = read(d / f"step-{read(folder / 'snapshot.json')['source_turn']}.json")
    assert direct["history"][-1]["action"] == "finish"
    state = read(folder / "step-0.json")
    archive = read(folder / "archive.json")
    request = read(folder / "snapshot.json")["query"]
    assert direct["prior"] == state["prior"]
    parts = state["challenge"]["request"]["conditions"]
    remaining = MAX_STEPS - len(direct["history"])
    direct_queries = set(direct["queries"])
    titles = ec.plan(state["local_winners"], direct_queries, MAX_STEPS)
    combinations = pairs.plan(request, parts, direct_queries, MAX_STEPS)
    searches = []
    for idx in range(max(len(combinations), len(titles))):
        for kind, items in [("title", titles), ("pair", combinations)]:
            if idx < len(items):
                q = items[idx]["query"]
                if query_key(q) not in direct_queries:
                    searches.append((kind, q))
                    direct_queries.add(query_key(q))
    packets = []
    for line in (
        (folder / "timeline.jsonl").read_text(encoding="utf-8-sig").splitlines()
    ):
        e = json.loads(line)
        if e["title"] == "Independent answer" and e["data"]["accepted"]:
            packets.append(e["data"])
    candidates = []
    for row in state["challenge"]["ranking"]:
        if row["origin"] == "provisional":
            continue
        matched = [
            p
            for p in packets
            if p["response"]["answer"].strip() == row["answer"]
            and str(p["space"]) == str(row["origin"]).split(":")[-1]
            and set(row["passages"]).issubset(p["passages"])
        ]
        assert len(matched) == 1, (i, row["origin"], row["answer"], len(matched))
        candidates.append(
            {
                "answer": row["answer"],
                "origin": row["origin"],
                "count": len(set(row["supported_conditions"])),
                "eligible": bool(
                    row["grounded"]
                    and not row["conflicts"]
                    and (row.get("value_check") or {}).get("verdict") != "contradicted"
                ),
                "packet": sorted({pid.split(":")[0] for pid in matched[0]["passages"]}),
            }
        )
    return {
        "i": i,
        "left": remaining,
        "direct": direct["answer"],
        "known": set(archive["docs"]) | set(direct["docs"]),
        "clues": parts,
        "choices": candidates,
        "single": len({c["docid"] for c in direct["citations"]}) == 1,
        "searches": searches,
        "original_hits": [
            (p["query"], p["hits"])
            for p in state["challenge"]["probes"]
            if p["hits"] is not None
        ],
    }


def simulate(job, lookup, fraction, gate):
    budget = job["left"]
    known = job["known"].copy()
    temp = {}
    groups = []
    searches = []
    if job["single"] or not gate:
        for kind, query in job["searches"][: int(budget * fraction)]:
            hits = lookup(query)
            ids = []
            for h in hits:
                doc = str(h["docid"])
                if kind == "pair" and doc in known:
                    continue
                if doc not in ids:
                    ids.append(doc)
                if doc not in known:
                    temp[doc] = [h["snippet"]]
                if len(ids) >= (2 if kind == "title" else 1):
                    break
            searches.append({"query": query, "kind": kind, "hits": ids})
            groups.append([d for d in ids if d not in known])
    scores = pairs.coverage(temp, job["clues"])
    opened = []
    for group in sorted(groups, key=lambda g: -max((scores[d] for d in g), default=0)):
        needed = [d for d in group if d not in known]
        if len(needed) + len(searches) + len(opened) <= budget:
            opened.extend(needed)
            known.update(needed)
    total = MAX_STEPS - budget + len(searches) + len(opened)
    assert total <= MAX_STEPS
    # Reuse a saved reader only where every document in its input was available.
    best = {}
    available = []
    if searches:
        for c in job["choices"]:
            if set(c["packet"]) <= known:
                available.append(c)
                if c["eligible"]:
                    key = normalize(c["answer"])
                    if key not in best or best[key]["count"] < c["count"]:
                        best[key] = c
    peak = max([x["count"] for x in best.values()], default=0)
    leaders = [x for x in best.values() if x["count"] == peak and peak >= 2]
    selected = leaders[0]["answer"] if len(leaders) == 1 else job["direct"]
    return {
        "direct": job["direct"],
        "chosen": selected,
        "actions": total,
        "opened": opened,
        "log": searches,
        "available": available,
        "preview_scores": scores,
    }


def main():
    m = read(ROOT_RUN / "manifest.json")
    base = ROOT_RUN.parent / m["replay_from"]
    jobs = {i: job(i, base) for i in m["task_ids"]}
    mage = env.load_source()
    assert mage.DEFAULT_SEARCH_TOP_K == 10
    engine = env.build_env(mage)

    @lru_cache(None)
    def lookup(query):
        return json.loads(engine.bm25_search(query, 6))

    audits = [(q, hits) for j in jobs.values() for q, hits in j["original_hits"]]
    for q, hits in audits:
        assert [str(x["docid"]) for x in lookup(q)[: len(hits)]] == hits
    print("Matching previously run title prefixes", len(audits))
    results = {}
    for gate in (True, False):
        for name, f in [
            ("two_thirds", 2 / 3),
            ("half", 1 / 2),
            ("three_quarters", 3 / 4),
        ]:
            key = ("single_" if gate else "all_") + name
            results[key] = {i: simulate(j, lookup, f, gate) for i, j in jobs.items()}
    save("predictions.json", results)
    from experiments.concept_subspaces import run_websearch as w

    refs = {
        row["id"]: mage.extract_exact_answer(row["answers"][-1])
        for row in w.dataset()
        if row["id"] in jobs
    }
    assessment = {}
    for key, rows in results.items():

        def accepted(i, answer):
            pred = mage.extract_exact_answer(answer)
            return bool(pred and mage.answer_matches(pred, refs[i]))

        passed = sorted(i for i, row in rows.items() if accepted(i, row["chosen"]))
        offered = sorted(
            i
            for i, row in rows.items()
            if any(accepted(i, c["answer"]) for c in row["available"])
        )
        base_wins = sorted(i for i, row in rows.items() if accepted(i, row["direct"]))
        stats = {
            "passed": passed,
            "available": offered,
            "baseline": base_wins,
            "oracle": sorted(set(offered + base_wins)),
            "sum_actions": sum(x["actions"] for x in rows.values()),
            "maximum": max(x["actions"] for x in rows.values()),
        }
        print(key, stats)
        assessment[key] = stats
    save("assessment.json", assessment)


if __name__ == "__main__":
    main()
