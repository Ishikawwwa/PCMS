"""Read-only development diagnostics. No API calls, writes to runs or new scores."""

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from . import websearch_env as we
from .constraint_coverage import boundary_text
from .corroborated_answers import normalize
from .evidence_challenge import norm
from .lab_trace import read_json
from .linked_fields import terms
from .run_websearch import dataset
from .websearch_actor import passages, score
from .websearch_replay import records


def plan(state, entries):
    review = state["challenge"]
    first = review.get("original") or {}
    docs = {v["docid"] for v in first.get("citations", [])}
    prior = {
        v["turn"]
        for v in entries.values()
        if v["kind"] == "decision"
        and normalize(v["text"].partition("Prior response (unverified): ")[-1])
        == normalize(first.get("argument", ""))
        and any(link["docid"] in docs for link in v["references"])
    }
    probes = review.get("probes", [])
    query = probes[-1]["query"] if probes else ""
    names = [row["name"] for row in state["competition"]["subjects"].values()]
    entity = query and any(boundary_text(query) == boundary_text(n) for n in names)
    return {
        "query": query,
        "exact_entity": bool(entity),
        "any_repeat": len(prior) >= 2,
        "same_source": len(prior) >= 2 and len(docs) == 1,
        "explore": len(prior) >= 2
        and len(docs) == 1
        and bool(state.get("pair_search")),
    }


def selection(state, docs):
    review = state["challenge"]
    field = review.get("request", {}).get("field", "")
    rows = review["ranking"]
    current = state["answer"]
    incumbent = [r for r in rows if normalize(r["answer"]) == normalize(current)]
    if not incumbent or any(r["grounded"] for r in incumbent):
        return {}
    eligible = [
        r
        for r in rows
        if r["grounded"]
        and not r["conflicts"]
        and (r.get("value_check") or {}).get("verdict") != "contradicted"
    ]
    if not eligible:
        return {}
    most = max(eligible, key=lambda x: len(x["supported_conditions"]))
    result = {"most_clues": most["answer"]}
    if len({normalize(r["answer"]) for r in eligible}) != 1:
        return result
    result["unique"] = most["answer"]
    for row in eligible:
        for key in row["values"]:
            doc = key.partition(":")[0]
            source = passages(doc, docs.get(doc, "")).get(key, {}).get("quote", "")
            before, hit, after = (" " + norm(source) + " ").partition(
                " " + norm(row["answer"]) + " "
            )
            adjacent = before.split()[-1:] + after.split()[:1]
            if hit and set(terms(field)).intersection(adjacent):
                result["direct_role"] = row["answer"]
                if all(not item["supported_conditions"] for item in incumbent):
                    result["no_support_and_role"] = row["answer"]
    return result


def lucene():
    import jnius_config

    (jar,) = (we.STAGE / "packages/pyserini/resources/jars").glob(
        "anserini-*-fatjar.jar"
    )
    jnius_config.set_classpath(str(jar))
    jnius_config.add_options("-Xmx512m")
    from jnius import autoclass

    return autoclass("io.anserini.search.SimpleSearcher")(str(we.STAGE / "bm25"))


def history(d, turn):
    path = d / f"online-{turn}" if turn else d
    return read_json(path / "archive.json", {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    ref = args.reference
    tasks = set(read_json(ref / "manifest.json")["task_ids"])
    mod = we.load_source()
    index = lucene()
    dataset_by_id = {r["id"]: r for r in dataset()}
    observations = []
    for base in sorted(ref.parent.glob("concept-subspaces-lab-websearch-*")):
        cfg = read_json(base / "manifest.json", {})
        if (
            cfg.get("status") != "complete"
            or base.stat().st_mtime > ref.stat().st_mtime
        ):
            continue
        for d in sorted(base.glob("task-*")):
            completed = read_json(d / "results.json", [])
            if not completed:
                continue
            i = int(d.name[5:])
            turn = completed[-1]["turn"]
            state = read_json(d / f"step-{turn}.json")
            if not state.get("challenge", {}).get("ranking"):
                continue
            ar = history(d, turn)
            p = plan(state, ar.get("entries", {}))
            changes = selection(state, {**ar.get("docs", {}), **state["docs"]})
            reference = dataset_by_id[i]["answers"][-1]

            def success(answer, state=state, reference=reference):
                return score(mod, {**state, "answer": answer}, reference)["passed"]

            ok = success(state["answer"])
            assert ok == completed[-1]["passed"]
            item = {
                "run": base.name,
                "task": i,
                "passed": ok,
                "plan": p,
                "alternative": {k: success(v) for k, v in changes.items()},
            }
            if base == ref and p["exact_entity"]:
                field = state["challenge"]["request"]["field"]
                proposed = [p["query"], p["query"] + " " + field]
                item["lexical"] = {
                    q: [str(hit.docid) for hit in index.search(q, 6)] for q in proposed
                }
            observations.append(item)
    latest = [s for s in observations if s["run"] == ref.name]
    assert {s["task"] for s in latest} == tasks
    report = {"observations": observations, "discovery": []}
    for s in latest:
        i = s["task"]
        if not s["plan"]["explore"]:
            continue
        d = ref / f"task-{i}"
        t = read_json(d / "results.json")[-1]["turn"]
        st = read_json(d / f"step-{t}.json")
        # Generate all queries and result lists *before* identifying any positive document.
        conditions = st["challenge"]["request"]["conditions"].values()
        pairs = [
            [str(r.docid) for r in index.search(a + " " + b, 6)]
            for a, b in combinations(conditions, 2)
        ]
        observed = {}
        sessions = []
        for base in sorted(ref.parent.glob("concept-subspaces-lab-websearch-*")):
            if base.stat().st_mtime > ref.stat().st_mtime:
                continue
            task = base / f"task-{i}"
            if (
                not (task / "actions.jsonl").exists()
                or len(read_json(task / "results.json", [])) != t + 1
            ):
                continue
            actions = []
            for record in records(task / "actions.jsonl"):
                event = record["data"]
                decision = event["decision"]
                hits = event["observation"]
                if decision.get("action") == "search" and isinstance(hits, list):
                    query = normalize(decision["argument"])
                    actions.append((query, [v["docid"] for v in hits]))
                elif decision.get("action") == "get_document":
                    actions.append((None, [decision["argument"]]))
            sessions.append(actions)
        # Outcome analysis only. Exclude queries after opening a known source and any
        # query containing a reference answer, then pool distinct recorded searches.
        gold = mod.extract_exact_answer(dataset_by_id[i]["answers"][-1])
        answers = [normalize(a) for a in mod._split_gold_alternatives(gold)]
        value_docs = set()
        for base in sorted(ref.parent.glob("concept-subspaces-lab-websearch-*")):
            if base.stat().st_mtime > ref.stat().st_mtime:
                continue
            results = read_json(base / f"task-{i}" / "results.json", [])
            if results and results[-1]["exact"]:
                value_docs.update(
                    row["docid"]
                    for row in results[-1]["citations"]
                    if any(a in normalize(row["quote"]) for a in answers)
                )
        for actions in sessions:
            for q, docs in actions:
                if q is None:
                    if set(docs) & value_docs:
                        break
                elif not any(a in q for a in answers):
                    observed.setdefault(q, docs)
        found = []
        names = {
            normalize(row["name"]) for row in st["competition"]["subjects"].values()
        }
        initial = normalize(st["challenge"]["original"]["argument"])

        def category(q, initial=initial, names=names):
            if initial in q:
                return "incumbent"
            if any(name in q for name in names - {initial}):
                return "rival"
            return "other"

        for query, hits in observed.items():
            if any(a in query for a in answers):
                continue
            positions = [pos + 1 for pos, doc in enumerate(hits) if doc in value_docs]
            if positions:
                found.append(
                    {
                        "query": query,
                        "category": category(query),
                        "first_rank": min(positions),
                    }
                )
        report["discovery"].append(
            {
                "task": i,
                "forms": len(pairs),
                "keywords": sum(bool(set(p) & value_docs) for p in pairs),
                "distinct_searches": len(observed),
                "categories": Counter(map(category, observed)),
                "known_sources": sorted(value_docs),
                "observed": found,
            }
        )
    args.out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for name, items in (
        ("current", latest),
        ("all including repeated tasks", observations),
    ):
        print(name, len(items), "passed", sum(row["passed"] for row in items))
        for k in ("exact_entity", "any_repeat", "same_source", "explore"):
            print(k, dict(Counter(row["passed"] for row in items if row["plan"][k])))
        for k in ("most_clues", "unique", "direct_role", "no_support_and_role"):
            print(
                k,
                dict(
                    Counter(
                        (row["passed"], row["alternative"][k])
                        for row in items
                        if k in row["alternative"]
                    )
                ),
            )
    print("Lexical", [(x["task"], x["lexical"]) for x in latest if "lexical" in x])
    print(
        "Discovery",
        [
            (
                d["task"],
                d["forms"],
                d["keywords"],
                d["distinct_searches"],
                Counter(x["first_rank"] for x in d["observed"]),
            )
            for d in report["discovery"]
        ],
    )


if __name__ == "__main__":
    main()
