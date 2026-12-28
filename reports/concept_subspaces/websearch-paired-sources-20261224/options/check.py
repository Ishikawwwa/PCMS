"""Diagnostic only. Uses the six local hits at the front of hybrid search."""
import json
import re
import sys
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.concept_subspaces import websearch_env as env
from experiments.concept_subspaces import evidence_challenge as ec
from experiments.concept_subspaces.websearch_actor import query_key, MAX_STEPS
from experiments.concept_subspaces.websearch_replay import records

RUN = ROOT / "runs" / "concept-subspaces-lab-websearch-20261224-101330-paired-sources"


def read(path):
    return json.loads(path.read_bytes())


def save(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def source_data(folder):
    archive = read(folder / "archive.json")
    s = read(folder / "step-0.json")
    (dec,) = (v["data"] for v in records(folder / "timeline.jsonl")
              if v["title"] == "Two-source comparison")
    winner = dec["candidates"][dec["winner"]]
    grade = s["challenge"]["ranking"][dec["winner"]]
    assert s["answer"] == winner["value"] == grade["answer"]
    skip = (grade["grounded"] and not grade["conflicts"] and
            len(set(winner["documents"])) >= 2 and len(winner["clues"]) >= 2)
    if skip:
        return {"protected": True}
    req = s["challenge"]["request"]
    clues = list(req["conditions"].values())
    queries = {"single": clues, "pair": [" ".join(x) for x in combinations(clues, 2)]}
    quotes = {str(n): r["quote"] for n, r in enumerate(s["citations"])}
    labels = ec.roles(req["field"], s["answer"], quotes)
    return {
        "protected": False, "steps": len(s["history"]),
        "seen": set(archive["docs"]) | set(s["docs"]),
        "earlier": {query_key(h["argument"]) for h in s["history"] if h["action"] == "search"},
        "queries": queries,
        "spans": [dict(value=v["value"], adjacent=v["adjacent"]) for v in labels.values()],
        "documents": {**archive["docs"], **s["docs"]},
    }


def lookup(job, engine):
    if job["protected"]:
        return {"protected": True}
    policies = {}
    for typ, queries in job["queries"].items():
        seen = set(job["seen"])
        past = set(job["earlier"])
        remaining = MAX_STEPS - job["steps"]
        steps = []
        for q in queries:
            if query_key(q) in past:
                continue
            past.add(query_key(q))
            ids = list(dict.fromkeys(str(x["docid"]) for x in json.loads(engine.bm25_search(q, 6))))
            active = len(steps) < 3 and remaining >= 2
            opened = []
            if active:
                opened = [doc for doc in ids if doc not in seen][:min(2, remaining - 1)]
                seen.update(opened)
                remaining -= 1 + len(opened)
            steps.append({"query": q, "top": ids, "active": active, "opened": opened})
        policies[typ] = {"extra_actions": MAX_STEPS - job["steps"] - remaining, "steps": steps}
    return {"protected": False, "spans": job["spans"], "policies": policies}


def norm(s):
    return " ".join(re.findall(r"\w+", s.casefold()))


def main():
    m = read(RUN / "manifest.json")
    assert m["status"] == "complete" and not m["retention_unlocked"]
    jobs = {str(i): source_data(RUN / f"task-{i}") for i in m["screen_ids"]}
    mage = env.load_source()
    assert mage.DEFAULT_SEARCH_TOP_K == 10
    engine = env.build_env(mage)
    plan = {key: lookup(job, engine) for key, job in jobs.items()}
    save("lookups.json", plan)
    from experiments.concept_subspaces import run_websearch as runner

    results = {}
    for row in runner.dataset():
        k = str(row["id"])
        if k not in plan:
            continue
        p = plan[k]
        if p["protected"]:
            results[k] = {"protected": True}
            continue
        goal = mage.extract_exact_answer(row["answers"][-1])
        def mentions(text):
            return norm(goal) in norm(text)
        summary = {
            "already_present": [key for key, text in jobs[k]["documents"].items() if mentions(text)],
            "span_matches": [v for v in p["spans"] if mentions(v["value"])],
            "span_count": len(p["spans"]),
        }
        for policy, d in p["policies"].items():
            matches = {}
            for n, step in enumerate(d["steps"]):
                for position, doc in enumerate(step["top"], 1):
                    if doc in jobs[k]["seen"]:
                        continue
                    text = json.loads(engine.get_document(doc))["text"]
                    if mentions(text):
                        matches.setdefault(doc, []).append(
                            dict(query_number=n+1, rank=position, opened=doc in step["opened"])
                        )
            summary[policy] = {"extra_actions": d["extra_actions"], "matching_documents": matches}
        results[k] = summary
    save("availability.json", results)
    print(json.dumps(results, ensure_ascii=False))

if __name__ == "__main__":
    main()
