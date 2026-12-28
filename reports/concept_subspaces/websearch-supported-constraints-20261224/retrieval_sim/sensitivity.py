"""Apply the frozen rules verbatim to all earlier ranked v2 traces. No new choices."""

import json
from functools import cache
from hashlib import sha256

from decide import inspect
from fetch import CASES, HERE, RUN, local, norm, passages, prepare, read, save, terms

from experiments.concept_subspaces.run_websearch import dataset
from experiments.concept_subspaces.websearch_actor import score


def run():
    dirs = []
    excluded = {}
    for run_dir in sorted(RUN.parent.glob("concept-subspaces-lab-websearch-*")):
        if run_dir.name >= RUN.name:
            continue
        for current in CASES:
            p = run_dir / current.name
            if not (p / "step-0.json").is_file():
                continue
            if not all(
                (p / leaf).is_file()
                and (p / leaf).read_bytes() == (current / leaf).read_bytes()
                for leaf in ["snapshot.json", "archive.json", "indexed-recall.json"]
            ):
                continue
            d = read(p / "step-0.json")
            challenge = d.get("challenge", {})
            if not all(key in challenge for key in ["request", "ranking"]):
                excluded.setdefault(run_dir.name, []).append(current.name)
            else:
                dirs.append(p)
    print("Comparable", len(dirs), "excluded", excluded, flush=True)
    frozen = read(HERE / "decisions.json")
    verified = read(HERE / "verification.json")
    bank = {
        s["query"]: s["lexical_ids"]
        for row in verified.values()
        for s in row["extra"]
        if "query" in s
    }
    old = set(bank)
    mod = local.load_source()
    env = local.build_env(mod)

    @cache
    def clips(doc):
        return passages(doc, json.loads(env.get_document(doc))["text"])

    def replay(p):
        job = prepare(p)
        d = read(p / "step-0.json")
        a = read(p / "archive.json")
        seen = set(a["docs"]) | set(d["docs"])
        job.update(hits={}, support={})
        for label, q in job["probes"].items():
            if label != "linked":
                job["hits"][label] = []
                job["support"][label] = []
                continue
            if q not in bank:
                bank[q] = [str(x["docid"]) for x in json.loads(env.bm25_search(q, 6))]
            ids = [doc for doc in bank[q] if doc not in seen][
                : min(2, job["remaining"] - 1)
            ]
            job["hits"][label] = ids
            first = job["previous"][0]
            role = set(terms(job["field"]))
            anchor = norm(" ".join(first["names"][:1]))
            answer = norm(first["value"])
            evidence = []
            for doc in ids:
                for pid, r in clips(doc).items():
                    words = " " + norm(r["quote"]) + " "
                    if (
                        not anchor
                        or f" {answer} " not in words
                        or f" {anchor} " not in words
                    ):
                        continue
                    evidence.append(
                        {
                            "pid": pid,
                            "words": sorted(role.intersection(terms(r["quote"]))),
                            "preview": r["quote"][:110],
                        }
                    )
            job["support"][label] = sorted(evidence, key=lambda x: -len(x["words"]))[:5]
        item = inspect(p, job)
        return {
            "query": job["probes"].get("linked"),
            "opens": job["hits"].get("linked", []),
            **{
                policy: item["outputs"][policy]
                for policy in ("logged", "bridge", "quote", "both_linked")
            },
        }

    for p in CASES:
        replayed = replay(p)
        for policy in ("logged", "bridge", "quote", "both_linked"):
            assert replayed[policy] == frozen[p.name]["outputs"][policy]
    cases = {}
    for p in dirs:
        cases.setdefault(p.parent.name, {})[p.name] = replay(p)
    choices = HERE / "sensitivity-choices.json"
    save(
        choices,
        {
            "excluded": excluded,
            "cases": cases,
            "exact_cache": sorted(old),
            "new_lexical": sorted(set(bank) - old),
        },
    )
    digest = sha256(choices.read_bytes()).hexdigest()
    keys = {f"task-{r['id']}": r["answers"][-1] for r in dataset()}
    rows = {}
    for run_name, group in cases.items():
        stats = {}
        for policy in ("logged", "bridge", "quote", "both_linked"):
            passed = []
            exact = []
            changed = []
            for k, case in group.items():
                answer = case[policy]["answer"]
                val = score(
                    mod, {"answer": answer, "history": [], "citations": []}, keys[k]
                )
                if val["passed"]:
                    passed.append(k)
                if val["exact"]:
                    exact.append(k)
                if answer != case["logged"]["answer"]:
                    changed.append(k)
            prior = stats.get("logged", {}).get("passed", passed)
            stats[policy] = {
                "n": len(group),
                "changed": changed,
                "passed": passed,
                "exact": exact,
                "gains": sorted(set(passed) - set(prior)),
                "losses": sorted(set(prior) - set(passed)),
                "max_actions": max(v[policy]["actions"] for v in group.values()),
            }
        rows[run_name] = stats
        print(
            run_name,
            len(group),
            len(stats["logged"]["passed"]),
            stats["both_linked"],
            flush=True,
        )
    save(HERE / "sensitivity.json", {"selection_sha256": digest, "results": rows})


if __name__ == "__main__":
    run()
