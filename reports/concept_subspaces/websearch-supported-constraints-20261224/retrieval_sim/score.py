"""Released scoring after all retrieval, passage selections and answers are frozen."""

from hashlib import sha256

from fetch import HERE, local, read, save

from experiments.concept_subspaces.run_websearch import dataset
from experiments.concept_subspaces.websearch_actor import score


def run():
    path = HERE / "decisions.json"
    frozen = read(path)
    digest = sha256(path.read_bytes()).hexdigest()
    mod = local.load_source()
    keys = {
        f"task-{r['id']}": r["answers"][-1]
        for r in dataset()
        if f"task-{r['id']}" in frozen
    }
    assert set(keys) == set(frozen)
    summary = {}
    for policy in next(iter(frozen.values()))["outputs"]:
        passed = []
        exact = []
        costs = []
        changed = []
        for k, r in frozen.items():
            item = r["outputs"][policy]
            if item["answer"] != r["outputs"]["logged"]["answer"]:
                changed.append(k)
            result = score(
                mod, {"answer": item["answer"], "history": [], "citations": []}, keys[k]
            )
            if result["passed"]:
                passed.append(k)
            if result["exact"]:
                exact.append(k)
            costs.append(item["actions"])
        summary[policy] = {
            "passed": passed,
            "exact": exact,
            "changed": changed,
            "sum": sum(costs),
            "max": max(costs),
            "min": min(costs),
        }
        print(policy, len(passed), len(exact), changed, sum(costs), max(costs))
    out = {
        "decision_sha256": digest,
        "results": summary,
        "references": {k: mod.extract_exact_answer(v) for k, v in keys.items()},
    }
    save(HERE / "scores.json", out)
    print(out["references"])


if __name__ == "__main__":
    run()
