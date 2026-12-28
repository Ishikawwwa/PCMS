"""Use the exact new selector on recorded inputs, plus deterministic ablations."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256

from simulate import HERE, ROOT, RUN, case, read, rm, save, score

from experiments.concept_subspaces import corroborated_answers as ca


def replay(c, floor=0.60, dropped=None, reverse=False):
    old = c["current"]
    ranking = c["candidates"]
    if not ranking:
        return c["selected"], None
    inputs = []
    checks = []
    for row in ranking:
        refs = {k: c["records"][k] for k in row["passages"]}
        inputs.append(
            {
                "subject": row["subject"],
                "answer": row["answer"],
                "refs": refs,
                "value_ids": row["values"],
            }
        )
        # Fixed original decision. Removing a source only tests the new override.
        criteria = [k for k in row["support"] if k != "value"]
        supported = [
            k
            for k in criteria
            if row["support"][k] >= floor and row["conflict"][k] < floor
        ]
        if floor == 0.60:
            assert set(supported) == set(row["supported_conditions"])
        checks.append(
            {
                **row,
                "supported_conditions": supported,
                "grounded": row["grounded"]
                and all(o["docid"] != dropped for o in refs.values()),
            }
        )
    if reverse:
        old = None if old is None else len(ranking) - 1 - old
        inputs.reverse()
        checks.reverse()
    verdict = ca.compare(inputs, checks, old)
    if not verdict["changed"]:
        return c["selected"], None
    win = verdict["winner"]
    return inputs[win]["answer"], verdict["candidates"][win]


def predict():
    cases = read(HERE / "predictions.json")
    outputs = {}
    for name, batch in cases.items():
        results = {}
        for key in batch:
            c = case(RUN.parent / name / f"task-{key}")
            chosen, info = replay(c)
            assert replay(c, reverse=True)[0] == chosen
            results[key] = {
                "before": c["selected"],
                "after": chosen,
                "replacement": info,
                "clue_cutoff": {
                    str(n): replay(c, floor=n / 100)[0] for n in range(50, 81)
                },
                "drop": {
                    d: replay(c, dropped=d)[0] for d in batch[key]["remove_document"]
                },
            }
        outputs[name] = results
    save("live-predictions.json", outputs)


def evaluate():
    guesses = read(HERE / "live-predictions.json")
    ids = read(RUN / "manifest.json")["screen_ids"]
    judge = rm.runner.load_source()
    refs = {
        row["id"]: row["answers"][-1] for row in rm.runner.dataset() if row["id"] in ids
    }
    out = {}
    for name, rows in guesses.items():

        def good(k, answer):
            return score(
                judge, {"answer": answer, "history": [], "citations": []}, refs[int(k)]
            )["passed"]

        sweep = Counter(
            sum(good(k, v["clue_cutoff"][str(n)]) for k, v in rows.items())
            for n in range(50, 81)
        )
        before = [k for k, v in rows.items() if good(k, v["before"])]
        after = [k for k, v in rows.items() if good(k, v["after"])]
        details = {
            "before": before,
            "after": after,
            "clue_cutoff_score_counts": dict(sweep),
            "changes": {
                k: v["replacement"] for k, v in rows.items() if v["replacement"]
            },
            "lost_overrides_when_removed": {
                k: [d for d, value in v["drop"].items() if not good(k, value)]
                for k, v in rows.items()
                if k in after and k not in before
            },
        }
        out[name] = details
        print(
            name.split("-")[-1],
            before,
            after,
            dict(sweep),
            details["lost_overrides_when_removed"],
        )
    save(
        "live-results.json",
        {
            "selector_sha256": sha256(
                (
                    ROOT / "experiments/concept_subspaces/corroborated_answers.py"
                ).read_bytes()
            ).hexdigest(),
            "results": out,
        },
    )


if __name__ == "__main__":
    predict()
    evaluate()
