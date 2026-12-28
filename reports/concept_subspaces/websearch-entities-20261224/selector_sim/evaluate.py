"""Score immutable predictions after selection. No references enter replay.py."""
import sys
from hashlib import sha256
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay import HERE, MODES, RUNS, SCREEN, load, save, field_supported
from experiments.concept_subspaces.websearch_actor import score
from experiments.concept_subspaces import run_websearch as runner

SEAL = "1a7a2db5dc2f6c183975cde0fa3aba18e7985bc6bd41f5a736a07dfbe57cbeb7"


def check_case(case, saved, evaluate):
    assert case["saved"] == saved["answer"]
    outcome = evaluate(case["saved"])
    assert outcome == {k: saved[k] for k in ("passed", "exact")}
    if not case["available"]:
        return dict(saved=outcome, available=False)
    rows, local = case["rows"], case["local"]
    ranked = [evaluate(r["answer"]) for r in rows]
    readings = [evaluate(item["value"]) for item in local]
    orig = case["original"]
    data = dict(saved=outcome, available=True,
                saved_contradicted=orig is not None and rows[orig]["verdict"] == "contradicted",
                n_ranked=len(rows), n_local=len(local), outputs={})
    for key in ("passed", "exact"):
        data[key] = dict(
            ranking=[i for i, val in enumerate(ranked) if val[key]],
            literal_local=[i for i, val in enumerate(readings) if val[key]],
            verified_field=[i for i, val in enumerate(ranked)
                            if val[key] and rows[i]["grounded"] and field_supported(rows[i], .6)],
            eligible=[i for i in case["outputs"]["primary"]["eligible"] if ranked[i][key]],
        )
    for mode, pick in case["outputs"].items():
        i = pick["rank"]
        current = evaluate("" if i is None else rows[i]["answer"])
        assert i is None or rows[i]["verdict"] != "contradicted"
        data["outputs"][mode] = dict(rank=i, changed=i is None or rows[i]["answer"] != case["saved"],
                                     abstained=i is None, **current)
    return data


def aggregate(cases):
    out = {}
    for key in ("passed", "exact"):
        before = {t for t, row in cases.items() if row["saved"][key]}
        agg = out[key] = dict(before=sorted(before))
        if not all(row["available"] for row in cases.values()):
            assert not any(row["available"] for row in cases.values())
            continue
        for pool in ("ranking", "literal_local", "verified_field", "eligible"):
            agg[pool] = [t for t, row in cases.items() if row[key][pool]]
        agg["union"] = sorted(set(agg["ranking"]) | set(agg["literal_local"]))
        for mode in MODES:
            after = {t for t, row in cases.items() if row["outputs"][mode][key]}
            agg[mode] = dict(after=sorted(after), gains=sorted(after - before),
                             losses=sorted(before - after))
    if "union" in out["passed"]:
        out.update(n_ranked=sum(c["n_ranked"] for c in cases.values()),
                   n_local=sum(c["n_local"] for c in cases.values()),
                   saved_contradicted=[t for t, row in cases.items() if row["saved_contradicted"]],
                   abstentions={m: [t for t, row in cases.items() if row["outputs"][m]["abstained"]]
                                for m in MODES},
                   changed={m: [t for t, row in cases.items() if row["outputs"][m]["changed"]]
                            for m in MODES})
    return out


def evaluate_all():
    pred = HERE / "predictions.json"
    assert sha256(pred.read_bytes()).hexdigest() == SEAL
    predictions = load(pred)
    m = load(SCREEN / "manifest.json")
    assert m["search_env_sha256"] == runner.ENV_SHA and m["dataset_sha256"] == runner.DATA_SHA
    scorer = runner.load_source()
    cohort = runner.cohort(runner.dataset(), m["screen_ids"])
    results = dict(predictions_sha256=SEAL, scorer=runner.ENV_SHA,
                   dataset=runner.DATA_SHA, cases_by_run={}, summary={})
    for run, cases in predictions["cases_by_run"].items():
        checked = results["cases_by_run"][run] = {}
        for task in cohort:
            t = str(task["id"])
            folder = RUNS / run / f"task-{t}"
            assert task["questions"][-1] == load(folder / "snapshot.json")["query"]
            (record,) = load(folder / "results.json")

            def evaluate(answer, gold=task["answers"][-1]):
                test = score(scorer, {"answer": answer, "history": [], "citations": []}, gold)
                return {k: test[k] for k in ("passed", "exact")}

            checked[t] = check_case(cases[t], record, evaluate)
        summary = results["summary"][run] = aggregate(checked)
        s = summary["passed"]
        print(run[32:], "recorded", s["before"])
        if "union" not in s:
            print("  no ranking")
            continue
        print("  ceiling", s["ranking"], s["literal_local"], s["verified_field"], s["eligible"])
        print("  primary", s["primary"], "abstain", summary["abstentions"]["primary"],
              "saved contradiction", summary["saved_contradicted"])
        print("  variants", [s[k]["after"] for k in MODES], "exact", summary["exact"]["primary"])
    save(HERE / "evaluation.json", results)


if __name__ == "__main__":
    evaluate_all()
