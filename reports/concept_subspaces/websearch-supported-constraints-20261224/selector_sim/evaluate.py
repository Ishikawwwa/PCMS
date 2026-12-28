"""Post-selection official and normalized exact scoring, with arm-specific regressions."""
from decimal import Decimal
from hashlib import sha256

from decide import DIRECT, READER, HERE, read, save
from experiments.concept_subspaces import run_websearch as runner
from experiments.concept_subspaces.websearch_actor import score

SEAL = "d970aaacb4be0625e8532594c12bafb04734f607bdeb12d6c7b14bf9cd606544"


def evaluate():
    path = HERE / "decisions.json"
    assert sha256(path.read_bytes()).hexdigest() == SEAL
    records = read(path)["cases"]
    m = read(READER / "manifest.json")
    assert m["search_env_sha256"] == runner.ENV_SHA and m["dataset_sha256"] == runner.DATA_SHA
    scorer = runner.load_source()
    cohort = runner.cohort(runner.dataset(), m["task_ids"])
    cases = {}
    for task in cohort:
        t = str(task["id"])
        record = records[t]
        f = record["evidence"]
        assert task["questions"][-1] == read(READER / f"task-{t}/snapshot.json")["query"]
        assert len(task["questions"]) - 1 == record["turn"]

        def check(answer, reference=task["answers"][-1]):
            test = score(scorer, {"answer": answer, "history": [], "citations": []}, reference)
            return {k: test[k] for k in ("passed", "exact")}

        outputs = {key: check(f[arm]) for key, arm in record["selection"].items()}
        for name, run in (("direct", DIRECT), ("reader", READER)):
            saved = read(run / f"task-{t}/results.json")[-1]
            assert saved["answer"] == f[name] and saved["steps"] == f[name + "_steps"]
            assert outputs[name] == {key: saved[key] for key in ("passed", "exact")}
        ranked = [check(answer) for answer in f["board_answers"]]
        cases[t] = dict(outputs=outputs, board_accepted=[i for i, x in enumerate(ranked) if x["passed"]],
                        board_exact=[i for i, x in enumerate(ranked) if x["exact"]])
    summary = {}
    for criterion in ("passed", "exact"):
        accepted = {k: {int(t) for t, case in cases.items() if case["outputs"][k][criterion]}
                    for k in next(iter(cases.values()))["outputs"]}
        direct = accepted["direct"]
        reader = accepted["reader"]
        summary[criterion] = dict(oracle_union=sorted(direct | reader), policies={
            key: dict(count=len(outcomes), passed=sorted(outcomes), gained_vs_direct=sorted(outcomes-direct),
                      lost_vs_direct=sorted(direct-outcomes), gained_vs_reader=sorted(outcomes-reader),
                      lost_vs_reader=sorted(reader-outcomes)) for key, outcomes in accepted.items()
        })
        print(criterion, summary[criterion]["oracle_union"])
        for k,r in summary[criterion]["policies"].items():
            print(k,r["count"],r["gained_vs_direct"],r["lost_vs_direct"],r["gained_vs_reader"],r["lost_vs_reader"])
    actions = {}
    for name in ("direct_steps", "reader_steps", "paired_steps", "shared_steps"):
        values = {t: r["evidence"][name] for t,r in records.items()}
        actions[name] = dict(total=sum(values.values()), maximum=max(values.values()),
                             over=[t for t,val in values.items() if val > m["max_steps"]])
    costs = {}
    for name in ("reader_cost", "direct_cost"):
        usage = [r[name] for r in records.values()]
        costs[name] = dict(requests=sum(u["calls"] for u in usage),
                           missing=sum(u["missing"] for u in usage),
                           known_rub=str(sum(Decimal(u["known_rub"]) for u in usage)))
    print(actions, costs)
    return dict(decisions_sha256=SEAL, scorer=runner.ENV_SHA, dataset=runner.DATA_SHA, summary=summary,
                cases=cases, actions=actions, costs=costs)


if __name__ == "__main__":
    save(HERE / "evaluation.json", evaluate())
