"""Stress tests for the two exploratory results. No probabilities of live success."""

from collections import Counter
from random import Random

from decisions import aggregate
from evidence import portfolio_scores
from inputs import (
    AB,
    HERE,
    PREFIX,
    RUNS,
    lines,
    norm,
    queries,
    read,
    releases,
    runner,
    task,
    write,
)
from neighborhood import local_ranks
from pairs import branch, select
from rank import rotate
from spans import screen


def selection(qs, mod, refs):
    pairs = read(HERE / "pairs.json")
    # A post-hoc illustration chosen from the sweep. Never treated as independent evaluation.
    winners = pairs["spans"]["30"]["qualifying"]
    (name,) = winners
    names = name.split(" then ")
    branches = []
    for n in names:
        folder = RUNS / (PREFIX + n)
        proposals = screen(folder, qs)
        records = {
            i: branch(folder, i, 0, read(task(folder, i) / "archive.json")["docs"])
            for i in qs
        }
        for i, v in records.items():
            assert v["answer"] == proposals[i]["base"]
            v["span"] = proposals[i]["selected"]
        branches.append(records)
    selected = select(*branches, "grounded", 30)
    predictions = {
        i: branches[int(v["used_second"])][i]["span"] for i, v in selected.items()
    }
    assessed = aggregate(mod, refs, predictions)
    assert assessed["pass"] == assessed["exact"] == winners[name]["pass"]
    ablations = {}
    for k in ["original", "second", "span_alone", "two_routes", "both"]:
        answers = {
            "original": {i: v["answer"] for i, v in branches[0].items()},
            "second": {i: v["answer"] for i, v in branches[1].items()},
            "span_alone": {i: v["span"] for i, v in branches[0].items()},
            "two_routes": {i: v["value"] for i, v in selected.items()},
            "both": predictions,
        }[k]
        ablations[k] = aggregate(mod, refs, answers)
    return {
        "methods": names,
        "ablations": ablations,
        "trace": {i: dict(**selected[i], final=v) for i, v in predictions.items()},
    }


def stability(qs, draws=100):
    from neighborhood import pivot

    # All leads are considered when reconstructing order. No new searches.
    paths = read(HERE / "evidence.json")["tasks"]
    observed = read(HERE / "challenge.json")["records"]
    origins = {
        e["data"]["search_task"]: e["data"]["origin_scores"]
        for e in lines(AB / "timeline.jsonl")
        if e["title"] == "Competing candidate subspaces"
    }
    tally = {}
    series = {}
    for i in qs:
        rec = observed[str(i)]
        if len(rec["cited"]) > 1:
            continue
        a = read(task(AB, i) / "archive.json")
        freq = Counter()
        snippets = {}
        for x in a["entries"].values():
            if x["kind"] == "lead":
                freq.update(set(norm(x["text"]).split()))
                if x["docid"] not in a["docs"]:
                    snippets.setdefault(x["docid"], []).append(x["text"])
        pivots = {d: pivot(texts, freq) for d, texts in snippets.items()}
        selected = [x["anchor"] for x in paths[str(i)]["branches"]]
        target = rec["suggest"]
        base_origins = origins[i]
        # Cache the two source orderings and preserve the original tie order of each simulation.
        prev = portfolio_scores(a, {d: q for d, q in pivots.items() if q})

        def shortlist(scores, case=i, archive=a, options=pivots, memo=prev):
            local = local_ranks(case, scores, archive)[0]
            order = rotate([local["gap"], local["turn_count"]])
            key = tuple(d for d in order if options[d])
            return rotate(
                [
                    sorted(key, key=lambda d: -memo[d][metric])
                    for metric in ("rarest", "total")
                ]
            )[:5]

        assert shortlist(base_origins) == selected
        tally[i] = {}
        for scale in [0.01, 0.02, 0.05]:
            rng = Random(12345 + i)
            touched = []
            identical = 0
            for _ in range(draws):
                modified = {
                    k: min(1, max(0, s + rng.uniform(-scale, scale)))
                    for k, s in base_origins.items()
                }
                new = shortlist(modified)
                identical += int(set(new) == set(selected))
                touched.append(target in new)
            tally[i][str(scale)] = {
                "same_set": identical,
                "retained": sum(touched) if target else None,
            }
            if target and target in rec["reaches"]:
                series.setdefault(str(scale), []).append(touched)
    together = {
        k: sum(all(trial) for trial in zip(*v, strict=True)) for k, v in series.items()
    }
    return {
        "draws": draws,
        "all_useful_suggestions_retained": together,
        "per_case": tally,
    }


if __name__ == "__main__":
    mod = runner.load_source()
    qs = queries()
    refs = releases(mod)
    ex = selection(qs, mod, refs)
    print(ex["ablations"], flush=True)
    pert = stability(qs)
    print(pert, flush=True)
    write(HERE / "stress.json", {"older": ex, "v2": pert})
