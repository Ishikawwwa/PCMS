"""Replay decisions using saved actor outputs only. Labels are supplied to evaluation."""

import itertools
import re
from collections import Counter

from inputs import (
    AB,
    HERE,
    OLDER,
    PREFIX,
    RUNS,
    V2,
    judge,
    lines,
    norm,
    queries,
    read,
    releases,
    runner,
    task,
    write,
)

from experiments.concept_subspaces import candidate_matrix as cm
from experiments.concept_subspaces import run_matrix
from experiments.concept_subspaces.compare_websearch import final_record
from experiments.concept_subspaces.websearch_replay import snapshot_hash


def checked(mod, root, i, turn, ref):
    data = read(task(root, i) / "results.json")[turn]
    outcome = judge(mod, data["answer"], ref)
    assert outcome == (data["passed"], data["exact"])
    return data


def aggregate(mod, refs, predictions):
    scores = {i: judge(mod, p, refs[i]) for i, p in predictions.items()}
    return {
        k: [i for i, s in scores.items() if s[pos]]
        for pos, k in enumerate(("pass", "exact"))
    }


def aligned(query, clue):
    # Source spans only. No paraphrase inference. Keep original conditions intact.
    clean = re.sub(r"\s*\([^()]*\)\s*$", "", clue.strip())
    pieces = [norm(s) for s in re.split(r"\.{3}|…", clean)]
    if not all(pieces) or sum(len(s.split()) for s in pieces) < 3:
        return None
    pattern = (
        r"(?<!\w)" + r"\s+(?:\w+\s+){0,12}".join(map(re.escape, pieces)) + r"(?!\w)"
    )
    hits = re.findall(pattern, norm(query))
    return hits[0] if len(hits) == 1 else None


def replay(mod, qs, refs):
    m = read(AB / "manifest.json")
    cohort = runner.cohort(runner.dataset(), m["task_ids"])
    receipt = run_matrix.audit(V2, AB, cohort, mod, m["source_sha256"])
    assert receipt == read(AB / "gate.json")
    times = list(lines(AB / "timeline.jsonl"))
    costs = Counter()
    before = {}
    reviews = {}
    for entry in times:
        d = entry["data"]
        i = d.get("search_task")
        if entry["title"] == "Provider usage":
            assert d["cost_rub"] is not None
            costs[i] += d["cost_rub"]
            if d.get("request_id"):
                before[i, d["request_id"]] = costs[i]
        if entry["title"] == "Candidate evidence review":
            reviews[i, d["step"]] = costs[i]
    policy, meta, clause_summary = {}, {}, {}
    fields = Counter()
    for i, history in qs.items():
        path = task(AB, i)
        s = read(path / "step-0.json")
        actors = list(lines(path / "author_calls.jsonl"))
        assert len(actors) == len(s["history"])
        seq = [(h["step"], h["review"]) for h in s["history"] if h.get("review")]
        assert len(seq) == 3 and s["answer"] == seq[-1][1]["answer"]
        row = next(row for row in cohort if row["id"] == i)
        prior = final_record(V2, i, row, mod, final_only=True)
        a = checked(mod, V2, i, len(history) - 1, refs[i])
        last = checked(mod, AB, i, 0, refs[i])
        assert (
            abs(costs[i] - sum(x["cost_rub"] for x in lines(path / "usage.jsonl")))
            < 1e-6
        )
        plan = next(
            x
            for x in read(path / "candidate-checks.json").values()
            if "requirements" in x
        )
        query = history[-1]
        cut = [x for x in plan["requirements"] if not cm.contains(query, x)]
        salvaged = [x for x in cut if aligned(query, x)]
        clause_summary[i] = {
            "raw": len(plan["requirements"]),
            "linked": len(plan["requirements"]) - len(cut),
            "extra": len(salvaged),
            "unresolved": [x for x in cut if x not in salvaged],
        }
        meta[i] = {"v2": a["answer"], "original": last["answer"], "stages": []}
        for step, review in seq:
            report = review["report"]
            cell = report["rows"]["p"]["cells"]["F"]
            proposed = [
                report["scores"][k]
                for k, h in report["marks"].items()
                if h["candidate"] == "p" and h["requirement"] == "F"
            ]
            fields["reviews"] += 1
            fields["no_valid_field_mark"] += int(not proposed)
            fields["unknown"] += int(cell == "?")
            fields["blocked"] += int(review["blocked"])
            fields[review["reason"]] += 1
            meta[i]["stages"].append(
                {
                    "step": step,
                    "proposal": review["answer"],
                    "field": cell,
                    "reason": review["reason"],
                    "field_scores": proposed,
                    "passes": judge(mod, review["answer"], refs[i])[0],
                }
            )

        def add(name, answer, steps, rub, unpriced=0, case=i):
            policy.setdefault(name, {})[case] = (answer, steps, rub, unpriced)

        add("v2", a["answer"], prior["actions"], prior["known_rub"], prior["unpriced"])
        add("actual", last["answer"], last["steps"], costs[i])
        for name, position, reviewed in [
            ("first", 0, False),
            ("after_one", 1, False),
            (
                "conflict_only",
                next(
                    (
                        k
                        for k, (_, v) in enumerate(seq)
                        if not v["report"]["rows"]["p"]["conflicts"]
                    ),
                    2,
                ),
                True,
            ),
            (
                "stop_on_repeat",
                1 if norm(seq[0][1]["answer"]) == norm(seq[1][1]["answer"]) else 2,
                False,
            ),
        ]:
            step, rev = seq[position]
            rub = (
                reviews[i, step]
                if reviewed
                else before[i, actors[step - 1]["request_id"]]
            )
            add(name, rev["answer"], step, rub)
    result = {}
    for name, p in policy.items():
        sc = aggregate(mod, refs, {i: x[0] for i, x in p.items()})
        result[name] = dict(
            **sc,
            steps=sum(x[1] for x in p.values()),
            rub=round(sum(x[2] for x in p.values()), 6),
            unknown=sum(x[3] for x in p.values()),
        )
    assert result["v2"]["pass"] == sorted(receipt["baseline_passes"])
    assert result["actual"]["pass"] == sorted(receipt["passed"])
    oracle = [i for i, v in meta.items() if any(x["passes"] for x in v["stages"])]
    return {
        "policies": result,
        "proposals": meta,
        "fields": dict(fields),
        "clauses": clause_summary,
        "proposal_ceiling": oracle,
        "setup_rub": costs["setup"],
    }


def grounding(run, query):
    """Four input-only heuristics. Scores use only model citations, never reference citations."""
    quotes = run["citations"]
    ans = norm(run["answer"])
    docs = {x["docid"] for x in quotes}
    answer_terms = set(ans.split())
    query_terms = {w for w in norm(query).split() if len(w) >= 5 or w.isdigit()}
    text = " ".join(norm(x["quote"]) for x in quotes)
    supported = {
        x["docid"]
        for x in quotes
        if ans and " " + ans + " " in " " + norm(x["quote"]) + " "
    }
    words = set(text.split())
    return {
        "literal": len(supported),
        "sources": len(docs),
        "coverage": len(words & query_terms),
        "components": len(words & answer_terms) / max(1, len(answer_terms)),
    }


def previous(mod, qs, refs):
    matches = []
    anchor = read(OLDER / "manifest.json")
    for folder in sorted(RUNS.glob(PREFIX + "*")):
        if not (folder / "manifest.json").exists():
            continue
        m = read(folder / "manifest.json")
        same = [
            "replay_from",
            "dataset_sha256",
            "search_env_sha256",
            "archive_sha256",
            "model",
            "route",
            "jev_model",
            "max_steps",
            "memory_tokens",
            "embedding_model",
            "temperature",
        ]
        if m["status"] != "complete" or any(m.get(k) != anchor[k] for k in same):
            continue
        for i in qs:
            assert (
                snapshot_hash(read(task(folder, i) / "archive.json"))
                == anchor["archive_sha256"][str(i)]
            )
        matches.append(folder)
    by_method = {}
    for folder in matches:
        rows = {}
        for i, q in qs.items():
            run = checked(mod, folder, i, 0, refs[i])
            rows[i] = {"text": run["answer"], "weights": grounding(run, q[-1])}
        by_method[folder.name[len(PREFIX) :]] = rows

    def report(methods):
        names = list(methods)
        individual = {
            name: aggregate(mod, refs, {i: v["text"] for i, v in methods[name].items()})
            for name in names
        }
        ceiling = {
            k: sorted(set().union(*(s[k] for s in individual.values())))
            for k in ("pass", "exact")
        }
        votes = {}
        for i in qs:
            replies = [m[i]["text"] for m in methods.values() if m[i]["text"]]
            counts = Counter(map(norm, replies))
            top = counts.most_common(1)[0][0]
            votes[i] = next(x for x in replies if norm(x) == top)

        def evaluate_pair(a, b, rule):
            predicted = {}
            for i in qs:
                x, y = methods[a][i], methods[b][i]
                # Always accept an answer over an empty one, otherwise break ties by the first arm.
                predicted[i] = max(
                    (x, y), key=lambda obj: (bool(obj["text"]), obj["weights"][rule])
                )["text"]
            return aggregate(mod, refs, predicted)

        choices = list(next(iter(methods[names[0]].values()))["weights"])
        pairs = {}
        for rule in choices:
            obs = [
                evaluate_pair(a, b, rule) for a, b in itertools.permutations(names, 2)
            ]
            pairs[rule] = {
                "histogram": dict(sorted(Counter(len(o["pass"]) for o in obs).items())),
                "exact_max": max(len(o["exact"]) for o in obs),
                "gated": sum(
                    len(o["pass"]) >= 7 and set(baseline) <= set(o["pass"]) for o in obs
                ),
            }
        oracle_pairs = Counter(
            len(set(individual[a]["pass"]) | set(individual[b]["pass"]))
            for a, b in itertools.combinations(names, 2)
        )
        return {
            "individual": individual,
            "ceiling": ceiling,
            "plurality": aggregate(mod, refs, votes),
            "pairs": pairs,
            "oracle_pairs": dict(sorted(oracle_pairs.items())),
        }

    baseline = read(AB / "gate.json")["baseline_passes"]
    all_runs = report(by_method)
    leave_out = {
        name: report({k: v for k, v in by_method.items() if k != name})["ceiling"]
        for name in by_method
    }
    return dict(archive=anchor["replay_from"], **all_runs, leave_out=leave_out)


if __name__ == "__main__":
    mod = runner.load_source()
    qs = queries()
    refs = releases(mod)
    outcome = replay(mod, qs, refs)
    print(outcome["policies"], outcome["fields"], outcome["proposal_ceiling"])
    print(
        "Clause alignment",
        {
            k: sum(r[k] for r in outcome["clauses"].values())
            for k in ("raw", "linked", "extra")
        },
    )
    older = previous(mod, qs, refs)
    print(
        older["individual"],
        older["ceiling"],
        older["plurality"],
        older["pairs"],
        older["oracle_pairs"],
    )
    write(HERE / "decisions.json", {"v2": outcome, "older": older})
