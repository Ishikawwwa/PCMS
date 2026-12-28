"""Replay decision rules on saved trajectories, then score frozen predictions."""

import ast
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PREFIX = "concept-subspaces-lab-websearch-"
V2 = ROOT / "runs" / (PREFIX + "20261222-162203-incremental-v2")
NEW = ROOT / "runs" / (PREFIX + "20261224-113402-supported-constraints")
ENV = "4cabec57462cf1f847f4b3c17aa20f45714609c074b1ef4985e5afc03b582f62"


def read(p):
    return json.loads(p.read_bytes())


def records(p):
    return [json.loads(line) for line in p.read_bytes().splitlines()]


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def norm(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def cost(rows):
    return [
        round(sum(x["cost_rub"] or 0 for x in rows), 8),
        sum(x["cost_rub"] is None for x in rows),
    ]


def inputs(path, i, direct=False):
    p = path / f"task-{i}"
    if direct:
        # Locate the final by turn index. No results or reference answers needed.
        t = max(int(f.stem.split("-")[1]) for f in p.glob("step-*.json"))
    else:
        t = 0
    state = read(p / f"step-{t}.json")
    history = state["history"]
    bill = records(p / "usage.jsonl")
    if direct:
        # Some indexing requests for the preceding question have the final turn
        # number. Count actor requests matched to its log plus Jev and embeddings.
        ids = {
            x["request_id"] for x in records(p / "author_calls.jsonl") if x["turn"] == t
        }
        bill = [
            x
            for x in bill
            if x["traveler"] == t
            and (
                x["operation"] != "agent"
                or x.get("request_id") in ids
                or x["request_status"] == "failed"
            )
        ]
    c = state.get("challenge", {})
    first = c.get("first_step", len(history))
    suffix = history[first - 1 :]
    return {
        "answer": state["answer"],
        "original": (c.get("original") or {}).get("argument", ""),
        "prior": state["prior"],
        "ranking": c.get("ranking"),
        "steps": len(history),
        "prefix_steps": first - 1,
        "prefix_docs": {
            x["argument"]
            for x in history[: first - 1]
            if x["action"] == "get_document" and not x.get("error")
        },
        "suffix_steps": len(suffix),
        "suffix_docs": {
            x["argument"]
            for x in suffix
            if x["action"] == "get_document" and not x.get("error")
        },
        "docs": set(state["docs"]),
        "finishes": int(history[-1]["action"] == "finish"),
        "cost": cost(bill),
    }


def load():
    m = read(NEW / "manifest.json")
    tasks = sorted(m["task_ids"])
    direct = {i: inputs(V2, i, True) for i in tasks}
    archive = {i: set(read(NEW / f"task-{i}" / "archive.json")["docs"]) for i in tasks}
    variants = {}
    names = {}
    for p in sorted((ROOT / "runs").glob(PREFIX + "*")):
        if p > NEW or not (p / "manifest.json").is_file():
            continue
        manifest = read(p / "manifest.json")
        if manifest.get("replay_from") != V2.name or manifest["status"] != "complete":
            continue
        for field in (
            "model",
            "memory_tokens",
            "temperature",
            "max_steps",
            "seed",
            "dataset_sha256",
            "search_env_sha256",
            "index_sha256",
        ):
            assert m[field] == manifest[field]
        key = p.name[len(PREFIX) + 16 :]
        names[key] = p
        variants[key] = {}
        for i in sorted(manifest["task_ids"]):
            folder = f"task-{i}"
            for f in ("snapshot.json", "archive.json", "indexed-recall.json"):
                assert digest(p / folder / f) == digest(NEW / folder / f)
            row = inputs(p, i)
            assert (
                direct[i]["prior"]
                == row["prior"]
                == read(p / folder / "snapshot.json")["context"]
            )
            variants[key][i] = row
    return direct, archive, variants, names


def strength(ranking):
    best = {}
    for row in ranking or []:
        if not (
            row["grounded"]
            and not row["conflicts"]
            and (row.get("value_check") or {}).get("verdict") != "contradicted"
        ):
            continue
        key = norm(row["answer"])
        clues = len(set(row["supported_conditions"]))
        if key and (key not in best or clues > best[key][0]):
            best[key] = (clues, row["answer"])
    peak = max((n for n, _ in best.values()), default=0)
    leaders = [a for n, a in best.values() if n == peak]
    leader = leaders[0] if len(leaders) == 1 and peak >= 2 else ""
    return {k: x[0] for k, x in best.items()}, leader


def vote(direct, others):
    values = [x for x in [direct, *others] if norm(x)]
    counts = Counter(map(norm, values))
    leaders = [k for k, v in counts.items() if v == max(counts.values())]
    if len(leaders) != 1:
        return direct
    return next(v for v in values if norm(v) == leaders[0])


def branch(row, direct, archive):
    # A feasibility check only. The prefix change might alter every later action.
    steps = direct["steps"] - direct["finishes"] + row["suffix_steps"]
    answer = norm(row["answer"])
    available = archive | direct["docs"] | row["suffix_docs"]
    refs = [
        {pid.split(":")[0] for pid in x["passages"]}
        for x in row["ranking"] or []
        if norm(x["answer"]) == answer
    ]
    return {
        "combined_steps": direct["steps"] - direct["finishes"] + row["steps"],
        "replacement_steps": steps,
        "citation_docs_available": bool(refs) and all(s <= available for s in refs),
        "all_in_suffix": bool(refs) and all(s <= row["suffix_docs"] for s in refs),
    }


def predictions(direct, archive, variants):
    full = [name for name, run in variants.items() if set(run) == set(direct)]
    result = {}
    for name, run in variants.items():
        result[name] = {}
        for i, row in run.items():
            base = direct[i]["answer"]
            final = row["answer"]
            orig = row["original"] or final
            counts, leader = strength(row["ranking"])
            strong = counts.get(norm(final), 0) >= 2
            sole = strong and norm(leader) == norm(final)
            history = [other for other in full if other != name]
            plurality = vote(base, [variants[other][i]["answer"] for other in history])
            earlier = vote(
                base,
                [
                    variants[other][i]["answer"]
                    for other in history
                    if list(variants).index(other) < list(variants).index(name)
                ],
            )
            choices = {
                "submitted": final,
                "direct": base,
                "provisional": orig,
                "plurality": plurality,
                "earlier_plurality": earlier,
            }
            fallback = {
                "direct": base,
                "own": orig,
                "vote": plurality,
                "earlier": earlier,
            }
            for title, answer in fallback.items():
                choices["strong_" + title] = final if strong else answer
                choices["unique_" + title] = final if sole else answer
            for title, answer in (("direct", base), ("own", orig)):
                change = leader and counts[norm(leader)] > counts.get(norm(answer), 0)
                choices["overlay_" + title] = leader if change else answer
            # Exploratory, specified after inspecting decision provenance.
            revision = bool(row["original"]) and norm(final) != norm(orig) and strong
            timing = branch(row, direct[i], archive[i])
            fits = (
                timing["replacement_steps"] <= 30 and timing["citation_docs_available"]
            )
            choices["revisions_direct"] = final if revision else base
            choices["revisions_earlier"] = final if revision else earlier
            choices["revisions_budget_proxy"] = final if revision and fits else base
            choices["strong_budget_proxy"] = final if strong and fits else base
            choices["two_branches_capped"] = (
                final if revision and timing["combined_steps"] <= 30 else base
            )
            # Sweep every possible amount of extra review overhead, preserving
            # the fixed 30-action limit. No reserve is selected for deployment.
            for overhead in range(1, 31):
                choices[f"reserve_{overhead}"] = (
                    final
                    if strong and fits and timing["replacement_steps"] + overhead <= 30
                    else base
                )
            # Alternative initial answers test how much the result depends on
            # exactly reproducing the v2 prefix. Missing proposals stay missing.
            if name == "supported-constraints":
                for other in history:
                    if not any(x["original"] for x in variants[other].values()):
                        continue
                    prior = variants[other][i]
                    substitute = {
                        "steps": prior["prefix_steps"],
                        "finishes": 0,
                        "docs": prior["prefix_docs"],
                    }
                    alt = branch(row, substitute, archive[i])
                    valid = (
                        strong
                        and alt["replacement_steps"] <= 30
                        and alt["citation_docs_available"]
                    )
                    choices["prefix_" + other] = (
                        (final if valid else prior["original"])
                        if prior["original"]
                        else ""
                    )
            result[name][i] = {
                "predictions": choices,
                "strong": strong,
                "unique": sole,
                "revision": revision,
                "support": counts.get(norm(final), 0),
                "direct_cost": direct[i]["cost"],
                "reader_cost": row["cost"],
                **timing,
            }
    return result


def evaluator():
    f = ROOT / "external/MAGE/benchmark/websearch/search_env.py"
    if digest(f) != ENV:
        raise ValueError("Unexpected scorer revision")
    names = {
        "normalize_answer",
        "answer_matches",
        "_split_gold_alternatives",
        "extract_exact_answer",
    }
    tree = ast.parse(f.read_bytes())
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    env = {"re": re}
    exec(compile(tree, str(f), "exec"), env)  # noqa: S102 - four functions from pinned source
    dataset = ROOT / "tmp/websearch/data.jsonl"
    assert digest(dataset) == read(NEW / "manifest.json")["dataset_sha256"]
    extract = env["extract_exact_answer"]
    normalize = env["normalize_answer"]
    references = {v["id"]: extract(v["answers"][-1]) for v in records(dataset)}

    def score(i, answer):
        prediction = extract(answer)
        gold = references[i]
        exact = any(
            normalize(prediction) == normalize(x)
            for x in env["_split_gold_alternatives"](gold)
        )
        return bool(prediction and env["answer_matches"](prediction, gold)), bool(
            prediction and exact
        )

    return score


def evaluate(preds, direct, variants, names):
    score = evaluator()

    def verify(path, i, answer):
        logged = read(path / f"task-{i}" / "results.json")[-1]
        assert logged["answer"] == answer
        assert score(i, answer) == (logged["passed"], logged["exact"])

    for i, d in direct.items():
        verify(V2, i, d["answer"])
    baseline = {i for i, d in direct.items() if score(i, d["answer"])[0]}
    results = {}
    for name, run in preds.items():
        for i, row in run.items():
            verify(names[name], i, row["predictions"]["submitted"])
        ranked = all(v["ranking"] is not None for v in variants[name].values())
        summary = {}
        for policy in next(iter(run.values()))["predictions"]:
            if not ranked and policy not in {
                "submitted",
                "direct",
                "plurality",
                "earlier_plurality",
            }:
                continue
            marked = {i: score(i, row["predictions"][policy]) for i, row in run.items()}
            passed = {i for i, (ok, _) in marked.items() if ok}
            summary[policy] = {
                "n": len(passed),
                "exact": sum(e for _, e in marked.values()),
                "retained": sorted(passed & baseline),
                "recovered": sorted(passed - baseline),
            }
            if policy.startswith("prefix_"):
                summary[policy]["missing"] = [
                    i for i, row in run.items() if not row["predictions"][policy]
                ]
        outcome = {
            **summary,
            "tasks": len(run),
            "ranked": ranked,
            "oracle_direct_or_submitted": sum(
                any(score(i, r["predictions"][k])[0] for k in ("submitted", "direct"))
                for i, r in run.items()
            ),
        }
        if ranked:
            outcome["oracle_ranked_only"] = sum(
                any(score(i, x["answer"])[0] for x in v["ranking"])
                for i, v in variants[name].items()
            )
            outcome["oracle_ranked_or_direct"] = sum(
                i in baseline or any(score(i, x["answer"])[0] for x in v["ranking"])
                for i, v in variants[name].items()
            )
        results[name] = outcome
        print(
            name,
            len(run),
            {k: v["n"] for k, v in summary.items() if not k.startswith("reserve_")},
        )
    return results


def main():
    direct, archive, variants, names = load()
    preds = predictions(direct, archive, variants)
    frozen = HERE / "predictions.json"
    frozen.write_text(
        json.dumps(preds, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    summary = evaluate(preds, direct, variants, names)
    output = {
        "predictions_sha256": digest(frozen),
        "variants": {k: p.name for k, p in names.items()},
        "results": summary,
        "latest_cost": read(NEW / "search-summary.json")["known_rub"],
        "direct_increment_proxy": sum(v["cost"][0] for v in direct.values()),
        "direct_increment_unknown": sum(v["cost"][1] for v in direct.values()),
    }
    (HERE / "results.json").write_text(
        json.dumps(output, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
