"""Seven already-scored misses only. Read saved data, enumerate sensitivity cases."""

import ast
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RUNS = ROOT / "runs"
PREFIX = "concept-subspaces-lab-websearch-"
BASE = PREFIX + "20261222-162203-incremental-v2"
LAST = PREFIX + "20261224-085622-entities"
IDS = (19, 20, 22, 24, 26, 27, 28)
LOCAL = ("independent", "discovery", "roles")
RANKED = (*LOCAL, "adaptive", "entities")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scoring_functions(expected):
    # Load just the four scoring functions. Do not initialize any search engine.
    path = ROOT / "external/MAGE/benchmark/websearch/search_env.py"
    pinned = "4cabec57462cf1f847f4b3c17aa20f45714609c074b1ef4985e5afc03b582f62"
    if not digest(path) == expected == pinned:
        raise ValueError("Unexpected scorer revision")
    names = {
        "normalize_answer",
        "_split_gold_alternatives",
        "answer_matches",
        "extract_exact_answer",
    }
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [
        f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in names
    ]
    assert len(tree.body) == len(names)
    env = {"re": re}
    exec(compile(tree, str(path), "exec"), env)  # noqa: S102 - pinned scorer functions only
    return env


def prompt_hits(path, hit):
    count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        payload = json.loads(line)["messages"][-1]["content"]
        count += bool(hit(payload))
    return count


def trace(folder, reference, env):
    state = read(folder / "step-0.json")
    (result,) = read(folder / "results.json")
    assert result["answer"] == state["answer"]
    normalize = env["normalize_answer"]
    extract = env["extract_exact_answer"]
    alts = [normalize(x) for x in env["_split_gold_alternatives"](reference)]

    def passed(answer):
        prediction = extract(answer)
        return bool(prediction and env["answer_matches"](prediction, reference))

    def exact(answer):
        return normalize(extract(answer)) in alts

    # Answer markers are retrospective availability proxies. Allow the date and
    # country of a multipart reference to be separated within one short span.
    patterns = []
    for alt in env["_split_gold_alternatives"](reference):
        parts = [re.escape(normalize(x)) for x in alt.split(",") if normalize(x)]
        patterns.append(re.compile(r"\b" + r"(?: \w+){0,18} ".join(parts) + r"\b"))

    def hit(text):
        value = normalize(text)
        return any(pattern.search(value) for pattern in patterns)

    assert result["passed"] == passed(result["answer"])
    assert result["exact"] == exact(result["answer"])
    archive = read(folder / "archive.json")["docs"]
    opened = {
        x["argument"]
        for x in state["history"]
        if x["action"] == "get_document" and not x.get("error")
    }
    sources = {**archive, **state["docs"]}
    markers = {doc for doc in sources if hit(sources[doc])}
    ranking = state.get("challenge", {}).get("ranking")
    entries = [
        {
            "index": i,
            "exact": exact(x["answer"]),
            "grade": x.get("grade"),
            "support": len(x.get("supported_conditions", [])),
            "passages": list(x.get("passages", {})),
            "origin": x.get("origin"),
        }
        for i, x in enumerate(ranking or [])
        if passed(x["answer"])
    ]
    local = [x["query"] for x in state.get("local_winners", [])]
    links = []
    previous = None
    for event in state["history"]:
        if event.get("error"):
            continue
        if event["action"] == "search":
            previous = event["argument"]
        if (
            event["action"] == "get_document"
            and previous in local
            and event["argument"] in markers
        ):
            links.append(
                {
                    "lead_rank": local.index(previous) + 1,
                    "query": previous,
                    "doc": event["argument"],
                }
            )
    return {
        "passed": result["passed"],
        "exact": result["exact"],
        "actor_inputs_with_marker": prompt_hits(folder / "author_calls.jsonl", hit),
        "reviewer_inputs_with_marker": prompt_hits(
            folder / "matrix-review" / "author_calls.jsonl", hit
        ),
        "archive_marker": sorted(markers & archive.keys()),
        "opened_marker": sorted(markers & opened),
        "local_marker": links,
        "local_queries": local,
        "ranking_n": None if ranking is None else len(ranking),
        "passing_entries": entries,
        "steps": len(state["history"]),
    }


def audit():
    latest = read(RUNS / LAST / "manifest.json")
    assert set(latest["screen_ids"]) == set(IDS)
    env = scoring_functions(latest["search_env_sha256"])
    ref = {
        x["id"]: x["reference"] for x in read(HERE.parent / "audit.json")["reviewed"]
    }
    assert set(ref) == set(IDS)
    for key in IDS:
        assert not read(RUNS / BASE / f"task-{key}" / "results.json")[-1]["passed"]
    hashes = {}
    rows = {}
    names = {}
    for run in sorted(RUNS.glob(PREFIX + "*")):
        if run.name > LAST or not (run / "manifest.json").is_file():
            continue
        manifest = read(run / "manifest.json")
        if manifest.get("replay_from") != BASE or manifest["status"] != "complete":
            continue
        for field in (
            "model",
            "max_steps",
            "memory_tokens",
            "temperature",
            "seed",
            "search_env_sha256",
            "dataset_sha256",
        ):
            assert manifest[field] == latest[field]
        name = run.name[len(PREFIX) + 16 :]
        names[name] = run.name
        rows[name] = {}
        for key in IDS:
            path = run / f"task-{key}"
            signature = [
                digest(path / f)
                for f in ("snapshot.json", "archive.json", "indexed-recall.json")
            ]
            assert hashes.setdefault(key, signature) == signature
            rows[name][key] = trace(path, ref[key], env)
    assert tuple(rows) == ("matrix-ab", "challenge", *RANKED)
    # Post hoc rank stability only. Never run or recommend a reference query.
    for key in IDS:
        witness = sorted(
            {x["query"] for row in rows.values() for x in row[key]["local_marker"]}
        )
        for row in rows.values():
            local = row[key].pop("local_queries")
            row[key]["earlier_probe_ranks"] = {
                q: local.index(q) + 1 if q in local else None for q in witness
            }
    return names, hashes, rows


def scenario(rows, pool, a, b, c, generate, dependence):
    """Preserve each entire run's proposal availability before varying conversion.

    a,b are conversion given proposal for the two local-source outcomes.
    c is target-role conversion. generate is chance of a new proposal where
    the archive contained its marker but the previous list missed it.
    """
    distribution = [0.0] * 4
    frechet_low = frechet_high = 0
    for method in pool:
        row = rows[method]
        x = a if row[22]["passing_entries"] else 0
        y = b if row[26]["passing_entries"] else 0
        z = (
            c
            if row[28]["passing_entries"]
            else c * generate * bool(row[28]["archive_marker"])
        )
        # Vary dependence between the two local conversions, keeping marginals.
        joint = {"low": max(0, x + y - 1), "neutral": x * y, "high": min(x, y)}[
            dependence
        ]
        for i, p in enumerate([1 - x - y + joint, x + y - 2 * joint, joint]):
            distribution[i] += p * (1 - z) / len(pool)
            distribution[i + 1] += p * z / len(pool)
        # Full dependence bounds allowing the third outcome to co-vary as well.
        frechet_low += max(0, x + y + z - 2) / len(pool)
        frechet_high += min(x, y, z) / len(pool)
    assert abs(sum(distribution) - 1) < 1e-10 and min(distribution) >= -1e-10
    return {
        "pmf": distribution,
        "mean": sum(i * p for i, p in enumerate(distribution)),
        "three": distribution[3],
        "full_dependence_bounds": [frechet_low, frechet_high],
        "three_with_one_extra_at_10pct": distribution[3] + 0.1 * distribution[2],
    }


def main():
    names, hashes, rows = audit()
    out = {"replay_from": BASE, "runs": names, "inputs_sha256": hashes, "records": rows}
    for name, run in rows.items():
        print(
            name,
            "passed",
            [k for k, v in run.items() if v["passed"]],
            "ranked",
            [k for k, v in run.items() if v["passing_entries"]],
            "local",
            [k for k, v in run.items() if v["local_marker"]],
        )
    for key in IDS:
        print(key, "archive, opened, prompts, proposed, selected")
        print(
            [
                "".join(
                    str(int(bool(x)))
                    for x in (
                        v["archive_marker"],
                        v["opened_marker"],
                        v["actor_inputs_with_marker"]
                        or v["reviewer_inputs_with_marker"],
                        v["passing_entries"],
                        v["passed"],
                    )
                )
                for v in (r[key] for r in rows.values())
            ]
        )
    assert {
        k for row in rows.values() for k, v in row.items() if v["passing_entries"]
    } == {22, 26, 28}
    for key in IDS:
        observed = [rows[m][key] for m in RANKED]
        out.setdefault("ranked_stages", {})[key] = {
            "marker_in_opened_or_archive": sum(
                bool(v["opened_marker"] or v["archive_marker"]) for v in observed
            ),
            "marker_in_actor_or_reviewer": sum(
                bool(v["actor_inputs_with_marker"] or v["reviewer_inputs_with_marker"])
                for v in observed
            ),
            "passing_list": sum(bool(v["passing_entries"]) for v in observed),
            "passing_submission": sum(v["passed"] for v in observed),
        }
    cases = {
        "unchanged_lists": (1 / 2, 2 / 3, 1 / 3, 0),
        "partial_repair": (1 / 2, 2 / 3, 1 / 2, 1 / 2),
        "optimistic": (0.75, 0.85, 0.75, 1.0),
        "perfect_selection": (1, 1, 1, 0),
        "perfect_plus_role_generation": (1, 1, 1, 1),
    }
    out["scenarios"] = {}
    for case, params in cases.items():
        model = {"parameters": dict(zip(("a", "b", "c", "generate"), params))}
        out["scenarios"][case] = model
        for title, pool in [("local", LOCAL), ("all_ranked", RANKED)]:
            model[title] = {
                d: scenario(rows, pool, *params, d) for d in ("low", "neutral", "high")
            }
            print(case, title, [round(v["three"], 4) for v in model[title].values()])
        model["drop_one_local"] = {
            omit: scenario(rows, [x for x in LOCAL if x != omit], *params, "neutral")
            for omit in LOCAL
        }
    (HERE / "results.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
