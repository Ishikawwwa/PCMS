"""Offline selection audit. No model calls or writes to the original trials."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.concept_subspaces import run_matrix as rm  # noqa: E402
from experiments.concept_subspaces.corroborated_answers import normalize  # noqa: E402
from experiments.concept_subspaces.websearch_actor import score  # noqa: E402

RUN = ROOT / "runs" / "concept-subspaces-lab-websearch-20261224-110031-constraint-pairs"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def decide(rows, submitted, metric):
    """Both alternatives start at the actual decision. Keep it on a tie."""
    if submitted is None:
        return None

    def strength(row):
        if metric == "value":
            return row["support"]["value"]
        return len(set(row["supported_conditions"]))

    eligible = [
        i for i, row in enumerate(rows)
        if row["grounded"] and not row["conflicts"]
        and (row.get("value_check") or {}).get("verdict") != "contradicted"
    ]
    if not eligible:
        return submitted
    peak = max(strength(rows[i]) for i in eligible)
    if peak <= strength(rows[submitted]) or (metric == "clues" and peak < 2):
        return submitted
    leaders = {}
    for i in eligible:
        if strength(rows[i]) == peak:
            leaders.setdefault(normalize(rows[i]["answer"]), i)
    if len(leaders) != 1 or normalize(rows[submitted]["answer"]) in leaders:
        return submitted
    return next(iter(leaders.values()))


def decisions(run, ids):
    output = []
    for i in ids:
        folder = run / f"task-{i}"
        if not (folder / "results.json").exists():
            continue
        state = read(folder / "step-0.json")
        rows = state.get("challenge", {}).get("ranking", [])
        if not rows:
            continue
        winner = state["history"][-1].get("review", {}).get("winner")
        assert winner is None or rows[winner]["answer"] == state["answer"]
        choices = {"submitted": winner, "clues": decide(rows, winner, "clues")}
        if all("value" in x["support"] for x in rows):
            choices["value"] = decide(rows, winner, "value")
        output.append({
            "task": i,
            "answers": {
                k: rows[j]["answer"] if j is not None else state["answer"]
                for k, j in choices.items()
            },
            "choices": choices,
            "candidates": [
                dict(answer=x["answer"], origin=x["origin"], citations=x["passages"],
                     value=x["support"].get("value"), supported=x["supported_conditions"],
                     conflicts=x["conflicts"], grounded=x["grounded"],
                     value_check=x.get("value_check")) for x in rows
            ],
        })
    return output


def main():
    m = read(RUN / "manifest.json")
    ids = m["screen_ids"]
    assert not set(ids).intersection(m["retention_ids"])
    results = {}
    for run in sorted(RUN.parent.glob("concept-subspaces-lab-websearch-*")):
        path = run / "manifest.json"
        if not path.exists() or run.name > RUN.name:
            continue
        other = read(path)
        if other.get("replay_from") != m["replay_from"]:
            continue
        if run != RUN and other.get("status") != "complete":
            continue
        records = decisions(run, ids)
        if records:
            results[run.name] = records

    # Finalize the choices before loading references. Keep diagnostics outside the lab.
    scorer = rm.runner.load_source()
    reference = {
        x["id"]: x["answers"][-1]
        for x in rm.runner.cohort(rm.runner.dataset(), ids)
    }
    for name, records in results.items():
        for item in records:
            i = item["task"]
            item["passes"] = {
                k: score(scorer, dict(answer=a, citations=[], history=[]), reference[i])["passed"]
                for k, a in item["answers"].items()
            }
            logged = read(RUN.parent / name / f"task-{i}" / "results.json")
            assert logged[0]["passed"] == item["passes"]["submitted"]
        print(name, len(records), {
            k: [x["task"] for x in records if x["passes"][k]]
            for k in ("submitted", "value", "clues") if all(k in x["passes"] for x in records)
        })
    if m["status"] == "complete":
        assert len(results[RUN.name]) == len(ids)
        receipt = read(RUN / "entity-screen.json")
        assert [x["task"] for x in results[RUN.name] if x["passes"]["submitted"]] == receipt["recovered"]
        (HERE / "selection.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
