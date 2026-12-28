"""Supplementary post-score sensitivity audit. The original decision rule is unchanged."""
import json
from hashlib import sha256

from evaluate import SEAL
from replay import HERE, RUNS, load, save, select


def available_predictions():
    source = HERE / "predictions.json"
    assert sha256(source.read_bytes()).hexdigest() == SEAL
    for run, cases in load(source)["cases_by_run"].items():
        for case, record in cases.items():
            if record["available"]:
                yield run, case, record


def drop_documents(folder, record):
    ranking = load(folder / "step-0.json")["challenge"]["ranking"]
    docs = [{pid.split(":")[0] for pid in r["passages"]} for r in ranking]
    assert len(docs) == len(record["rows"])
    choices = {}
    for doc in sorted(set().union(*docs)):
        kept = [r for r in record["rows"] if doc not in docs[r["rank"]]]
        choices[doc] = select(kept, record["original"])["rank"]
    return choices


def resolved_local(folder, record):
    """Match saved legacy disambiguation calls. Never treat literal enumeration as approval."""
    local = record["local"]
    outcomes = {}
    if not any(item["legacy"] for item in local):
        return outcomes
    for line in (folder / "timeline.jsonl").read_bytes().splitlines():
        evt = json.loads(line)
        if evt["title"] != "Source interpretations":
            continue
        data = evt["data"]
        verdict = data["resolution"] or {}
        for key, option in data["options"].items():
            for i, reading in enumerate(local):
                if (reading["source"] == data["source"] and reading["value"] == option["value"]
                        and reading["role"] == option["role"]):
                    outcomes[i] = ("selected" if key == verdict.get("choice") else
                                   "incompatible" if key in verdict.get("incompatible", []) else
                                   "unresolved")
    assert len(local) == len(outcomes)
    return outcomes


def main():
    blind = {}
    for run, t, record in available_predictions():
        folder = RUNS / run / f"task-{t}"
        blind.setdefault(run, {})[t] = dict(
            dropped=drop_documents(folder, record),
            baseline=record["outputs"]["primary"]["rank"],
            resolution=resolved_local(folder, record),
        )
    evaluation = load(HERE / "evaluation.json")
    assert evaluation["predictions_sha256"] == SEAL
    for run, tasks in blind.items():
        stats = {"deletions": 0, "selection_changed": 0, "gains": 0, "losses": 0}
        for t, rec in tasks.items():
            scored = evaluation["cases_by_run"][run][t]
            accepted = scored["passed"]["ranking"]
            rec["accepted_legacy_readings"] = {
                i: rec["resolution"][i] for i in scored["passed"]["literal_local"]
                if i in rec["resolution"]
            }
            stats["deletions"] += len(rec["dropped"])
            for index in rec["dropped"].values():
                stats["selection_changed"] += index != rec["baseline"]
                stats["gains"] += index in accepted and rec["baseline"] not in accepted
                stats["losses"] += index not in accepted and rec["baseline"] in accepted
        print(run[32:], stats)
        tasks["_summary"] = stats
    save(HERE / "stress.json", blind)


if __name__ == "__main__":
    main()
