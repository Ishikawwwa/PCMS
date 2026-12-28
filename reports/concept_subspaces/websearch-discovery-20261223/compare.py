"""Offline analysis of finished predictions. Requires audit.json and the local runs."""

import json
import re
from collections import Counter

from audit import (
    CONTROL,
    HERE,
    PREV,
    ROOT,
    TRIAL,
    ed,
    ia,
    read_json,
    records,
    require,
    rm,
    score,
)

ARMS = {
    "v2": CONTROL,
    "AB": ROOT / "runs/concept-subspaces-lab-websearch-20261223-120210-matrix-ab",
    "ABC": ROOT / "runs/concept-subspaces-lab-websearch-20261223-133635-challenge",
    "independent": PREV,
    "discovery": TRIAL,
}


def final(folder, i):
    task = folder / f"task-{i}"
    step = max(task.glob("step-*.json"), key=lambda f: int(f.stem.split("-")[-1]))
    return read_json(step)


def predictions(scorer, states):
    """Apply both post-hoc diagnostics without access to the labels or task ID."""
    outputs = {k: v["answer"] for k, v in states.items()}
    normalized = {
        k: scorer.normalize_answer(scorer.extract_exact_answer(v))
        for k, v in outputs.items()
        if v.strip()
    }
    counts = Counter(v for v in normalized.values() if v)
    if counts:
        # Python retains insertion order. Prefer v2, then earlier trials for ties.
        top = counts.most_common(1)[0][0]
        plurality = next(k for k, v in normalized.items() if v == top)
    else:
        plurality = "v2"
    review = states["discovery"]["history"][-1]["review"]
    keep = (
        "discovery"
        if review["selected"] == "independent"
        and review["reason"] == "strongest verified answer"
        else "v2"
    )
    return outputs, {"plurality": plurality, "verified_else_v2": keep}


def literal_mentions(i, state, scorer, reference):
    """Post-score text diagnostic only. This never contributes to a prediction."""
    folder = TRIAL / f"task-{i}"
    archive = read_json(folder / "archive.json")

    def normalized(text):
        return " ".join(re.findall(r"\w+", ed.canonical(text).replace("&", " and ")))

    alternatives = [
        normalized(a)
        for a in scorer._split_gold_alternatives(scorer.extract_exact_answer(reference))
    ]

    def contains(text):
        body = " " + normalized(text) + " "
        return any(a and " " + a + " " in body for a in alternatives)

    def reader_hits():
        for e in records(folder / "matrix-review/author_calls.jsonl"):
            if e["messages"][0]["content"].startswith(ia.READ):
                passages = json.loads(e["messages"][-1]["content"])["passages"]
                yield contains(json.dumps(passages, ensure_ascii=False))

    return {
        "past_documents": [k for k, v in archive["docs"].items() if contains(v)],
        "past_notes_or_decisions": [
            k
            for k, v in archive["entries"].items()
            if v["kind"] in {"note", "decision"} and contains(v.get("text", ""))
        ],
        "final_documents": [k for k, v in state["docs"].items() if contains(v)],
        "reader_calls_with_mention": sum(reader_hits()),
        "rejected_actions": sum(bool(x.get("error")) for x in state["history"]),
    }


def main():
    audit = read_json(HERE / "audit.json")
    manifest = read_json(TRIAL / "manifest.json")
    scorer = rm.runner.load_source()
    cases = rm.runner.cohort(rm.runner.dataset(), manifest["task_ids"])
    shared = (
        "model",
        "route",
        "memory_tokens",
        "max_steps",
        "embedding_model",
        "jev_model",
        "seed",
        "temperature",
        "dataset_sha256",
        "search_env_sha256",
        "index_sha256",
        "task_ids",
    )
    frozen = (
        "snapshot_sha256",
        "archive_sha256",
        "indexed_recall_sha256",
        "replay_from",
    )
    table = {}
    for mode, directory in ARMS.items():
        m = read_json(directory / "manifest.json")
        p = read_json(directory / "progress.json")
        require(
            m["status"] == "complete" and p["tasks"] == len(cases), "Incomplete arm"
        )
        require(all(m[k] == manifest[k] for k in shared), "Changed protocol inputs")
        if mode != "v2":
            require(all(m[k] == manifest[k] for k in frozen), "Changed frozen inputs")
            gate = read_json(directory / "gate.json")
            require(
                gate["inputs_sha256"] == audit["gate"]["inputs_sha256"],
                "Gate input mismatch",
            )
        table[mode] = {
            "run": directory.name,
            **{
                k: p[k]
                for k in (
                    "elapsed",
                    "known_rub",
                    "unpriced",
                    "requests",
                    "actions",
                    "timeouts",
                    "questions",
                )
            },
        }
    rows = []
    for case in sorted(cases, key=lambda x: x["id"]):
        i = case["id"]
        states = {k: final(d, i) for k, d in ARMS.items()}
        for filename in ("snapshot.json", "archive.json"):
            first = read_json(TRIAL / f"task-{i}" / filename)
            for other in list(ARMS.values())[1:]:
                require(
                    read_json(other / f"task-{i}" / filename) == first,
                    "Different archive or snapshot",
                )
        answers, choices = predictions(scorer, states)
        reference = case["answers"][-1]
        # Match only after both policies have selected an answer.
        results = {k: score(scorer, v, reference) for k, v in states.items()}
        rows.append(
            {
                "id": i,
                "answers": answers,
                "policies": choices,
                "pass": [k for k, s in results.items() if s["passed"]],
                "exact": [k for k, s in results.items() if s["exact"]],
                "target": scorer.extract_exact_answer(reference),
                "post_score_text_check": literal_mentions(
                    i, states["discovery"], scorer, reference
                ),
            }
        )
    for k, d in ARMS.items():
        t = table[k]
        for key in ("pass", "exact"):
            t[key] = [x["id"] for x in rows if k in x[key]]
        if k != "v2":
            saved = read_json(d / "gate.json")
            require(
                sorted(saved["passed"]) == t["pass"]
                and sorted(saved["exact"]) == t["exact"],
                "Scorer mismatch",
            )
        else:
            require(
                t["pass"] == sorted(audit["gate"]["baseline_passes"]),
                "Control mismatch",
            )
    diagnostics = {
        rule: [x["id"] for x in rows if x["policies"][rule] in x["pass"]]
        for rule in rows[0]["policies"]
    }
    union = [x["id"] for x in rows if x["pass"]]
    obj = {
        "arms": table,
        "post_hoc": diagnostics,
        "union_with_labels_only": union,
        "details": rows,
    }
    (HERE / "comparison.json").write_text(
        json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print({k: v["pass"] for k, v in table.items()})
    print(diagnostics, "coverage", union)


if __name__ == "__main__":
    main()
