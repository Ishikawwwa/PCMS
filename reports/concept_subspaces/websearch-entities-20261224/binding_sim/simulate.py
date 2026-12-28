"""Re-score proposed changes to seven saved, isolated v2 trajectories. No APIs."""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.concept_subspaces import evidence_challenge as ec
from experiments.concept_subspaces import run_matrix as rm
from experiments.concept_subspaces.websearch_actor import passages, score

RUN = ROOT / "runs" / "concept-subspaces-lab-websearch-20261224-085622-entities"


def read(path):
    return json.loads(path.read_bytes())


def save(name, value):
    (HERE / name).write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def norm(value):
    return " ".join(re.findall(r"\w+", value.casefold()))


def case(folder):
    snap = read(folder / "snapshot.json")
    archive = read(folder / "archive.json")
    s = read(folder / "step-0.json")
    assert snap["context"] == s["prior"] and len(s["history"]) <= 30
    records = {
        p: {"docid": x["docid"], "quote": x["text"]}
        for p, x in archive["entries"].items()
        if x["kind"] == "source"
    }
    for doc, text in s["docs"].items():
        records.update(passages(doc, text))
    t = s.get("challenge", {})
    candidates = t.get("ranking", [])
    current = s["history"][-1].get("review", {}).get("winner")
    if current is not None:
        assert candidates[current]["answer"] == s["answer"]
    return {
        "question": snap["query"],
        "field": t.get("request", {}).get("field", ""),
        "selected": s["answer"],
        "citations": s["citations"],
        "current": current,
        "candidates": candidates,
        "records": records,
    }


def alternate_literal(c, field=False, omit=None, question=None):
    request = (
        question if question is not None else (c["field"] if field else c["question"])
    )
    menu = {
        str(i): p["quote"] for i, p in enumerate(c["citations"]) if p["docid"] != omit
    }
    roles = ec.roles(request, c["selected"], menu)
    alternatives = list(dict.fromkeys(x["value"] for x in roles.values()))
    return alternatives[0] if len(alternatives) == 1 else c["selected"]


def select(c, *, agreed=False, min_clues=2, omit=None, threshold=None):
    # Preserves the recorded action if the diagnostic has no unambiguous alternative.
    original = c["selected"]
    entries = c["candidates"]

    def support(entry):
        if threshold is None:
            return len(set(entry["supported_conditions"]))
        return sum(
            k.startswith("condition")
            and v >= threshold
            and entry["conflict"][k] < threshold
            for k, v in entry["support"].items()
        )

    floor = support(entries[c["current"]]) if c["current"] is not None else 0
    alternatives = {}
    for entry in entries:
        if (
            not entry["grounded"]
            or entry["conflicts"]
            or entry.get("value_check", {}).get("verdict") == "contradicted"
        ):
            continue
        n = support(entry)
        if n < min_clues or n <= floor:
            continue
        bydoc = defaultdict(list)
        for ref in entry["passages"]:
            row = c["records"][ref]
            bydoc[row["docid"]].append(row["quote"])
        if omit in bydoc or len(bydoc) < 2:
            continue
        value = set(norm(entry["answer"]).split())
        if not value:
            continue
        if (
            agreed
            and sum(
                value <= set(norm(" ".join(parts)).split()) for parts in bydoc.values()
            )
            < 2
        ):
            continue
        k = norm(entry["answer"])
        if k not in alternatives or n > alternatives[k][0]:
            alternatives[k] = (n, entry["answer"])
    if alternatives:
        peak = max(n for n, v in alternatives.values())
        winners = [v for n, v in alternatives.values() if n == peak]
        if len(winners) == 1:
            return winners[0]
    return original


def combine(c, *, omit=None, **options):
    candidate = select(c, omit=omit, **options)
    if norm(candidate) != norm(c["selected"]):
        return candidate
    return alternate_literal(c, field=True, omit=omit)


def predict():
    current = read(RUN / "manifest.json")
    ids = sorted(current["screen_ids"])
    outputs = {}
    keys = [
        "model",
        "route",
        "jev_model",
        "embedding_model",
        "memory_tokens",
        "temperature",
        "max_steps",
        "index_sha256",
        "seed",
        "dataset_sha256",
    ]
    for path in sorted(
        RUN.parent.glob("concept-subspaces-lab-websearch-*/manifest.json")
    ):
        m = read(path)
        if m["status"] != "complete" or m.get("replay_from") != current["replay_from"]:
            continue
        assert all(m[key] == current[key] for key in keys)
        batch = {}
        for i in ids:
            folder = path.parent / f"task-{i}"
            for name in ("archive.json", "snapshot.json", "indexed-recall.json"):
                assert (folder / name).read_bytes() == (
                    RUN / folder.name / name
                ).read_bytes()
            batch[i] = case(folder)
        results = {}
        for i, c in batch.items():
            docs = {q["docid"] for q in c["citations"]}
            docs.update(
                c["records"][p]["docid"] for q in c["candidates"] for p in q["passages"]
            )
            options = {
                "recorded": c["selected"],
                "literal": alternate_literal(c),
                "field_only": alternate_literal(c, field=True),
                "cross_document": select(c),
                "two_literal_sources": select(c, agreed=True),
                "combined": combine(c),
                "combined_strict": combine(c, agreed=True),
                "three_clues": combine(c, min_clues=3),
                **{
                    f"support_{t}": combine(c, threshold=t)
                    for t in (0.5, 0.6, 0.7, 0.8)
                },
            }
            results[i] = {
                "answers": options,
                "has_ranking": bool(c["candidates"]),
                "has_field": bool(c["field"]),
                "remove_document": {doc: combine(c, omit=doc) for doc in sorted(docs)},
                "unrelated_fields_trigger": sum(
                    alternate_literal(c, question=other["field"]) != c["selected"]
                    for j, other in batch.items()
                    if j != i and other["field"]
                ),
            }
        outputs[path.parent.name] = results
    save("predictions.json", outputs)


def evaluate():
    # Read the released labels only after all counterfactual answers are written.
    outputs = read(HERE / "predictions.json")
    ids = set(read(RUN / "manifest.json")["screen_ids"])
    refs = {
        row["id"]: row["answers"][-1] for row in rm.runner.dataset() if row["id"] in ids
    }
    judge = rm.runner.load_source()
    summary = {}
    for name, batch in outputs.items():
        passes = defaultdict(list)
        exact = defaultdict(list)
        retained = {}
        for key, row in batch.items():
            i = int(key)

            def grade(value, ref=refs[i]):
                return score(
                    judge, {"answer": value, "history": [], "citations": []}, ref
                )

            for strategy, value in row["answers"].items():
                outcome = grade(value)
                passes[strategy].extend([i] if outcome["passed"] else [])
                exact[strategy].extend([i] if outcome["exact"] else [])
            retained[key] = [
                sum(grade(x)["passed"] for x in row["remove_document"].values()),
                len(row["remove_document"]),
            ]
        summary[name] = {
            "passes": dict(passes),
            "exact": dict(exact),
            "survival": retained,
            "wrong_field_replacements": sum(
                row["unrelated_fields_trigger"] for row in batch.values()
            ),
        }
        print(
            name.split("-")[-1],
            dict(passes),
            retained,
            summary[name]["wrong_field_replacements"],
        )
    save("results.json", summary)


if __name__ == "__main__":
    predict()
    evaluate()
