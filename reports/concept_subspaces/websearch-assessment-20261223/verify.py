"""Independent, label-free reconstruction, followed by scoring.

The two historical readers were chosen retrospectively. This script uses no
result files for predictions. It cannot authorize or launch a paid experiment.
"""

import json
from hashlib import sha256

from decisions import aggregate
from inputs import AB, HERE, OLDER, PREFIX, RUNS, lines, norm, read, runner, task, write
from spans import apply

from experiments.concept_subspaces.websearch_replay import snapshot_hash

PRIMARY = RUNS / (PREFIX + "20261222-095655-semantic-jev")


def proposal(root, i, limit):
    folder = task(root, i)
    state = read(folder / "step-0.json")
    if root == AB:
        move = next(m for m in state["history"] if m.get("review"))
        answer = move["review"]["answer"]
        action = move["step"]
    else:
        action = len(state["history"])
        if action > limit or not state["answer"]:
            return None
        answer = state["answer"]
    call = next(
        c
        for c in lines(folder / "author_calls.jsonl")
        if json.loads(c["messages"][-1]["content"])["remaining_steps"] == 31 - action
    )
    menu = json.loads(call["messages"][-1]["content"])
    raw = json.loads(call["response"])
    assert norm(raw["value"]) == norm(answer) and raw["choice"].startswith("finish")
    archived = read(folder / "archive.json")["docs"]
    passages = menu["passages"]
    eligible = set()
    if root != AB:
        for c in state["citations"]:
            if c["docid"] not in archived and set(norm(answer).split()) <= set(
                norm(c["quote"]).split()
            ):
                eligible.add(c["docid"])
    query = read(folder / "snapshot.json")["query"]
    assert menu["current_question"] == query
    span = apply(query, answer, passages)
    return {
        "raw": answer,
        "adjusted": span["selected"],
        "new_sources": sorted(eligible),
        "spans": span["alternatives"],
        "step": action,
    }


def reconstruct():
    base, alt, v2 = [read(r / "manifest.json") for r in [PRIMARY, OLDER, AB]]
    ids = sorted(base["task_ids"])
    assert len(set(ids)) == len(ids) == 11
    for field in (
        "task_ids",
        "seed",
        "route",
        "model",
        "jev_model",
        "max_steps",
        "search",
        "memory_tokens",
        "embedding_model",
        "dataset_sha256",
        "search_env_sha256",
        "temperature",
        "actor_output_limit",
    ):
        assert base[field] == alt[field] == v2[field]
    for field in ("replay_from", "archive_sha256", "snapshot_sha256"):
        assert base[field] == alt[field] and base[field] != v2[field]
    results = {}
    for i in ids:
        for root, manifest in [(PRIMARY, base), (OLDER, alt), (AB, v2)]:
            for field in ("archive", "snapshot"):
                item = read(task(root, i) / (field + ".json"))
                assert snapshot_hash(item) == manifest[field + "_sha256"][str(i)]
        a = proposal(PRIMARY, i, 30)
        b = proposal(OLDER, i, 30 - a["step"])
        choose = b is not None and len(b["new_sources"]) > len(a["new_sources"])
        c = proposal(AB, i, 30)
        results[i] = {
            "primary": a,
            "alternative": b,
            "chosen": "alternative" if choose else "primary",
            "old_prediction": (b if choose else a)["adjusted"],
            "matrix_prefix": c,
        }
    return results


def main():
    predictions = reconstruct()
    digest = sha256(
        json.dumps(predictions, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    print("Predictions before scoring", digest, flush=True)
    mod = runner.load_source()
    refs = {
        row["id"]: row["answers"][-1]
        for row in runner.dataset()
        if row["id"] in predictions
    }
    historical = aggregate(
        mod, refs, {i: x["old_prediction"] for i, x in predictions.items()}
    )
    current = aggregate(
        mod, refs, {i: x["matrix_prefix"]["adjusted"] for i, x in predictions.items()}
    )
    print("Older pair", historical, "v2 prefix with span test", current)
    assert historical == read(HERE / "stress.json")["older"]["ablations"]["both"]
    assert current == read(HERE / "spans.json")[AB.name[len(PREFIX) :]]["new"]
    write(
        HERE / "verified.json",
        {
            "sha256": digest,
            "older": historical,
            "v2_prefix": current,
            "rows": predictions,
        },
    )


if __name__ == "__main__":
    main()
