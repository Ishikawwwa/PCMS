"""Offline selection only. Predictions are sealed on disk before scoring."""
import json
import sys
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
sys.dont_write_bytecode = True

from experiments.concept_subspaces.candidate_matrix import contains
from experiments.concept_subspaces.evidence_challenge import norm
from experiments.concept_subspaces.websearch_actor import passages

RUNS = ROOT / "runs"
SCREEN = RUNS / "concept-subspaces-lab-websearch-20261224-085622-entities"
MODES = {
    "primary": {},
    "threshold_50": {"threshold": .50},
    "threshold_70": {"threshold": .70},
    "zero_clues": {"floor": 0},
    "two_clues": {"floor": 2},
    "ignore_role": {"role": "off"},
    "role_gate": {"role": "gate"},
}
STOP = set("a an and are as at be by for from in is it its of on or that the this to was were what which who with".split())


def load(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.write_bytes((json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode())


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def readings(folder, quotes):
    """Literal local outputs for coverage. A reader's suggestion is not verification."""
    seen = []
    for line in (folder / "timeline.jsonl").read_bytes().splitlines():
        evt = json.loads(line)
        title = evt.get("title")
        if title not in ("Independent interpretations", "Source interpretations"):
            continue
        data = evt["data"]
        pid = data["source"]
        quote = quotes[pid]
        assert quote == data.get("passage", quote)
        for option in data.get("readings", data.get("options", {}).values()):
            owner = option.get("owner", "")
            assert contains(quote, option["value"]) and (not owner or contains(quote, owner))
            seen.append(dict(source=pid, owner=owner, value=option["value"],
                             role=option["role"], legacy=title == "Source interpretations"))
    return seen


def features(rank, row, field, local, quotes):
    check = row.get("value_check", {})
    ids = check.get("sources", row["values"])
    assert set(ids) <= set(row["values"]) <= set(row["passages"]) <= set(quotes)
    answer = norm(row["answer"])
    tokens = set(norm(" ".join(quotes[k] for k in ids)).split())
    grounded = bool(answer) and set(answer.split()) <= tokens
    assert grounded == row["grounded"]
    matching = []
    for item in local:
        if item["source"] not in ids or norm(item["value"]) != answer:
            continue
        if item["legacy"]:
            if row.get("role_source") != item["source"]:
                continue
        elif item["owner"]:
            if norm(item["owner"]) != norm(row["subject"]):
                continue
        elif row.get("role") != item["role"]:
            continue
        matching.append(item["role"])
    labels = sorted(set(matching))
    if row.get("role") and grounded:
        assert row["role"] in labels
    words = set(norm(field).split()) - STOP
    overlap = max((len(words & set(norm(x).split())) for x in labels), default=0)
    return dict(rank=rank, subject=row["subject"], answer=row["answer"], origin=row["origin"],
                ids=ids, grounded=grounded, verdict=check.get("verdict", "numeric"),
                roles=labels, overlap=overlap, support=row["support"], conflict=row["conflict"])


def field_supported(r, threshold):
    # Numeric-only runs predate separate local field judgments.
    if r["verdict"] == "numeric":
        return r["support"]["value"] >= threshold and r["conflict"]["value"] < threshold
    return r["verdict"] == "supported"


def select(rows, original, threshold=.60, floor=1, role="tie"):
    feasible = {}
    for r in rows:
        if not r["grounded"] or not field_supported(r, threshold):
            continue
        if any(v >= threshold for v in r["conflict"].values()):
            continue
        n = sum(v >= threshold for k, v in r["support"].items() if k != "value")
        if n < floor:
            continue
        if role == "gate" and r["roles"] and not r["overlap"]:
            continue
        feasible[r["rank"]] = (n, r["overlap"] if role != "off" else 0)
    eligible = sorted(feasible)
    if not eligible:
        return dict(rank=None, eligible=[], reason="no eligible proposal")
    best = max(feasible.values())
    top = [r for r in rows if feasible.get(r["rank"]) == best]
    if any(r["rank"] == original for r in top):
        return dict(rank=original, eligible=eligible, reason="eligible incumbent leads or ties")
    if len({norm(r["answer"]) for r in top}) > 1:
        return dict(rank=None, eligible=eligible, reason="unresolved tie")
    pick = min(top, key=lambda x: (x["answer"], x["subject"], x["rank"]))
    return dict(rank=pick["rank"], eligible=eligible, reason="unique leading value")


def replay_case(folder, frozen):
    archive = frozen["archive"]
    state = load(folder / "step-0.json")
    assert state["prior"] == frozen["snapshot"]["context"]
    challenge = state.get("challenge", {})
    ranking = challenge.get("ranking")
    result = dict(saved=state["answer"], available=ranking is not None)
    if ranking is None:
        return result
    quotes = {pid: entry["text"] for pid, entry in archive["entries"].items()
              if entry["kind"] == "source"}
    for doc, body in state["docs"].items():
        quotes.update({pid: item["quote"] for pid, item in passages(doc, body).items()})
    local = readings(folder, quotes)
    field = challenge["request"]["field"]
    rows = [features(i, row, field, local, quotes) for i, row in enumerate(ranking)]
    original = state["history"][-1]["review"]["winner"]
    assert original is None or rows[original]["answer"] == state["answer"]
    outputs = {}
    for name, cfg in MODES.items():
        outcome = select(rows, original, **cfg)
        assert outcome == select(rows[::-1], original, **cfg)
        assert outcome == select(rows + rows, original, **cfg)
        outputs[name] = outcome
    return dict(**result, original=original, field=field, local=local, rows=rows, outputs=outputs)


def predict():
    manifest = load(SCREEN / "manifest.json")
    assert len(set(manifest["screen_ids"])) == 7
    baseline = manifest["replay_from"]
    report = {}
    for file in sorted(RUNS.glob("*websearch*/manifest.json")):
        m = load(file)
        if m["status"] != "complete" or m.get("replay_from") != baseline:
            continue
        for key in ("dataset_sha256", "search_env_sha256", "index_sha256", "author_commit"):
            assert m[key] == manifest[key]
        cases = {}
        for case in manifest["screen_ids"]:
            folder = file.parent / f"task-{case}"
            inputs = {}
            for leaf in ("archive", "snapshot", "indexed-recall"):
                inputs[leaf] = load(folder / (leaf + ".json"))
                key = leaf.replace("-", "_") + "_sha256"
                assert digest(inputs[leaf]) == manifest[key][str(case)] == m[key][str(case)]
            cases[str(case)] = replay_case(folder, inputs)
        report[file.parent.name] = cases
    assert SCREEN.name in report
    return dict(replay_from=baseline, cases_by_run=report)


if __name__ == "__main__":
    path = HERE / "predictions.json"
    save(path, predict())
    print("Predictions", sha256(path.read_bytes()).hexdigest())
