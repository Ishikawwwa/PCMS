import json

import pytest

from .indexed_recall import pack, retrieve
from .semantic_discovery import BATCH, DISCOVER
from .subspace_index import SubspaceIndex


def plan(*conditions, owner=None):
    return {
        "target": owner or "module",
        "owner": owner,
        "conditions": {c: [] for c in conditions},
    }


def oracle(query, scope, items, *, question):
    # Synthetic relevance for testing selection and packing, never used in a run.
    if question == DISCOVER:
        if not query.startswith("{"):
            return {k: float("common" in text) for k, text in items.items()}
        goal = json.loads(query)
    else:
        goal = json.loads(scope)
    return {k: 0.9 if goal["requirement"] in v else 0.02 for k, v in items.items()}


def test_rare_witness_below_global_cutoff_enters_initial_prompt():
    idx = SubspaceIndex()
    for i in range(BATCH):
        idx.write(str(i), "common blue", ["A"], subject="A")
    idx.write("Z", "compact", ["A"], subject="A")
    idx.write("X", "blue", ["B"], subject="B")
    group = plan("blue", "compact")
    query = "Find a blue compact module"
    old = retrieve(idx, query, [group], oracle)
    assert ["Z"] not in old["order"]
    calls = []
    progress = []

    def judge(q, c, items, *, question):
        if question == DISCOVER:
            assert len(items) <= BATCH
            calls.append((json.loads(q), set(items)))
        return oracle(q, c, items, question=question)

    result = retrieve(
        idx, query, [group], judge, independent=True,
        progress=lambda done, total: progress.append((done, total)),
    )
    assert progress[-1] == (28, 28)
    for condition in group["conditions"]:
        focus = {"target": "module", "owner": None, "requirement": condition}
        scanned = [k for fields, keys in calls if fields == focus for k in keys]
        assert sorted(scanned) == sorted(idx.text)
    report = result["groups"][0]
    assert report["verified"]["intersection"] == ["A"]
    assert report["constraint_rankings"]["compact"]["top"]["Z"] == 0.9
    assert report["partial_bundles"] == []
    assert result["discovery"] == {}
    sent = pack(result, str, len, 3)
    assert sent["delivered"] == [{"group": 0, "owner": "A", "ids": ["0", "Z"]}]
    assert pack(result, str, len, 1)["delivered"] == []


def test_partial_is_ranked_by_distinct_conditions_and_never_reported_complete():
    idx = SubspaceIndex()
    for key, owner, text in [
        ("a", "One", "quiet blue"), ("b", "Two", "quiet blue compact"),
        ("c", "One", "blue"), ("d", "Three", "shielded"),
    ]:
        idx.write(key, text, [owner], subject=owner)
    group = plan("blue", "quiet", "compact", "shielded")
    view = retrieve(idx, "request", [group], oracle, independent=True)
    partial = view["groups"][0]["partial_bundles"]
    assert [b["owner"] for b in partial] == ["Two", "One"]
    assert partial[0]["missing"] == ["shielded"]
    assert view["order"][0] == ["b"]
    assert pack(view, str, len, 20)["delivered"] == []


def test_unowned_mentions_and_other_owners_cannot_fill_identity_gaps():
    idx = SubspaceIndex()
    idx.write("1", "blue", ["One"], subject="One")
    idx.write("2", "compact", ["Two"], subject="Two")
    idx.write("3", "compact", ["One"])
    group = plan("blue", "compact", owner="One")
    result = retrieve(idx, "request", [group], oracle, independent=True)
    report = result["groups"][0]
    assert not report["bundles"]
    assert report["passage_scores"]["compact"] == {"3": 0.9}
    assert report["verified"]["union"] == ["One"]
    unresolved = {**plan("blue"), "unresolved_route": ["Unknown label"]}
    view = retrieve(idx, "blue", [unresolved], oracle, independent=True)
    assert not view["groups"][0]["verified"]["union"]


def test_incomplete_judgments_do_not_shrink_the_candidate_pool():
    idx = SubspaceIndex()
    idx.write("1", "blue")
    with pytest.raises(ValueError, match="Incomplete Jev"):
        retrieve(idx, "blue", [plan("blue")], lambda *a, **kw: {}, independent=True)
