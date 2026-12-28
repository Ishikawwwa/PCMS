import json
from unittest.mock import Mock

import pytest

from .concept_identity import linked_catalog, resolve
from .lab_trace import atomic_json
from .websearch_memberships import get_catalog, request_plan


def call(*answers):
    return Mock(side_effect=[json.dumps(a) for a in answers])


def mentions(*names):
    spans = {f"s{i}": name for i, name in enumerate(names, 1)}
    return {
        "entities": {
            f"E{i}": {
                "mention": name,
                "at": f"s{i}",
                "spans": [f"s{i}"],
                "wanted": ["owner"] if i == len(names) else [],
            }
            for i, name in enumerate(names, 1)
        },
        "spans": spans,
    }


def test_prior_identity_uses_same_key_and_exact_passage_only():
    def journal():
        quote = "Document 9: Iris uses a controller."
        yield {
            "event": {"id": "session-1", "text": quote},
            "extraction": {
                "memories": [{"quote": quote, "concepts": ["Iris"]}],
                "aliases": [],
            },
        }
        raise AssertionError("Future access")

    entry = {
        "kind": "source",
        "docid": "9",
        "turns": [0],
        "text": "Iris uses a controller.",
    }
    archive = {
        "turns": 1,
        "entries": {
            "a": entry,
            "b": {**entry, "turns": [1]},
            "c": {**entry, "text": "Changed."},
        },
    }
    catalog = linked_catalog(journal(), archive)
    assert catalog == {"Iris": {"aliases": [], "records": {"session-1:0": ["a"]}}}
    response = call(
        {"s1": ["the controller"]},
        {"s1": ["E1", "E2"], "wanted": [{"entity": "E1", "field": "Who"}]},
        {"E1": "E1", "E2": "E2"},
    )
    # Even though the model omitted it, Iris is recovered from the request.
    result = request_plan("Who owns Iris and the controller?", catalog, response)
    assert result["entities"]["Iris"]["source_ids"] == ["a"]
    assert result["entities"]["@E2"]["existing_key"] is None


def test_repeat_and_value_bind_to_existing_id():
    catalog = {
        "Delta": {"records": {"a": ["origin"], "b": ["origin"]}, "aliases": ["D"]}
    }
    result = resolve(
        mentions("DELTA", "D", "8%", "the company"),
        catalog,
        call({"E1": "E1", "E2": "E1", "E3": "@E4", "E4": "E2"}),
    )
    assert list(result["entities"]) == ["Delta"]
    row = result["entities"]["Delta"]
    assert row["spans"] == ["s1", "s2", "s3", "s4"]
    assert row["attributes"] == ["8%"] and row["wanted"] == ["owner"]
    assert row["record_ids"] == ["a", "b"] and row["source_ids"] == ["origin"]


def test_ambiguous_names_do_not_leak_records():
    john = {"aliases": ["John"], "records": {"x": ["a"]}}
    one = resolve(
        mentions("John"), {"John A": john, "John B": john}, call({"E1": "E1"})
    )
    assert one["entities"]["@E1"]["record_ids"] == []
    two = resolve(
        mentions("John", "John"), {"John": john}, call({"E1": "E1", "E2": "E2"})
    )
    assert all(not e["record_ids"] for e in two["entities"].values())
    assert len(two["entities"]) == 2
    clash = resolve(mentions("John"), {"John": john}, call({"E1": "separate"}))
    assert clash["entities"]["@E1"]["record_ids"] == []


def test_conflicting_identity_repaired_and_cycle_rejected():
    catalog = {name: {"aliases": [], "records": {}} for name in ("Iris", "Vega")}
    invalid = {"E1": "E1", "E2": "E1"}
    valid = {"E1": "E1", "E2": "E2"}
    req = mentions("Iris", "Vega")
    assert resolve(req, catalog, call(invalid, valid))["resolution"] == valid
    with pytest.raises(ValueError, match="Unable to resolve"):
        resolve(req, catalog, call(*[{"E1": "E2", "E2": "E1"}] * 4))


def test_tampered_catalog_detection(tmp_path):
    folder = tmp_path / "task-1"
    folder.mkdir()
    atomic_json(
        tmp_path / "manifest.json",
        {"entity_subspaces": True, "catalog_sha256": {"1": "wrong"}},
    )
    atomic_json(folder / "concept-catalog.json", {})
    with pytest.raises(ValueError, match="Different historical"):
        get_catalog(folder)
