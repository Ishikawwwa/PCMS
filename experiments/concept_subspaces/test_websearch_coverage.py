from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from .constraint_coverage import nominate
from .lab_server import Runs
from .lab_trace import atomic_json
from .websearch_actor import validate
from .websearch_constraint_leads import CoverageReader


def test_field_nominations_are_local_then_compared_and_unrelated_clues_can_discover():
    pool = {
        "a": "Orchid 11 report",
        "b": "Orchid-11 report",
        "c": "ATLAS X manual",
        "d": "Orchid 111 or Atlas Xenon",
        "e": "Unseen vendor",
    }
    rows = {
        "field": {"a": 0.19, "b": 0.21, "c": 0.17, "d": 0.99, "e": 0.98},
        "c1": {k: 0.15 if k == "e" else 0.13 for k in pool},
        "c2": {k: 0.02 if k == "b" else 0.01 for k in pool},
    }
    picks, audit = nominate(
        {"s1": "Orchid 11", "s2": "atlas x", "empty": "---"}, pool, rows, 4
    )
    assert list(picks) == ["b", "e"]
    assert audit["field_by_entity"]["s1"]["members"] == ["a", "b"]
    assert audit["field_by_entity"]["s2"]["winner"] == "c"
    assert audit["nominees"] == {"field": "b", "c1": "e", "c2": "b"}
    assert [vote["clue"] for vote in picks["b"]] == ["field", "c2"]
    assert audit["deferred"] == []


def test_no_entity_match_does_not_prevent_exploration_and_limits_are_strict():
    pool = {"y": "one", "x": "two"}
    scores = {"z": {"x": 0.3, "y": 0.4}, "field": {"y": 0.24, "x": 0.24}}
    selected, audit = nominate({"n": "unknown"}, pool, scores, 1)
    assert list(selected) == ["x"] and audit["field_scope"] == "all"
    assert audit["deferred"] == ["z"]
    assert not nominate({}, pool, scores, 0)[0]
    with pytest.raises(ValueError):
        nominate({}, pool, {"field": {"x": 0.1}}, 2)


def test_open_queue_current_and_historical_sources_no_preview_citations_or_rerank():
    reader = object.__new__(CoverageReader)
    reader.docs = {"past": "Iris"}
    reader.query = "Which tool?"
    reader.index = SimpleNamespace(
        entries={"l": {"kind": "lead", "docid": "first", "text": "Iris spindle"}}
    )
    reader.checked = Mock(
        side_effect=lambda q, focus, items, question: {
            d: 0.9 if q == "field" and d == "other" else 0.2 if q == d else 0.01
            for d in items
        }
    )
    reader.request_parts = Mock(
        return_value={
            "field": "field",
            "conditions": dict(zip("abcd", ["two", "three", "four", "five"])),
        }
    )
    reader.event = Mock()
    reader.progress = Mock()
    state = {
        "seen": {d: d for d in ("two", "three", "four", "five", "other")},
        "docs": {},
        "queries": [],
        "competition": {
            "requirements": {},
            "checks": {"rows": {}},
            "subjects": {
                "s": {"origin": "past:0", "name": "Iris"},
                "t": {"origin": "l", "name": "other"},
            },
        },
        "challenge": {
            "subject": "Iris",
            "probes": [{"query": "old", "hits": None}],
            "done": False,
        },
    }
    for step, doc in enumerate(["first", "two", "three", "four"], 26):
        move = reader.continuation(state, step)
        assert move["action"] == "get_document" and move["argument"] == doc
        assert validate(move, state) is None
        assert validate(
            {
                "action": "finish",
                "argument": "guess",
                "citations": [{"docid": doc, "quote": state["seen"][doc]}],
            },
            state,
        )
        state["docs"][doc] = "opened"
    assert "review_input" in reader.continuation(state, 30)
    assert state["lead_review"]["deferred"] == ["d"]
    assert reader.checked.call_count == 5
    reader.event.assert_called_once()
    reader.request_parts.assert_called_once()


@pytest.mark.parametrize(
    ("passed", "mode", "expected"),
    [
        ([1, 2], "run", True),
        ([1], "run", False),
        ([1, 2], "pause", False),
        ([1, 2], "stop", False),
        ([1, 3], "run", False),
    ],
)
def test_automatic_launch_requires_two_verified_ids_and_active_control(
    tmp_path, passed, mode, expected
):
    runs = Runs(tmp_path.resolve())
    screen = "concept-subspaces-lab-websearch-test-ab"
    fresh = "concept-subspaces-lab-websearch-test-fresh"
    directory = tmp_path / screen
    directory.mkdir()
    runs.children[screen] = Mock()
    runs.children[screen].wait.return_value = 0
    runs.launch_search = Mock()
    atomic_json(runs.control_path(screen), {"mode": mode})
    atomic_json(
        directory / "manifest.json",
        {
            "status": "complete",
            "lead_coverage": True,
            "task_ids": [1, 2],
            "replay_from": "baseline",
            "coverage_from": "matched",
        },
    )
    atomic_json(
        directory / "lead-audit.json",
        {"target_met": len(passed) == 2, "passed": passed},
    )
    runs.follow_leads(screen, fresh)
    if expected:
        runs.launch_search.assert_called_once_with(
            fresh,
            task_ids=[1, 2],
            leads_from="baseline",
            passed_screen=screen,
            coverage_from="matched",
        )
    else:
        runs.launch_search.assert_not_called()
