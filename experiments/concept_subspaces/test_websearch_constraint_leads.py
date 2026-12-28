from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from . import constraint_leads as leads
from .run_constraint_leads import select_tasks
from .websearch_actor import validate
from .websearch_constraint_leads import ConstraintLeadReader


def test_previews_unique_per_observed_unopened_document():
    entries = {
        str(idx): {"docid": doc, "kind": kind, "text": text}
        for idx, (doc, kind, text) in enumerate(
            [
                ("a", "lead", "old"),
                ("a", "lead", "old"),
                ("b", "lead", " b\nnew "),
                ("c", "lead", "c"),
                ("d", "source", "read"),
                ("z", "lead", "  "),
            ]
        )
    }
    assert leads.unread(entries, {"a": "newer", "c": "dup"}, {"c"}) == {
        "a": "newer",
        "b": "b new",
    }


def test_gaps_keep_field_and_unverified_qualifiers():
    board = {
        "requirements": {"1": "Began in July", "2": "Red", "3": "Stable"},
        "checks": {
            "rows": {
                "a": {"name": "A", "cells": {"1": "+a", "2": "?", "3": "-b"}},
                "b": {"name": "B", "cells": {"2": "+c"}},
            }
        },
    }
    request = {
        "field": "type",
        "conditions": {
            "a": "Began in July.",
            "b": "Red",
            "c": "Stable",
            "d": "Began in July 2000",
        },
    }
    assert leads.gaps(request, board, "a") == {
        "field": "type",
        "b": "Red",
        "c": "Stable",
        "d": "Began in July 2000",
    }
    assert len(leads.gaps(request, board, "")) == 5


def test_one_vote_per_clue_and_one_open_per_document():
    scores = {
        "vague": {"a": 1, "b": 0.95},
        "distinct": {"c": 0.8, "a": 0},
        "weak": {"b": 0.5},
        "field": {"b": 0.6},
        "same": {"c": 0.85, "a": 0},
    }
    picks = leads.select(scores, 2)
    assert list(picks) == ["b", "c"]
    assert {v["clue"] for v in picks["c"]} == {"distinct", "same"}
    assert len(picks["b"]) == 1
    assert not leads.select({"x": {"a": 0.5}}, 3)


def reader_and_state():
    reader = object.__new__(ConstraintLeadReader)
    reader.docs = {"past": "stored"}
    reader.query = "Which part has both qualifiers?"
    reader.index = SimpleNamespace(
        entries={
            "L": {"docid": "first", "kind": "lead", "text": "historical result"},
            "P": {"docid": "past", "kind": "lead", "text": "read before"},
        }
    )
    reader.checked = Mock(
        side_effect=lambda q, focus, items, question: {d: float(d == q) for d in items}
    )
    reader.event = Mock()
    reader.progress = Mock()
    reader.request_parts = Mock(
        return_value={"field": "first", "conditions": {"x": "second", "y": "third"}}
    )
    state = {
        "seen": {"second": "newer", "third": "other", "opened": "read"},
        "docs": {"opened": "full"},
        "queries": [],
        "competition": {"checks": {"rows": {}}, "requirements": {}},
        "challenge": {
            "subject": "unknown",
            "probes": [{"query": "original", "hits": None}],
            "done": False,
        },
    }
    return reader, state


def test_direct_open_then_checkpoint_continuation_and_original_verification():
    reader, state = reader_and_state()
    for step, doc in enumerate(("first", "second", "third"), 27):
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
    assert state["lead_review"]["pool_size"] == 3
    assert reader.checked.call_count == 3
    reader.request_parts.assert_called_once()
    reader.event.assert_called_once()


def test_preserve_first_branch_and_submission_slot():
    reader, state = reader_and_state()
    state["challenge"]["probes"].insert(0, {"query": "unaffected", "hits": None})
    assert reader.continuation(state, 26)["argument"] == "unaffected"
    reader.checked.assert_not_called()
    state["challenge"]["probes"][0]["hits"] = []
    assert reader.continuation(state, 29)["argument"] == "first"
    assert list(state["lead_review"]["selected"]) == ["first"]
    assert "review_input" in reader.continuation(state, 30)


def test_no_eligible_hit_keeps_the_original_query():
    reader, state = reader_and_state()
    reader.checked.side_effect = lambda q, focus, items, question: dict.fromkeys(
        items, 0.3
    )
    move = reader.continuation(state, 20)
    assert move["argument"] == "original" and move["choice"] == "test_lead"
    assert state["lead_review"]["replaced_query"] is None
    assert "first" not in state["seen"]


def test_two_passes_before_seven_isolated_tasks():
    cohort = list(range(11))
    previous = cohort[:5]
    misses = cohort[-2:]
    assert select_tasks(cohort, previous, misses) == misses
    assert select_tasks(cohort, previous, misses, misses) == previous + misses
    for invalid in ([], misses[:1], cohort[:2]):
        with pytest.raises(ValueError):
            select_tasks(cohort, previous, misses, invalid)
    for invalid in ([0, 5], [8, 8], [6, 14]):
        with pytest.raises(ValueError):
            select_tasks(cohort, previous, invalid)
