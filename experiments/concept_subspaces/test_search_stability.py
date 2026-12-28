import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from . import search_stability as checks
from .run_search_stability import FreshStability
from .websearch_actor import act
from .websearch_stability import StabilityReader


def example():
    reader = object.__new__(StabilityReader)
    reader.docs = {}
    reader.query = "Which project launched abroad under a different owner?"
    reader.index = SimpleNamespace(
        entries={
            str(i): {
                "kind": "decision",
                "turn": i,
                "text": "Prior response (unverified): Iris",
                "references": [{"docid": "old"}],
            }
            for i in [0, 1]
        }
    )
    reader.index.entries["new:0"] = {
        "kind": "source",
        "docid": "new",
        "text": "Atlas X was contributed by A. Doe",
    }
    reader.event = Mock()
    reader.progress = Mock()
    reader.checked = Mock(
        side_effect=lambda q, focus, items, question: {
            d: 0.9 if d.endswith("6") else 0.1 for d in items
        }
    )
    reader.ask = Mock(
        side_effect=[
            {"query": "overseas project founders"},
            {"first": "Atlas X founders", "second": "A. Doe initial project"},
        ]
    )
    state = {
        "queries": [],
        "docs": {},
        "seen": {},
        "history": [],
        "competition": {
            "subjects": {
                "s": {"origin": "new:0", "name": "Atlas X", "probe": "ownership"}
            },
            "checks": {"rows": {}},
            "requirements": {},
        },
        "challenge": {
            "original": {"argument": "Iris", "citations": [{"docid": "old"}]},
            "subject": "Iris",
            "probes": [{"query": "ATLAS-X", "hits": None}],
            "request": {
                "field": "project",
                "conditions": {"c1": "abroad", "c2": "new owner"},
            },
            "done": False,
        },
    }
    return reader, state


def test_full_subject_probe_preserved_and_two_openings():
    reader, state = example()
    first = reader.continuation(state, 24)
    assert first["argument"] == "ATLAS-X" and first["action"] == "search"
    assert not reader.checked.called and "lead_review" not in state
    reader.execute(None, state, first, 24, lambda *_: [{"docid": i} for i in range(4)])
    assert state["challenge"]["probes"][0]["hits"] == ["0", "1"]
    assert reader.continuation(state, 25)["argument"] == "0"
    assert checks.named_subject("Atlas", state["competition"]["subjects"]) is None


def test_historical_citation_can_displace_unsupported_value():
    reader, state = example()
    reader.docs = {"past": "Part number: Moon Glass"}
    reader.observations = lambda _: {
        "past:0": {"docid": "past", "quote": reader.docs["past"]}
    }
    state["challenge"]["ranking"] = [
        {
            "answer": "Moon Glass",
            "grounded": True,
            "values": ["past:0"],
            "conflicts": [],
        },
        {"answer": "Rain Glass", "grounded": False, "supported_conditions": []},
    ]
    state["linked_fields"] = {
        "start": 30,
        "initial": {
            "action": "finish",
            "argument": "Rain Glass",
            "review": {"winner": 1},
        },
        "hits": [],
        "witness": None,
        "field": "part number",
        "quotes": [],
    }
    decision = reader.next_field_action(state, 30)
    assert decision["argument"] == "Moon Glass"
    assert state["linked_fields"]["decision"]["after"] == decision["argument"]
    assert decision["citations"] == list(reader.observations(None).values())


@pytest.mark.parametrize(
    "reason",
    ["supported", "conflict", "multiple", "missing", "wrong role", "contradiction"],
)
def test_do_not_guess_in_ambiguous_or_supported_case(reason):
    a = {"answer": "Original", "grounded": False, "supported_conditions": []}
    b = {"answer": "Ion", "values": ["doc:0"], "grounded": True, "conflicts": []}
    evidence = {"doc:0": {"quote": "Identifier: Ion"}}
    rows = [a, b]
    if reason == "supported":
        a["supported_conditions"] = ["c"]
    if reason == "conflict":
        b["conflicts"] = ["c"]
    if reason == "multiple":
        rows.append({**b, "answer": "Other"})
    if reason == "missing":
        evidence.clear()
    if reason == "wrong role":
        evidence["doc:0"]["quote"] = "Material: Ion"
    if reason == "contradiction":
        b["value_check"] = {"verdict": "contradicted"}
    assert checks.role_evidence("Original", rows, "identifier", evidence) is None


def test_independent_queries_resume_dedup_and_leave_submission():
    reader, state = example()
    state["challenge"]["done"] = True
    state["pair_search"] = {"start": 25, "pairs": [], "done": False}
    env = Mock()
    env.search.side_effect = lambda q: json.dumps(
        [{"docid": q[:2] + str(i), "snippet": "sample"} for i in range(8)]
    )
    env.get_document.side_effect = lambda doc: json.dumps(
        {"docid": doc, "text": "observed"}
    )
    for step in range(25, 31):
        state = json.loads(json.dumps(state))
        move = reader.continuation(state, step)
        if "review_input" in move:
            break
        assert step < 30
        reader.execute(env, state, move, step, act)
        state["history"].append(move)
    assert "review_input" in move
    assert reader.ask.call_count == 2
    assert env.search.call_count == 2 and 2 <= len(state["docs"]) <= 3
    assert {"At6", "ov6"} <= state["docs"].keys()
    assert reader.checked.call_count == 4
    assert "Iris" not in str(reader.ask.call_args_list)


def test_separate_sources_or_duplicate_turns_do_not_activate():
    reader, state = example()
    initial = state["challenge"]["original"]
    reader.index.entries["1"]["turn"] = 0
    assert checks.repeated_source(initial, reader.index.entries) is None
    reader.index.entries["1"]["turn"] = 1
    initial["citations"].append({"docid": "new"})
    assert checks.repeated_source(initial, reader.index.entries) is None


def test_improvement_relative_to_old_peak_beats_raw_score():
    batch = ["a"] * 6 + ["b", "c"]
    scores = {
        "c1": {"a": 0.9, "b": 0.8, "c": 0.02},
        "c2": {"a": 0.05, "b": 0.02, "c": 0.22},
    }
    baseline = {"c1": {"x": 0.95}, "c2": {"x": 0.1}}
    assert list(checks.pick_openings([batch], scores, baseline, 1)) == ["c"]
    assert checks.pick_openings([batch], scores, baseline, 0) == {}


def test_wave_boundary_checks_completion_not_success():
    trial = object.__new__(FreshStability)
    trial.released = False
    trial.first = [1, 2, 3]
    trial.rest = list(range(4, 12))
    trial.check_first = Mock()
    for summary in ({"blocked": [], "tasks": 2}, {"blocked": [1], "tasks": 3}):
        with pytest.raises(ValueError):
            trial.followup(None, None, None, summary)
    complete = {"blocked": [], "tasks": 3, "success": 0}
    assert trial.followup(None, None, None, complete) == trial.rest
    assert trial.followup(None, None, None, complete) == []
    trial.check_first.assert_called_once()
