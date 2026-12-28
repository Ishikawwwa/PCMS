import json
from unittest.mock import Mock, patch

import pytest

from . import independent_answers as ia
from .lab_server import Runs
from .lab_trace import atomic_json
from .run_matrix import gate
from .websearch_actor import act
from .websearch_challenge import ChallengeReader
from .websearch_independent import IndependentReader
from .websearch_replay import snapshot_hash

QUERY = "The device is sealed. It weighs ten grams. What is the label of the device?"
ROLE = "label of the device"
FACT = "Vega is sealed. Vega weighs ten grams. The label of the device is Orchid."
WRONG = "The label on Lily is Amber."
REF = {"docid": "a", "quote": FACT}


def setup_reader(folder, report, judge):
    archive = {
        "entries": {
            "a:0": {"kind": "source", "docid": "a", "text": FACT, "turn": 0},
            "l1": {
                "kind": "lead",
                "docid": "q",
                "step": 3,
                "turn": 0,
                "text": "SECRET_LEAD",
            },
            "d0": {"kind": "decision", "text": "SECRET_DECISION", "turn": 0},
        },
        "docs": {"a": FACT},
        "turns": 1,
    }
    atomic_json(folder / "archive.json", archive)
    analyst = Mock()

    def model(prompt, policy, **kwargs):
        data = json.loads(prompt)
        report.append((policy, data))
        assert "SECRET_LEAD" not in prompt and "SECRET_DECISION" not in prompt
        if policy == ia.ATTRIBUTE:
            assert set(data) == {"request"}
            value = {"field": ROLE, "constraints": ["is sealed", "weighs ten grams"]}
        elif policy == ia.READ:
            assert set(data) <= {"request", "field", "passages", "focus"}
            assert "PRIOR_GUESS" not in prompt
            best = "a:0" in data["passages"]
            assert best != ("b:0" in data["passages"])
            value = {
                "subject": "Vega" if best else "Lily",
                "answer": "Orchid" if best else "Amber",
                "value_ids": ["a:0" if best else "b:0"],
                "identity_ids": [],
            }
        else:
            raise AssertionError(policy)
        return json.dumps(value)

    analyst.run.side_effect = model
    reader = IndependentReader(
        folder, QUERY, judge, Mock(), snapshot_hash(archive), analyst, 0
    )
    reader.seed({"a:0": 0.001})
    return reader


def make_state():
    return {
        "competition": {"subjects": {}},
        "docs": {"b": WRONG},
        "seen": {},
        "local_winners": [],
        "queries": [],
        "answer": "",
        "history": [],
    }


def first_action():
    return {
        "action": "finish",
        "choice": "finish:b:0",
        "argument": "Amber",
        "citations": [{"docid": "b", "quote": WRONG}],
        "review_input": {
            "subject": "PRIOR_GUESS",
            "passages": {"b:0": WRONG},
            "answer": "Amber",
        },
    }


def judge(q, concept, items, *, question):
    if question == ia.LOCATE:
        assert q == ROLE and set(items) == {"a:0", "b:0"}
    if question in {ia.SUPPORT, ia.CONFLICT}:
        assert set(items) == {"condition1", "condition2", "value"}
        if question == ia.CONFLICT:
            return dict.fromkeys(items, 0.01)
        if "Orchid" not in concept:
            return {"value": 0.9, "condition1": 0.1, "condition2": 0.1}
    return dict.fromkeys(items, 0.95)


def test_anonymous_and_independent_retry(tmp_path):
    prompts = []
    counted = Mock(side_effect=judge)
    reader = setup_reader(tmp_path, prompts, counted)
    state, move = make_state(), first_action()
    reader.review(state, move, 5)
    assert move["argument"] == "Orchid" and move["citations"] == [REF]
    assert reader.execute(Mock(), state, move, 5, act) == {"submitted": True}
    assert state["historical_citations"] == ["a"]
    assert state["challenge"]["roles"] == {}
    assert state["challenge"]["ranking"][-1]["origin"] == "provisional"
    assert len(state["challenge"]["ranking"]) == 3
    assert sum(1 for p, d in prompts if p == ia.READ) == 2
    assert (
        sum(1 for c in counted.call_args_list if c.kwargs["question"] == ia.SUPPORT)
        == 3
    )
    # Reconstruct the step from just before review. No completed calls should be repeated.
    empty = Mock(side_effect=AssertionError("cache miss"))
    second = setup_reader(tmp_path, [], empty)
    again = first_action()
    second.review(make_state(), again, 5)
    second.analyst.run.assert_not_called()
    empty.assert_not_called()
    assert move == again


def test_last_slot_without_provisional(tmp_path):
    reader = setup_reader(tmp_path, [], judge)
    state = make_state()
    assert reader.continuation(state, 29) is None
    move = reader.continuation(state, 30)
    assert "review_input" in move
    reader.review(state, move, 30)
    assert move["argument"] == "Orchid"
    assert reader.continuation(state, 30) is None


def test_keep_on_tie_or_unknown_and_anonymous_leaders():
    rows = [
        {"subject": s, "answer": s, "refs": {"a:0": REF}}
        for s in ["Blue", "Red", "White"]
    ]
    ask = Mock(return_value={"choice": "option2"})
    for g in [-1, 0, 2]:
        assert ia.select(QUERY, rows, [{"grade": g}] * 3, 2, ask)[0] == 2
    ask.assert_not_called()
    assert (
        ia.select(QUERY, rows, [{"grade": 2}, {"grade": 2}, {"grade": 0}], 2, ask)[0]
        == 1
    )
    assert "White" not in str(ask.call_args)
    assert "original" not in str(ask.call_args)


def test_no_guesses_or_conflicts():
    packet = {"passages": {"a:0": REF}}
    raw = {
        "subject": "Vega",
        "answer": "Orchid",
        "value_ids": ["other"],
        "identity_ids": [],
    }
    assert ia.proposal(raw, packet) is None
    raw["value_ids"] = ["a:0"]
    candidate = ia.proposal(raw, packet)
    request = {"field": ROLE, "conditions": {"c": "sealed"}}
    conflict = Mock(side_effect=[{"value": 0.9, "c": 0.9}, {"value": 0.05, "c": 0.81}])
    assert ia.check_candidate(QUERY, request, candidate, conflict)["grade"] < 0
    candidate["answer"] = "Foreign claim"
    unsupported = Mock(side_effect=[{"value": 1, "c": 1}, {"value": 0, "c": 0}])
    assert ia.check_candidate(QUERY, request, candidate, unsupported)["grade"] < 0
    with pytest.raises(ValueError):
        ia.check_candidate(QUERY, request, candidate, Mock(return_value={"value": 0.8}))
    assert ia.parse_request(QUERY, {"field": "fabricated", "constraints": []}) is None
    assert ia.parse_request(QUERY, {"field": ROLE, "constraints": ["invented"]}) is None


def test_preserve_local_investigation_without_quote_trigger(tmp_path):
    reader = setup_reader(tmp_path, [], judge)
    state = make_state()
    state["local_winners"] = [{"query": "Maple"}]
    initial = first_action()
    initial["review_input"]["passages"] = {"b:0": 'Amber device "Spare"'}
    reader.review(state, initial, 8)
    assert initial["action"] == "search" and initial["argument"] == "Maple"
    assert not state["challenge"]["roles"] and ChallengeReader.resolve_quoted_roles


def test_jev_error_is_never_an_answer(tmp_path):
    reader = setup_reader(
        tmp_path, [], Mock(side_effect=ValueError("provider unavailable"))
    )
    with pytest.raises(ValueError, match="provider unavailable"):
        reader.review(make_state(), first_action(), 3)


@pytest.mark.parametrize(
    "passed,launch", [(range(7), True), (range(6), False), (range(1, 11), False)]
)
def test_qualified_fresh_reuses_independent_protocol(tmp_path, passed, launch):
    lab = Runs(tmp_path)
    name = "concept-subspaces-lab-websearch-synthetic"
    folder = tmp_path / name
    folder.mkdir()
    lab.children[name] = Mock()
    lab.children[name].wait.return_value = 0
    atomic_json(lab.control_path(name), {"mode": "run"})
    atomic_json(
        folder / "manifest.json",
        {"status": "complete", "evidence_challenge": True, "independent_answers": True},
    )
    atomic_json(folder / "gate.json", gate(range(4), passed, range(11)))
    with patch.object(lab, "launch_search") as start:
        lab.follow_matrix(name, "control", "fresh")
        if launch:
            start.assert_called_once_with(
                "fresh",
                matrix_from="control",
                matrix_gate=name,
                independent_answers=True,
            )
        else:
            start.assert_not_called()
