"""Exercise the gated reviewer using synthetic observations only."""

import json
from unittest.mock import Mock, patch

import pytest

from . import evidence_challenge as ec
from .lab_server import Runs
from .lab_trace import atomic_json
from .websearch_actor import act
from .websearch_challenge import ChallengeReader, probes


def reader():
    instance = ChallengeReader.__new__(ChallengeReader)
    instance.query = "What is the title of the exhibition which opened in the 1980s?"
    instance.turn = 0
    instance.docs = {}
    instance.trace = Mock()
    return instance


def proposal(text="Amber was exhibited in 1986."):
    item = {"docid": "old", "quote": text}
    state = {
        "docs": {"old": text},
        "seen": {},
        "queries": [],
        "answer": "",
        "local_winners": [{"query": "Maple"}],
    }
    action = {
        "action": "finish",
        "argument": "Amber",
        "citations": [item],
        "choice": "finish:old:0",
        "review_input": {"passages": {"old:0": text}, "subject": "Amber"},
    }
    return state, action


def test_local_winner_and_recovery_budget():
    entries = {
        d: {
            "kind": "lead",
            "docid": d,
            "text": f"Title: {d}\n{d} is available",
            "turn": 2,
            "step": 3,
        }
        for d in ("Pear", "Plum", "Rose")
    }
    entries["prior"] = {**entries["Rose"], "kind": "source"}
    choices = probes(entries, {"Pear": 0.44, "Plum": 0.21, "Rose": 0.2, "prior": 0.99})
    assert [r["query"] for r in choices] == ["Pear"]
    assert ec.plan(choices, ["pear"], 4) == []
    assert ec.plan(choices, [], 3) == []
    assert len(ec.plan(choices, [], 4)) == 1
    assert ec.consensus("1980s", {"a": "1981 1981", "b": "1982"}) == {}
    assert ec.consensus("1980s", {"a": "1981", "b": "1981"}) == {"1980s": ["1981"]}


@pytest.mark.parametrize(
    "outcome",
    ["replace", "keep", "weak", "different", "dominant", "malformed", "unavailable"],
)
def test_resume_evidence_check(outcome):
    trial = reader()
    state, action = proposal()
    trial.review(state, action, 27)
    assert action["action"] == "search"
    env = Mock()
    env.search.return_value = json.dumps(
        [{"docid": k, "snippet": "A lead"} for k in ("a", "b", "z")]
    )
    env.get_document.side_effect = lambda k: json.dumps(
        {"docid": k, "text": f"{k} notes the exhibition Maple opened in 1986."}
    )
    for step, expected in ((27, "Maple"), (28, "a"), (29, "b")):
        assert action["argument"] == expected
        trial.execute(env, state, action, step, act)
        state = json.loads(json.dumps(state))
        trial = reader()
        action = trial.continuation(state, step + 1)
    assert env.search.call_count == 1 and env.get_document.call_count == 2
    assert "review_input" in action
    trial.ask = Mock(
        return_value={
            "decision": "keep" if outcome == "keep" else "replace",
            "subject": "Maple",
            "answer": "Maple",
            "identity": "a:0",
            "value": "a:0",
            "corroboration": "z:0" if outcome == "different" else "b:0",
            "reason": "Check dates",
        }
    )
    if outcome == "malformed":
        trial.ask.side_effect = ValueError(
            "Invalid candidate analysis after format repair"
        )

    def check(q, c, items, *, question):
        if outcome == "unavailable":
            raise ValueError("Incomplete Jev overlap verification")
        return {
            k: 0.1
            if k == "b" and outcome == "weak"
            else 0.99
            if k == "first" and outcome == "dominant"
            else 0.9
            for k in items
        }

    trial.checked = check
    if outcome == "unavailable":
        with pytest.raises(ValueError, match="Incomplete Jev"):
            trial.review(state, action, 30)
        return
    trial.review(state, action, 30)
    assert trial.execute(env, state, action, 30, act) == {"submitted": True}
    assert state["answer"] == ("Maple" if outcome == "replace" else "Amber")
    assert state["challenge"]["original"]["argument"] == "Amber"
    assert trial.continuation(state, 30) is None


@pytest.mark.parametrize(
    "choice,vote,answer",
    [("keep", 1, "Amber"), ("r1", 0.15, "Amber"), ("r1", 0.93, "Light in Wood")],
)
def test_role_needs_local_evidence_and_two_checks(choice, vote, answer):
    trial = reader()
    state, action = proposal(
        "Amber discussed the exhibition “Light in Wood” in the city."
    )
    trial.ask = Mock(return_value={"choice": choice, "reason": "explicit role"})
    trial.checked = Mock(return_value={"old:0": vote})
    trial.review(state, action, 30)
    assert action["argument"] == answer and action["action"] == "finish"
    assert (
        ec.roles(
            "Name the exhibition", "Amber", {"p": "Exhibition. Later Amber said “yes”."}
        )
        == {}
    )
    assert (
        ec.roles(
            "Name the exhibition", "Amber", {"p": "The exhibition “Elsewhere” opened."}
        )
        == {}
    )


def test_gate_forwards_all_three_to_fresh(tmp_path):
    lab = Runs(tmp_path)
    name = "concept-subspaces-lab-websearch-synthetic"
    folder = tmp_path / name
    folder.mkdir()
    lab.children[name] = Mock()
    lab.children[name].wait.return_value = 0
    atomic_json(lab.control_path(name), {"mode": "run"})
    atomic_json(
        folder / "manifest.json", {"status": "complete", "evidence_challenge": True}
    )
    atomic_json(folder / "gate.json", {"qualified": True})
    with patch.object(lab, "launch_search") as start:
        lab.follow_matrix(name, "original", "fresh")
        start.assert_called_once_with(
            "fresh", matrix_from="original", matrix_gate=name, evidence_challenge=True
        )
