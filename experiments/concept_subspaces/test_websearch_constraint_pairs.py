import json
from unittest.mock import Mock, patch

import pytest

from . import constraint_pairs as pairs
from . import run_entity_screen as screen
from .lab_server import Runs
from .websearch_actor import MAX_STEPS, act, passages
from .websearch_constraint_pairs import PairSearchReader


def test_pairs_request_only_and_stable_order():
    q = "Which site recorded two pulses, stood near a bridge and opened in 2001?"
    clues = {
        "c": "opened in 2001",
        "b": "stood near a bridge",
        "a": "two pulses",
        "other": "TWO pulses",
        "invented": "a guessed answer",
    }
    plan = pairs.plan(q, clues, ["two pulses opened in 2001"], 10)
    assert [b["query"] for b in plan] == [
        "two pulses stood near a bridge",
        "stood near a bridge opened in 2001",
    ]
    assert plan[0]["clues"] == ["a", "b"]
    assert pairs.plan(q, clues, [], 1) == plan[:1]
    assert not pairs.plan(q, {"a": "two pulses"}, [], 1)


def grade(n, supported=True):
    return {
        "grounded": True,
        "conflicts": [],
        "grade": n if supported else -1,
        "supported_conditions": [str(j) for j in range(n)],
    }


def test_only_corroborated_winners_are_protected():
    refs = {
        "a": {"docid": "x", "quote": "Hill, 14 ms."},
        "b": {"docid": "y", "quote": "At Hill it was 14 ms."},
    }
    winner = {"subject": "Hill", "answer": "14 ms", "value_ids": ["a"], "refs": refs}
    assert pairs.protected(winner, grade(2, False))
    assert not pairs.protected(winner, grade(1))
    assert not pairs.protected(winner, {**grade(3), "conflicts": ["value"]})
    refs["b"]["docid"] = "x"
    assert not pairs.protected(winner, grade(3))


def fixture():
    r = PairSearchReader.__new__(PairSearchReader)
    r.query = "Which station recorded two pulses near a bridge?"
    r.trace = Mock()
    r.turn = 0
    r.docs = {"old": "Bay station"}
    r.index = Mock(rows={})
    r.rank = lambda q, f, records, *args: {k: 0.7 for k in records}
    r.ask = Mock(
        return_value={
            "subject": "Hill",
            "answer": "Hill",
            "value_ids": ["new:0"],
            "identity_ids": [],
        }
    )
    r.evaluate = lambda req, cs, inc: [
        grade(2 if x["answer"] == "Hill" else 0) for x in cs
    ]
    r.collect = Mock(return_value=([], passages("x", "Bay")))
    env = Mock()

    def search(q):
        ids = ["new", "old", "y", "z"] if q == "Hill" else ["old", "x", "new", "new"]
        return json.dumps([{"docid": d, "snippet": "A preview"} for d in ids])

    env.search.side_effect = search
    env.get_document.side_effect = lambda doc: json.dumps(
        {
            "docid": doc,
            "text": "---\ntitle: Hill\n---\nTwo pulses near a bridge"
            if doc == "new"
            else "Other",
        }
    )
    state = {
        "history": [],
        "seen": {},
        "queries": [],
        "docs": {"x": "Bay"},
        "answer": "",
        "challenge": {
            "original": {
                "action": "finish",
                "argument": "Bay",
                "citations": [{"docid": "x", "quote": "Bay"}],
            },
            "subject": "Bay",
            "request": {
                "field": "station",
                "conditions": {"a": "two pulses", "b": "near a bridge"},
            },
            "first_step": 1,
            "probes": [],
            "done": False,
        },
    }
    return r, env, state


def test_actual_reader_resume_after_each_action_and_final_slot():
    reader, env, state = fixture()
    first = MAX_STEPS - 5
    action = {}
    reader.decide(state, action, first)
    steps = []
    for step in range(first, MAX_STEPS + 1):
        if step != first:
            reader, env, _ = fixture()
            action = reader.continuation(state, step)
        state, action = json.loads(json.dumps([state, action]))
        if "review_input" in action:
            reader.review(state, action, step)
        steps.append((action["action"], action["argument"]))
        obs = reader.execute(env, state, action, step, act)
        assert not isinstance(obs, dict) or not obs.get("error")
        state["history"].append(action)
    assert steps == [
        ("search", "two pulses near a bridge"),
        ("get_document", "new"),
        ("search", "Hill"),
        ("get_document", "y"),
        ("get_document", "z"),
        ("finish", "Hill"),
    ]
    assert state["answer"] == "Hill"
    assert state["pair_search"]["initial"]["argument"] == "Bay"
    assert state["pair_search"]["done"]
    assert state["challenge"]["ranking"][0]["origin"] == "pair:0"
    assert state["citations"][0]["docid"] == "new"


def test_repeated_search_or_no_budget_keeps_first_answer():
    for step, queries in [(MAX_STEPS - 4, []), (1, ["two pulses near a bridge"])]:
        reader, env, state = fixture()
        state["queries"] = queries
        action = {}
        reader.decide(state, action, step)
        assert action["action"] == "finish" and action["argument"] == "Bay"
        assert "pair_search" not in state
        env.search.assert_not_called()


def test_no_fresh_documents_submits_initial_choice():
    reader, env, state = fixture()
    env.search.side_effect = lambda q: "[]"
    action = {}
    reader.decide(state, action, 1)
    reader.execute(env, state, action, 1, act)
    action = reader.continuation(state, 2)
    reader.review(state, action, 2)
    assert action["action"] == "finish" and action["argument"] == "Bay"
    reader.ask.assert_not_called()


@pytest.mark.parametrize(
    "wins,allowed",
    [([0, 2, 4], True), ([1, 2, 3], False), ([0, 2], False), ([0, 1, 2, 3], True)],
)
def test_required_gate(wins, allowed):
    keys = list(range(7))
    verified = {i: {"passed": i in wins, "exact": i in wins} for i in keys}
    report = [
        {"id": i, "scores": [int(i in wins)], "strict": [int(i in wins)]} for i in keys
    ]
    assert (
        screen.recovery_gate(keys, verified, report, [0, 2])["check_retention"]
        is allowed
    )
    with pytest.raises(ValueError):
        screen.recovery_gate(keys, verified, report, [0, 8])


def test_pair_cli_cannot_queue_unmatched_or_fresh(tmp_path):
    lab = Runs(tmp_path)
    name = "concept-subspaces-lab-websearch-example"
    opts = {"matrix_from": "v2", "constraint_pairs_from": "last"}
    with patch("subprocess.Popen") as popen:
        for conflict in (
            {"corroborated_answers": True},
            {"task_ids": [7]},
            {"matrix_gate": "fresh"},
            {"independent_entities": True},
            {"matrix_from": None},
        ):
            with pytest.raises(ValueError):
                lab.launch_search(name, **{**opts, **conflict})
        popen.assert_not_called()
        lab.launch_search(name, **opts)
        cmd = popen.call_args.args[0]
        assert cmd[-4:] == ["--matrix-from", "v2", "--constraint-pairs-from", "last"]
