import json
from unittest.mock import Mock, patch

import pytest

from .lab_server import Runs
from .run_entity_screen import Screen
from .supported_constraints import compare
from .test_websearch_constraint_pairs import fixture, grade
from .websearch_actor import MAX_STEPS, act, passages
from .websearch_supported_constraints import SupportedConstraintsReader


def row(answer, n, **kwargs):
    return {
        **grade(n, supported=False),
        "answer": answer,
        "origin": "example",
        "passages": ["source:0"],
        **kwargs,
    }


def test_clear_clue_lead_wins_even_with_a_lower_value_score_and_one_source():
    result = compare(
        [row("Pine", 1, support={"value": 0.9}), row("Oak", 2, support={"value": 0.2})],
        0,
    )
    assert result["changed"] and result["winner"] == 1
    assert result["candidates"][1]["count"] == 2


@pytest.mark.parametrize(
    "rivals",
    [
        [],
        [row("Oak", 1)],
        [row("Oak", 2, grounded=False)],
        [row("Oak", 3, conflicts=["one"])],
        [row("Oak", 3, value_check={"verdict": "contradicted"})],
        [row("Oak", 3), row("Elm", 3)],
        [row("Oak", 1), row("Oak", 1)],
        [row("Oak", 3, supported_conditions=["one", "one"])],
        [row("PINE!", 3)],
    ],
)
def test_ineligible_weak_tied_or_duplicate_proposals_keep_submission(rivals):
    result = compare([row("Pine", 0), *rivals], 0)
    assert result["winner"] == 0 and not result["changed"]


def test_strict_lead_and_normalized_answer_ties():
    candidates = [row("Pine", 2), row("oak", 2), row("Oak.", 2)]
    assert compare(candidates, 0)["winner"] == 0
    assert compare(candidates, None)["winner"] is None
    result = compare([row("Pine", 1), *candidates[1:]], 0)
    assert result["winner"] == 1
    candidates.append(row("OAK", 3))
    assert compare(candidates, 0)["winner"] == 3


def reader_fixture():
    original, env, state = fixture()
    reader = SupportedConstraintsReader.__new__(SupportedConstraintsReader)
    reader.__dict__.update(original.__dict__)
    reader.evaluate = lambda req, cs, inc: [
        grade(2 if x["answer"] == "Hill" else 0, supported=False) for x in cs
    ]
    state.update(local_winners=[])
    return reader, env, state


def test_decision_is_after_pair_search_and_survives_reload():
    reader, env, state = reader_fixture()
    action = reader.continuation(state, MAX_STEPS - 5)
    for step in range(MAX_STEPS - 5, MAX_STEPS + 1):
        if "review_input" in action:
            reader.review(state, action, step)
        state, action = json.loads(json.dumps([state, action]))
        if step < MAX_STEPS:
            assert "supported_constraints" not in state["challenge"]
        reader.execute(env, state, action, step, act)
        state["history"].append(action)
        if step < MAX_STEPS:
            reader, env, _ = reader_fixture()
            action = reader.continuation(state, step + 1)
    assert state["answer"] == "Hill"
    assert state["citations"][0]["docid"] == "new"
    assert state["pair_search"]["initial"]["argument"] == "Bay"
    assert state["history"][-1]["review"]["submitted"] == "Hill"
    assert state["challenge"]["supported_constraints"]["changed"]
    assert (
        sum(
            a.args[1] == "Supported constraints decision"
            for a in reader.trace.emit.call_args_list
        )
        == 1
    )


def test_last_step_comparison_validates_citations_without_a_search():
    reader, env, state = reader_fixture()
    state["docs"]["new"] = "Hill"
    fresh = passages("new", "Hill")
    reader.read_spaces = Mock(
        return_value=(
            [
                {
                    "subject": "Hill",
                    "answer": "Hill",
                    "refs": fresh,
                    "value_ids": list(fresh),
                }
            ],
            [0],
        )
    )
    action = reader.continuation(state, MAX_STEPS)
    reader.review(state, action, MAX_STEPS)
    assert action["argument"] == "Hill"
    assert action["review"]["winner"] == 0
    reader.ask.assert_not_called()
    env.search.assert_not_called()
    assert "pair_search" not in state


def test_unverified_quote_cannot_replace_the_submission():
    reader, _, state = reader_fixture()
    state["challenge"]["ranking"] = [row("Bay", 0), row("Hill", 2)]
    reader.observations = Mock(
        return_value={"source:0": {"docid": "x", "quote": "Hill"}}
    )
    action = {"review": {"winner": 0}, "argument": "Bay"}
    with pytest.raises(ValueError, match="citation validation"):
        reader.compare_submission(state, action, MAX_STEPS)
    assert action["argument"] == "Bay"


def test_launch_requires_pair_screen(tmp_path):
    with pytest.raises(ValueError):
        Screen(tmp_path, supported=True)
    lab = Runs(tmp_path)
    name = "concept-subspaces-lab-websearch-example"
    opts = {"matrix_from": "v2", "supported_constraints": True}
    with patch("subprocess.Popen") as popen:
        with pytest.raises(ValueError):
            lab.launch_search(name, **opts)
        popen.assert_not_called()
        lab.launch_search(name, **opts, constraint_pairs_from="last")
        assert popen.call_args.args[0][-5:] == [
            "--matrix-from",
            "v2",
            "--constraint-pairs-from",
            "last",
            "--supported-constraints",
        ]
