from unittest.mock import Mock, patch

import pytest

from . import run_entity_screen as screen
from .corroborated_answers import compare, witnesses
from .lab_server import Runs
from .websearch_corroborated import CorroboratedReader
from .websearch_independent import IndependentReader


def example(subject="Orchid", answer="12 ms"):
    return {
        "subject": subject,
        "answer": answer,
        "value_ids": ["p1"],
        "refs": {
            "p1": {"docid": "first", "quote": f"Measured {subject} at {answer}."},
            "p2": {
                "docid": "second",
                "quote": f"The median for {subject} is {answer}.",
            },
        },
    }


def grade(*clues):
    return {
        "grounded": True,
        "conflicts": [],
        "supported_conditions": list(clues),
        "grade": -1,
    }


def test_source_and_clue_vote():
    reader = CorroboratedReader.__new__(CorroboratedReader)
    assert CorroboratedReader.collect is IndependentReader.collect
    reader.trace = Mock()
    reader.turn = 0
    candidates = [example("Magnolia"), example()]
    grades = [grade("year"), grade("year", "instrument")]
    candidates[0]["answer"] = "15 ms"
    result, _ = reader.refine({}, candidates, grades, [], 0, "unchanged")
    assert result == 1
    log = reader.trace.emit.call_args.kwargs
    assert log["changed"] and log["initial"] == 0 and log["winner"] == 1
    assert log["candidates"][1]["documents"] == ["first", "second"]
    assert log["candidates"][1]["passages"] == ["p1", "p2"]
    assert grades[1]["grade"] == -1


@pytest.mark.parametrize(
    "kind",
    ["repeat", "same_doc", "wrong_subject", "partial_value", "split", "no_value_id"],
)
def test_source_scope(kind):
    x = example()
    if kind == "repeat":
        x["refs"]["p2"]["quote"] = "Measured ORCHID at 12 ms!"
    elif kind == "same_doc":
        x["refs"]["p2"]["docid"] = "first"
    elif kind == "wrong_subject":
        x["refs"]["p2"]["quote"] = "Magnolia at 12 ms"
    elif kind == "partial_value":
        x["refs"]["p2"]["quote"] = "12 seconds for Orchid"
    elif kind == "split":
        x["refs"]["p2"]["quote"] = "Orchid"
        x["refs"]["p3"] = {"docid": "second", "quote": "12 ms"}
    else:
        x["value_ids"] = []
    assert witnesses(x) == []


def test_protect_equal_winner_ambiguities_and_conflicts():
    candidates = [example("Lily", "5 ms"), example(), example("Iris", "10 ms")]
    for alt in [
        grade("day", "day"),
        {**grade("day", "time"), "conflicts": ["sample"]},
        {**grade("day", "time"), "grounded": False},
        {**grade("day", "time"), "value_check": {"verdict": "contradicted"}},
    ]:
        assert compare(candidates[:2], [grade("day"), alt], 0)["winner"] == 0
    g = grade("year", "sample")
    assert compare(candidates, [grade(), g, g], 0)["winner"] == 0
    assert compare(candidates, [g, g, grade()], 0)["winner"] == 0
    assert compare([], [], None)["winner"] is None


def test_only_frozen_reader(tmp_path):
    t = screen.Screen(tmp_path, corroborated=True)
    assert t.independent and t.challenge and not t.adaptive and not t.discovery
    lab = Runs(tmp_path)
    name = "concept-subspaces-lab-websearch-example"
    with patch("subprocess.Popen") as popen:
        for kwargs in [
            {"independent_entities": True},
            {"matrix_gate": "fresh"},
            {"task_ids": [7]},
        ]:
            with pytest.raises(ValueError):
                lab.launch_search(
                    name, matrix_from="source", corroborated_answers=True, **kwargs
                )
        popen.assert_not_called()
        lab.launch_search(name, matrix_from="source", corroborated_answers=True)
        cmd = popen.call_args.args[0]
        assert "--corroborated-answers" in cmd and "--matrix-gate" not in cmd
        assert "experiments.concept_subspaces.run_entity_screen" in cmd
