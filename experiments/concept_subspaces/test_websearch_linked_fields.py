import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from . import linked_fields as fields
from .lab_server import Runs
from .run_linked_fields import comparison
from .websearch_actor import MAX_STEPS, act, passages, query_key
from .websearch_linked_fields import LinkedFieldsReader


def setup_case(text="Aurora catalog", field="designer"):
    reader = LinkedFieldsReader.__new__(LinkedFieldsReader)
    reader.docs = {"past": "Orchard\nOrchard design studio"}
    reader.query = "Which designer?"
    reader.turn = 0
    reader.trace = Mock()
    source = {
        "kind": "decision",
        "turn": 1,
        "text": "Question: Which designer?\nPrior response (unverified): Val",
        "references": [{"docid": "past", "quote": "Orchard"}],
    }
    reader.index = SimpleNamespace(
        entries={"one": source},
        rows={"past:0": {"docid": "past", "text": "Orchard Orchard design studio"}},
    )
    row = {"answer": "Aurora", "grounded": True, "values": ["doc:0"]}
    state = {
        "queries": [],
        "docs": {"doc": text},
        "seen": {},
        "answer": "",
        "challenge": {"ranking": [row], "request": {"field": field}},
    }
    action = {
        "action": "finish",
        "argument": "Aurora",
        "citations": list(passages("doc", text).values()),
        "review": {"winner": 0},
    }
    return reader, state, action


def test_recover_after_every_action_and_give_link_priority():
    reader, s, action = setup_case("Aurora lists designer “Night Sky”")
    env = Mock()
    env.search.return_value = json.dumps(
        [
            {"docid": i, "snippet": "Val Orchard designer"}
            for i in ["doc", "past", "a", "a", "b", "d", "e"]
        ]
    )
    env.get_document.side_effect = lambda doc: json.dumps(
        {
            "docid": doc,
            "text": {"a": "Val Orchard", "b": "Val is the Orchard designer"}[doc],
        }
    )
    reader.plan_fields(s, action, MAX_STEPS - 3)
    for step, expected in enumerate(
        ["search", "get_document", "get_document", "finish"], MAX_STEPS - 3
    ):
        s, action = json.loads(json.dumps((s, action)))
        assert action["action"] == expected
        reader.execute(env, s, action, step, act)
        if expected != "finish":
            s = json.loads(json.dumps(s))
            action = reader.continuation(s, step + 1)
    assert s["answer"] == "Val"
    assert s["linked_fields"]["decision"]["evidence_ids"] == ["past:0", "b:0"]
    assert s["linked_fields"]["decision"]["extra_actions"] == 3
    assert s["linked_fields"]["done"] and len(s["citations"]) == 2
    env.search.assert_called_once_with("Val Orchard designer")
    assert env.get_document.call_count == 2


def test_spare_actions_and_no_credit_for_snippets_or_unopened_docs():
    reader, s, action = setup_case()
    env = Mock()
    env.search.return_value = json.dumps(
        [{"docid": i, "snippet": "Val Orchard designer"} for i in "xyz"]
    )
    env.get_document.return_value = json.dumps(
        {"docid": "x", "text": "Valerie is the Orchard designer"}
    )
    reader.plan_fields(s, action, MAX_STEPS - 2)
    reader.execute(env, s, action, MAX_STEPS - 2, act)
    assert s["linked_fields"]["hits"] == ["x"]
    with pytest.raises(ValueError):
        reader.execute(env, s, action, MAX_STEPS - 1, act)
    reader.execute(env, s, reader.continuation(s, MAX_STEPS - 1), MAX_STEPS - 1, act)
    assert reader.continuation(s, MAX_STEPS)["argument"] == "Aurora"


@pytest.mark.parametrize(
    "text,expected",
    [
        ('Aurora designer "Pale Sky"', "Pale Sky"),
        ("Aurora “Pale Sky” designer", "Pale Sky"),
        ('Aurora “Pale Sky” designer "Pale Sky"', "Pale Sky"),
        ('Aurora “Pale Sky” designer "Wide River"', "Aurora"),
        ("Aurora designer with “Pale Sky”", "Aurora"),
        ("Aurora designer “One”", "Aurora"),
        ("Auroras designer “Pale Sky”", "Aurora"),
        ("Aurora designer “Wide | River”", "Aurora"),
    ],
)
def test_quotes_even_in_last_slot(text, expected):
    reader, s, action = setup_case(text)
    reader.plan_fields(s, action, MAX_STEPS)
    assert action["action"] == "finish" and action["argument"] == expected
    assert s["linked_fields"]["decision"]["extra_actions"] == 0


def test_prior_and_field_safeguards():
    reader, s, action = setup_case('Aurora designer "Pale Sky"')
    s["queries"] = [query_key("Val Orchard designer")]
    s["challenge"]["ranking"][0]["grounded"] = False
    reader.plan_fields(s, action, MAX_STEPS - 3)
    assert action["argument"] == "Aurora" and action["action"] == "finish"
    prior = s["linked_fields"]["prior"]
    assert not fields.witness(prior, "Which Orchard?", reader.observations(s))
    assert not fields.previous(
        reader.index.entries, reader.docs, "designer location", "Aurora"
    )
    assert not fields.previous(reader.index.entries, reader.docs, "designer", "Val")
    assert not fields.corroborate(
        prior, "designer", {**passages("a", "Val Orchard"), **passages("b", "designer")}
    )
    reader.index.entries["one"]["references"] = []
    assert not fields.previous(reader.index.entries, reader.docs, "designer", "Aurora")


def test_retention_and_complete_cohort():
    ids = list(range(11))
    assert comparison(ids, ids[:5], ids[:7])["accuracy_target"]
    assert not comparison(ids, ids[:5], ids[:6])["accuracy_target"]
    assert not comparison(ids, ids[:5], ids[1:8])["accuracy_target"]
    for bad in (ids[:10], ids[:-1] + [0]):
        with pytest.raises(ValueError):
            comparison(bad, ids[:5], ids[:7])


def test_lab_only_launches_finals(tmp_path):
    lab = Runs(tmp_path)
    name = "concept-subspaces-lab-websearch-example"
    opts = {"matrix_from": "source", "linked_fields_from": "control"}
    with patch("subprocess.Popen") as popen:
        for conflict in (
            {"matrix_gate": "trial"},
            {"task_ids": [1]},
            {"independent_entities": True},
        ):
            with pytest.raises(ValueError):
                lab.launch_search(name, **opts, **conflict)
        popen.assert_not_called()
        lab.launch_search(name, **opts)
        cmd = popen.call_args.args[0]
        assert "experiments.concept_subspaces.run_linked_fields" in cmd
        assert cmd[-4:] == [
            "--matrix-from",
            "source",
            "--linked-fields-from",
            "control",
        ]
