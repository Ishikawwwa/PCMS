import json
from unittest.mock import Mock, patch

import pytest

from . import entity_discovery as ed
from . import independent_answers as ia
from .lab_server import Runs
from .lab_trace import atomic_json
from .run_matrix import gate
from .test_websearch_independent import (
    QUERY,
    REF,
    ROLE,
    first_action,
    make_state,
    setup_reader,
)
from .websearch_actor import act
from .websearch_discovery import DiscoveryReader
from .websearch_replay import snapshot_hash

CONDITIONS = {"c1": "is sealed", "c2": "weighs ten grams"}
REQUEST = {"conditions": CONDITIONS, "field": ROLE, "role": "device"}


def test_neutral_pairs_budget_and_no_invented_names():
    model = Mock(
        return_value={
            "role": "device",
            "pairs": [
                {"left": "invented", "right": "c1"},
                {"left": "c1", "right": "c1"},
                {"left": "c2", "right": "c1"},
            ],
        }
    )
    role, order = ed.investigation(REQUEST, QUERY, model)
    assert role == "device" and order == [("c1", "c2")]
    assert model.call_args.args[1] == {"request": QUERY, "conditions": CONDITIONS}
    local = [{"origin": "a", "query": "Unknown device"}]
    pair = ed.plan_searches(REQUEST, order, local, [], 4)
    assert len(pair) == 1 and pair[0]["query"] == "is sealed weighs ten grams"
    assert not ed.plan_searches(REQUEST, order, local, [], 3)
    assert (
        ed.plan_searches(REQUEST, order, local, [pair[0]["query"]], 4)[0]["kind"]
        == "local"
    )
    assert ed.triggers(CONDITIONS, ["c1"], [])
    assert not ed.triggers(CONDITIONS, ["c1", "c2"], [])
    assert ed.triggers(CONDITIONS, ["c1", "c2"], ["c1"])


def test_names_require_a_literal_origin_and_independent_identity_link():
    items = {"a": "Atlas the project has a sponsor.", "b": "Atlas the vessel sailed."}
    answer = Mock(
        return_value={
            "entities": [
                {"name": "Vega", "source": "a"},
                {"name": "Atlas", "source": "b"},
            ]
        }
    )
    assert ed.proposals("sails", "vessel", items, answer) == [
        {"name": "Atlas", "pid": "b"}
    ]
    obs = {"a": [{"name": "Atlas", "pid": "a"}], "b": [{"name": "Atlas", "pid": "b"}]}
    refs = {k: {"quote": v, "docid": k} for k, v in items.items()}
    for strength, count in [(0.01, 2), (0.99, 1)]:

        def judge(q, c, items, *, question, strength=strength):
            return dict.fromkeys(items, strength if question == ed.LINK else 0.95)

        rows, _ = ed.intersect("role", items, obs, refs, judge)
        assert len(rows) == count
        assert len(rows[0]["supported"]) == 3 - count


def test_local_role_must_be_supported_by_cited_words():
    candidate = {
        "answer": "Orchid",
        "subject": "Vega",
        "value_ids": ["a"],
        "refs": {"a": REF},
    }
    for verdict, ids, valid in [
        ("supported", ["a"], True),
        ("unknown", ["a"], False),
        ("contradicted", ["a"], False),
        ("supported", [], False),
        ("supported", ["x"], False),
    ]:
        ask = Mock(return_value={"verdict": verdict, "sources": ids})
        grade = ed.verify(REQUEST, candidate, judge, ask)
        assert (grade["grade"] == 2) == valid
        assert ask.call_args.args[1].keys() == {
            "subject",
            "field",
            "proposed",
            "passages",
        }
    other = Mock(return_value={"verdict": "supported", "sources": ["a"]})
    assert (
        ed.verify(REQUEST, dict(candidate, answer="Other"), judge, other)["grade"] < 0
    )
    assert (
        ed.verify(
            REQUEST,
            candidate,
            lambda q, c, items, **kw: dict.fromkeys(items, 0.95),
            other,
        )["grade"]
        < 0
    )


def judge(q, context, items, *, question):
    if question == ed.IDENTITY:
        assert set(items) == set(CONDITIONS) or set(items) == {
            "condition1",
            "condition2",
        }
        return dict.fromkeys(items, 0.98 if "Vega" in context else 0.02)
    if question == ed.CONFLICT:
        return dict.fromkeys(items, 0.01)
    return dict.fromkeys(items, 0.9)


def setup(folder, check=judge):
    setup_reader(folder, [], check)
    archive = json.loads((folder / "archive.json").read_bytes())
    analyst = Mock()

    def model(prompt, policy, **kwargs):
        assert "SECRET_LEAD" not in prompt and "SECRET_DECISION" not in prompt
        data = json.loads(prompt)
        if policy == ia.ATTRIBUTE:
            raw = {"field": ROLE, "constraints": list(CONDITIONS.values())}
        elif policy == ed.PLAN:
            raw = {
                "role": "device",
                "pairs": [{"left": "condition1", "right": "condition2"}],
            }
        elif policy == ed.EXTRACT:
            assert set(data) == {"role", "condition", "passages"}
            assert data["condition"] in CONDITIONS.values()
            raw = {"entities": [{"name": "Vega", "source": "a:0"}]}
        elif policy == ia.READ:
            if not ({"a:0", "b:0"} & data["passages"].keys()):
                return json.dumps(
                    {"subject": "", "answer": "", "value_ids": [], "identity_ids": []}
                )
            ok = "a:0" in data["passages"]
            raw = {
                "subject": "Vega" if ok else "Lily",
                "answer": "Orchid" if ok else "Amber",
                "value_ids": ["a:0" if ok else "b:0"],
                "identity_ids": [],
            }
        elif policy == ed.VALUE:
            raw = {"verdict": "supported", "sources": list(data["passages"])}
        else:
            raise AssertionError(policy)
        return json.dumps(raw)

    analyst.run.side_effect = model
    reader = DiscoveryReader(
        folder, QUERY, check, Mock(), snapshot_hash(archive), analyst, 0
    )
    reader.seed({"a:0": 0.001})
    return reader


def test_multisource_trigger_intersection_and_checkpoint(tmp_path):
    r = setup(tmp_path)
    state = make_state()
    state["docs"]["z"] = "Other device."
    move = first_action()
    move["citations"].append({"docid": "z", "quote": "Other device."})
    r.review(state, move, 27)
    assert (
        move["action"] == "search" and move["argument"] == "is sealed weighs ten grams"
    )
    env = Mock()
    env.search.return_value = json.dumps([{"docid": "c", "snippet": "Vega"}])
    env.get_document.return_value = json.dumps(
        {"docid": "c", "text": "Vega is a sealed device."}
    )
    r.execute(env, state, move, 27, act)
    op = r.continuation(state, 28)
    assert op["action"] == "get_document" and op["argument"] == "c"
    r.execute(env, state, op, 28, act)
    before = json.dumps(state)
    move = r.continuation(state, 29)
    r.review(state, move, 29)
    assert move["action"] == "finish" and move["argument"] == "Orchid"
    assert state["challenge"]["intersections"][0]["supported"] == [
        "condition1",
        "condition2",
    ]
    assert state["challenge"]["ranking"][-1]["origin"] == "provisional"
    assert (
        not r.execute(env, state, move, 29, act).get("error")
        and state["answer"] == "Orchid"
    )
    env.search.assert_called_once()
    check = Mock(side_effect=AssertionError("Jev call on resume"))
    replay = setup(tmp_path, check)
    restored = json.loads(before)
    again = replay.continuation(restored, 29)
    replay.review(restored, again, 29)
    assert move == again
    replay.analyst.run.assert_not_called()
    check.assert_not_called()


def test_no_extra_queries_when_supported_and_last_slot(tmp_path):
    reader = setup(tmp_path)
    state = make_state()
    original = first_action()
    original["argument"] = "Orchid"
    original["citations"] = [REF]
    original["review_input"]["subject"] = "Vega"
    reader.review(state, original, 8)
    assert not state["challenge"]["weak"] and state["challenge"]["probes"] == []
    assert original["review"]["selected"] == "first"
    state = make_state()
    move = reader.continuation(state, 30)
    reader.review(state, move, 30)
    assert not state["challenge"]["probes"] and move["argument"] == "Orchid"


def test_no_infra_fallback(tmp_path):
    reader = setup(tmp_path, Mock(side_effect=ValueError("provider unavailable")))
    with pytest.raises(ValueError, match="provider unavailable"):
        reader.review(make_state(), first_action(), 3)


@pytest.mark.parametrize(
    ("passed", "launch"), [(range(7), True), (range(6), False), (range(1, 11), False)]
)
def test_fresh_requires_both_conditions_and_same_experiment(tmp_path, passed, launch):
    lab = Runs(tmp_path)
    name = "concept-subspaces-lab-websearch-synthetic"
    folder = tmp_path / name
    folder.mkdir()
    lab.children[name] = Mock()
    lab.children[name].wait.return_value = 0
    atomic_json(lab.control_path(name), {"mode": "run"})
    atomic_json(
        folder / "manifest.json",
        {"status": "complete", "entity_discovery": True, "independent_answers": True},
    )
    atomic_json(folder / "gate.json", gate(range(4), passed, range(11)))
    with patch.object(lab, "launch_search") as start:
        lab.follow_matrix(name, "control", "fresh")
        if launch:
            start.assert_called_once_with(
                "fresh", matrix_from="control", matrix_gate=name, entity_discovery=True
            )
        else:
            start.assert_not_called()
