import json
from unittest.mock import Mock, patch

import pytest

from . import entity_discovery as ed
from . import independent_answers as ia
from . import role_interpretations as roles
from .lab_server import Runs
from .lab_trace import atomic_json
from .run_matrix import Trial, gate
from .test_websearch_discovery import (
    CONDITIONS,
    QUERY,
    REQUEST,
    ROLE,
    judge,
    make_state,
)
from .websearch_actor import act
from .websearch_replay import snapshot_hash
from .websearch_roles import RoleReader

OBS = "Vega is sealed and weighs ten grams. Its container bears Amber. The label of the device is Orchid."
REF = {"docid": "a", "quote": OBS}
OPTIONS = [
    {"value": "Orchid", "role": "device label"},
    {"value": "Amber", "role": "container label"},
]


def original():
    return {
        "answer": "Amber",
        "subject": "Vega",
        "value_ids": ["a:0"],
        "refs": {"a:0": REF},
    }


def test_only_literal_values_in_scope_and_no_cross_source_merge():
    options = roles.labels(
        ROLE,
        OBS,
        Mock(
            return_value={
                "values": [
                    *OPTIONS,
                    {"value": "Amber Orchid", "role": "joined"},
                    {"value": "Orch", "role": "fragment"},
                ]
            }
        ),
    )
    assert list(options.values()) == OPTIONS[::-1]
    parent = original()
    assert roles.inventory([parent, parent])["a:0"]["parents"] == [0, 1]
    assert not roles.inventory([dict(parent, answer="Other")])
    with pytest.raises(ValueError, match="Inconsistent"):
        roles.inventory([parent, dict(parent, refs={"a:0": dict(REF, quote="Amber")})])


@pytest.mark.parametrize(
    "reply",
    [
        {"choice": "unresolved", "incompatible": ["v1"]},
        {"choice": "v2", "incompatible": ["v2"]},
        {"choice": "v2", "incompatible": []},
        {"choice": "v2", "incompatible": ["v3"]},
    ],
)
def test_no_switch_on_ambiguous_evidence(reply):
    options = roles.labels(ROLE, OBS, Mock(return_value={"values": OPTIONS}))
    ask = Mock(return_value=reply)
    assert roles.resolve(QUERY, ROLE, OBS, options, ask) is None
    data = ask.call_args.args[1]
    assert set(data) == {"request", "field", "options", "passage"}
    assert data["options"] == {"v1": "Amber", "v2": "Orchid"}


def test_repeated_role_and_unsupported_replacement():
    ask = Mock(side_effect=AssertionError("Nothing to compare"))
    assert not roles.resolve(
        QUERY, ROLE, OBS, {"a": OPTIONS[0], "b": dict(OPTIONS[0], value="Amber")}, ask
    )
    assert not roles.alternate(
        original(),
        "a:0",
        {"a": OPTIONS[1], "b": {"value": "Fake"}},
        {"choice": "b", "incompatible": ["a"]},
    )


@pytest.mark.parametrize(
    "verdict,strong", [("unknown", True), ("contradicted", True), ("supported", False)]
)
def test_must_also_pass_value_and_identity_checks(verdict, strong):
    def ask(policy, data, schema):
        if policy == roles.LABEL:
            return {"values": OPTIONS}
        if policy == roles.RESOLVE:
            return {"choice": "v2", "incompatible": ["v1"]}
        assert policy == ed.VALUE
        return {"verdict": verdict, "sources": ["a:0"]}

    def checked(q, context, items, *, question):
        return dict.fromkeys(
            items, 0.98 if question == ed.IDENTITY and strong else 0.01
        )

    grades = [{"supported_conditions": list(CONDITIONS), "grade": 2}]
    assert roles.review(
        QUERY,
        REQUEST,
        [original()],
        grades,
        [0],
        0,
        "keep",
        checked,
        ask,
        Mock(),
        Mock(),
    ) == (0, "keep")
    assert not grades[-1]["role_eligible"]


def test_role_reader_keeps_original_and_source_on_resume(tmp_path):
    archive = {
        "entries": {"a:0": {"kind": "source", "text": OBS, "turn": 0, "docid": "a"}},
        "docs": {"a": OBS},
        "turns": 1,
    }
    atomic_json(tmp_path / "archive.json", archive)
    agent = Mock()

    def model(prompt, policy, **kwargs):
        data = json.loads(prompt)
        if policy == ia.ATTRIBUTE:
            result = {"field": ROLE, "constraints": list(CONDITIONS.values())}
        elif policy == ed.PLAN:
            result = {"role": "device", "pairs": []}
        elif policy == ed.EXTRACT:
            result = {"entities": [{"name": "Vega", "source": "a:0"}]}
        elif policy == ia.READ:
            result = {
                "subject": "Vega",
                "answer": "Amber",
                "value_ids": ["a:0"],
                "identity_ids": [],
            }
        elif policy == roles.LABEL:
            assert data == {"field": ROLE, "passage": OBS}
            result = {"values": OPTIONS}
        elif policy == roles.RESOLVE:
            assert "device label" not in prompt
            result = {"choice": "v2", "incompatible": ["v1"]}
        elif policy == ed.VALUE:
            result = {"verdict": "supported", "sources": ["a:0"]}
        else:
            raise AssertionError(policy)
        return json.dumps(result)

    agent.run.side_effect = model

    def run(check):
        reader = RoleReader(
            tmp_path, QUERY, check, Mock(), snapshot_hash(archive), agent, 0
        )
        reader.seed({"a:0": 0.1})
        state = make_state()
        state["docs"] = {}
        move = {
            "action": "finish",
            "choice": "finish:a:0",
            "argument": "Amber",
            "citations": [REF],
            "review_input": {"subject": "Vega"},
        }
        reader.review(state, move, 6)
        ranking = state["challenge"]["ranking"]
        assert ranking[move["review"]["winner"]]["role_source"] == "a:0"
        assert any(
            p["origin"] == "provisional" and p["answer"] == "Amber" for p in ranking
        )
        assert move["argument"] == "Orchid" and move["citations"] == [REF]
        assert not reader.execute(Mock(), state, move, 6, act).get("error")
        return move

    first = run(judge)
    assert sum(x.args[1] == roles.LABEL for x in agent.run.call_args_list) == 1
    agent.run.side_effect = AssertionError("Lost Qwen checkpoint")
    assert run(Mock(side_effect=AssertionError("Lost Jev checkpoint"))) == first


def test_provider_failure_never_changes_selection():
    reader = RoleReader.__new__(RoleReader)
    reader.ask = Mock(side_effect=ValueError("provider unavailable"))
    with pytest.raises(ValueError, match="provider unavailable"):
        reader.role_ask(roles.LABEL, {}, {})


@pytest.mark.parametrize(
    "passed,launch", [(range(7), True), (range(6), False), (range(1, 11), False)]
)
def test_role_gate(tmp_path, passed, launch):
    trial = Trial(tmp_path, roles=True)
    assert trial.discovery and trial.independent and trial.challenge
    lab = Runs(tmp_path)
    name = "concept-subspaces-lab-websearch-synthetic"
    folder = tmp_path / name
    folder.mkdir()
    lab.children[name] = Mock()
    lab.children[name].wait.return_value = 0
    atomic_json(lab.control_path(name), {"mode": "run"})
    atomic_json(
        folder / "manifest.json",
        {"status": "complete", "role_interpretations": True, "entity_discovery": True},
    )
    atomic_json(folder / "gate.json", gate(range(4), passed, range(11)))
    with patch.object(lab, "launch_search") as start:
        lab.follow_matrix(name, "control", "fresh")
        if launch:
            start.assert_called_once_with(
                "fresh",
                matrix_from="control",
                matrix_gate=name,
                role_interpretations=True,
            )
        else:
            start.assert_not_called()
