import json
from unittest.mock import Mock, patch

import pytest

from . import adaptive_intersections as ai
from . import candidate_matrix as cm
from . import independent_answers as ia
from . import independent_entities as ie
from . import run_entity_screen as screen
from .lab_server import Runs
from .lab_trace import atomic_json
from .test_websearch_independent import QUERY, ROLE, setup_reader
from .websearch_actor import act
from .websearch_independent import FORMAT_ERROR
from .websearch_independent_entities import IndependentEntityReader
from .websearch_replay import snapshot_hash


def test_independent_inputs_deduplication_and_limit():
    inputs = []

    def answer(policy, data, schema):
        if policy == ie.ORDER:
            return {"ids": ["b", "b", "invented", "a"]}
        assert policy == ie.FORM
        inputs.append(data)
        return {"query": "one independent query"}

    req = {
        "role": "device",
        "conditions": dict(
            zip("abcde", ["blue", "yellow", "green", "red", "cold"], strict=True)
        ),
    }
    plan = ie.branches(req, answer)
    assert [b["key"] for b in plan] == ["b", "a", "c", "d"]
    assert inputs == [
        {"role": "device", "clue": c} for c in ["yellow", "blue", "green", "red"]
    ]
    assert len({q["query"] for q in plan}) == 4


def test_preview_is_not_a_source_and_old_decisions_are_excluded():
    data = {
        "r": {"kind": "lead", "text": "Oak in the west", "docid": "x"},
        "s": {"kind": "decision", "text": "Secret choice", "docid": "y"},
        "t": {"kind": "note", "text": "Secret guess"},
    }
    assert ie.previews(data) == {"x": "Oak in the west"}
    branch = {
        "role": "site",
        "key": "c",
        "clue": "west",
        "hits": {"a": "West Oak", "b": "West Pine"},
    }

    def judge(q, c, items, *, question):
        assert q == "west" and c == "site" and question == ie.LEAD
        return dict.fromkeys(items, 0.8)

    def ask(policy, payload, schema):
        assert set(payload) == {"clue", "role", "observations"}
        return {
            "names": [
                {"name": "Oak", "source": "a"},
                {"name": "Pine", "source": "a"},
                {"name": "Moss", "source": "never_seen"},
            ]
        }

    proposals, _ = ie.discover(branch, ie.previews(data), judge, ask, Mock())
    assert len(proposals) == 1
    assert not ie.ground([], proposals, {"x:0": {"docid": "x", "quote": "Oak"}})
    assert not ie.ground([], proposals, {"a:0": {"docid": "a", "quote": "Oaks"}})
    assert (
        ie.ground([], proposals, {"a:0": {"docid": "a", "quote": "Oak"}})[0]["origin"]
        == "a:0"
    )


def test_repeated_names_do_not_crowd_out_new_candidates_or_merge_sources():
    a, b, c = (
        {"name": n, "doc": d, "key": d}
        for n, d in zip(["Oak", "Oak", "Beech"], "abc", strict=True)
    )
    groups = [{"proposals": [a]}, {"proposals": [b, c]}]
    chosen, opens = ie.schedule(groups, {"a": "Oak", "b": "Oak"})
    assert chosen == [a, c] and opens == ["c"]
    records = {
        d + ":0": {"docid": d, "quote": n}
        for d, n in zip("abc", ["Oak", "Oak", "Beech"], strict=True)
    }
    assert len(ie.ground(groups, chosen, records)) == 3


def test_plan_before_observations_and_recovery_before_opens(tmp_path):
    setup_reader(tmp_path, [], Mock())
    archive = json.loads((tmp_path / "archive.json").read_bytes())
    logs = []

    def analyst(prompt, policy, **kwargs):
        data = json.loads(prompt)
        assert "SECRET_DECISION" not in prompt
        logs.append(policy)
        if policy == ia.ATTRIBUTE:
            raw = {"field": ROLE, "constraints": ["is sealed", "weighs ten grams"]}
        elif policy == ai.ROUTE:
            raw = {"subject": "device", "owners": []}
        elif policy == ie.FORM:
            assert set(data) == {"clue", "role"}
            raw = {"query": data["clue"]}
        elif policy == ie.NAMES:
            index = "1" if data["clue"] == "is sealed" else "2"
            other = "2" if index == "1" else "1"
            assert index in data["observations"] and other not in data["observations"]
            raw = {
                "names": [{"source": index, "name": "Lyra" if index == "1" else "Vela"}]
            }
        elif policy == cm.COMPARE:
            raw = {"marks": [], "issue": "", "probe": ""}
        else:
            raise AssertionError(policy)
        return json.dumps(raw)

    def make_reader():
        model = Mock()
        model.run.side_effect = analyst
        judge = lambda q, c, items, **kwargs: dict.fromkeys(items, 0.72)
        reader = IndependentEntityReader(
            tmp_path, QUERY, judge, Mock(), snapshot_hash(archive), model, 0
        )
        reader.seed({"a:0": 0.001})
        return reader

    state = {
        "queries": [],
        "docs": {},
        "seen": {},
        "history": [],
        "prior": "SECRET_DECISION",
    }
    env = Mock()
    env.search.side_effect = [
        json.dumps([{"docid": "1", "snippet": "Lyra"}]),
        json.dumps([{"docid": "2", "snippet": "Vela"}]),
    ]
    env.get_document.side_effect = [
        json.dumps({"docid": "1", "text": "Lyra is sealed."}),
        json.dumps({"docid": "2", "text": "Vela weighs ten grams."}),
    ]
    for step in range(1, 5):
        reader = make_reader()
        op = reader.continuation(state, step)
        assert op["action"] == ("search" if step <= 2 else "get_document")
        if step == 1:
            assert logs.count(ie.FORM) == 2 and ie.NAMES not in logs
        if step == 3:
            assert logs.count(ie.NAMES) == 2
        reader.execute(env, state, op, step, act)
        state["history"].append({"action": op["action"]})
        state = json.loads(json.dumps(state))
    reader = make_reader()
    assert reader.continuation(state, 5) is None
    reader.initialize(state)
    assert [v["name"] for v in state["competition"]["subjects"].values()] == [
        "Lyra",
        "Vela",
    ]
    assert logs.count(ie.FORM) == logs.count(ie.NAMES) == 2
    assert json.loads((tmp_path / "archive.json").read_bytes()) == archive
    assert env.search.call_count == env.get_document.call_count == 2


def test_do_not_silently_change_model_on_provider_error():
    reader = IndependentEntityReader.__new__(IndependentEntityReader)
    reader.ask = Mock(side_effect=ValueError("provider failed"))
    with pytest.raises(ValueError, match="provider failed"):
        reader.isolated(ie.NAMES, {}, {})
    reader.ask.side_effect = ValueError(FORMAT_ERROR)
    reader.emit = Mock()
    assert reader.isolated(ie.NAMES, {}, {}) == {"names": []}


@pytest.mark.parametrize("wins,unlock", [(0, False), (2, False), (3, True), (7, True)])
def test_screen_only_unlocks_retention_after_seven_verified_scores(wins, unlock):
    misses, kept = screen.partition(list(range(11)), [1, 3, 7, 9])
    scores = {i: {"passed": j < wins, "exact": False} for j, i in enumerate(misses)}
    report = [
        {"id": i, "scores": [x["passed"]], "strict": [0]} for i, x in scores.items()
    ]
    assert not set(misses).intersection(kept)
    assert screen.recovery_gate(misses, scores, report)["check_retention"] is unlock
    for invalid in [report[:-1], report + [report[0]], report[1:] + [report[-1]]]:
        with pytest.raises(ValueError):
            screen.recovery_gate(misses, scores, invalid)
    report[0]["scores"] = [not report[0]["scores"][0]]
    with pytest.raises(ValueError):
        screen.recovery_gate(misses, scores, report)


def test_seven_then_four_same_run(tmp_path):
    trial = screen.Screen(tmp_path)
    trial.all_rows = [{"id": i} for i in range(11)]
    trial.misses = trial.all_rows[:7]
    trial.retention = trial.all_rows[7:]
    meta = {"retention_unlocked": False, "archive_sha256": {"0": "abc"}}
    with (
        patch.object(trial, "verify_screen", return_value={"check_retention": True}),
        patch.object(
            screen.rm,
            "freeze",
            return_value=(trial.retention, {"archive_sha256": {"10": "def"}}),
        ) as freeze,
    ):
        rows = trial.followup(tmp_path, meta, None, {"taskRows": []})
        assert rows == trial.retention and meta["total_questions"] == 11
        assert meta["archive_sha256"] == {"0": "abc", "10": "def"}
        assert trial.followup(tmp_path, meta, None, {}) == []
        freeze.assert_called_once_with(tmp_path, tmp_path, trial.retention, write=True)


def test_no_retention_inputs_until_passed(tmp_path):
    trial = screen.Screen(tmp_path)
    with (
        patch.object(trial, "verify_screen", return_value={"check_retention": False}),
        patch.object(screen.rm, "freeze") as freeze,
    ):
        assert not trial.followup(
            tmp_path, {"retention_unlocked": False}, None, {"taskRows": []}
        )
        freeze.assert_not_called()
    lab = Runs(tmp_path)
    name = "concept-subspaces-lab-websearch-example"
    with patch("subprocess.Popen") as start:
        lab.launch_search(name, matrix_from="source", independent_entities=True)
        cmd = start.call_args.args[0]
        assert (
            "experiments.concept_subspaces.run_entity_screen" in cmd
            and "--matrix-gate" not in cmd
        )
        start.assert_called_once()
    atomic_json(
        tmp_path / name / "manifest.json", {"status": "complete", "kind": "websearch"}
    )
