import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from .lab_server import Runs
from .lab_trace import atomic_json
from .websearch_actor import act
from .websearch_preview_intersection import PreviewIntersectionReader, intersect


def test_intersection_is_only_of_remaining_uncovered_search_winners():
    winners = [
        {"origin": k, "score": s} for k, s in (("x", 0.8), ("y", 0.7), ("z", 0.9))
    ]
    scores = {
        "first": {"opened": 1, "x": 0.2, "y": 0.1},
        "second": {"y": 0.98, "x": 0.98},
        "known": {"z": 0.99},
        "field": {"z": 0.99},
    }
    available = {"x", "y", "z"}
    choice = intersect(winners, scores, ["known"], available)
    assert choice["source"] == "x"
    assert choice["matches"]["x"]["clues"] == {"first": 0.2, "second": 0.98}
    assert "z" not in choice["matches"]
    assert not intersect(winners, scores, ["known", "first"], available)
    assert not intersect(
        winners, {"first": scores["first"]}, [], available | {"opened"}
    )
    assert not intersect([], scores, [], available)


def scenario():
    reader = PreviewIntersectionReader.__new__(PreviewIntersectionReader)
    reader.index = SimpleNamespace(
        entries={"key": {"kind": "lead", "docid": "p", "text": "Observatory log"}}
    )
    reader.docs = {"past": "previous report"}
    reader.event = Mock()
    state = {
        "queries": [],
        "seen": {},
        "docs": {"opened": "title: Index"},
        "local_winners": [{"origin": "p", "score": 0.6}],
        "lead_review": {"scores": {"year": {"p": 0.3, "past": 0.9, "opened": 0.8}}},
        "challenge": {"ranking": [{"supported_conditions": []}]},
        "pair_search": {
            "initial": {"review": {"winner": 0}},
            "exploration_checked": True,
            "done": False,
            "pairs": [{"hits": ["opened"]}, {"hits": None}],
            "follow": {"lead": "opened", "query": "Index", "hits": None},
        },
    }
    return reader, state


@pytest.mark.parametrize("start", [27, 28])
def test_resume_direct_open_and_keep_finish_slot(start):
    reader, state = scenario()
    env = Mock()
    env.get_document.side_effect = lambda key: json.dumps(
        {"docid": key, "text": "title: Station\nA telescope was installed."}
    )
    env.search.return_value = json.dumps(
        [{"docid": x, "snippet": "station news"} for x in ("p", "fresh", "overflow")]
    )
    for step in range(start, 31):
        action = reader.continuation(state, step)
        if action.get("pair_review"):
            break
        # Reconstruct the reader on a new process boundary at each tool call.
        state = json.loads(json.dumps(state))
        reader, _ = scenario()
        reader.execute(env, state, action, step, act)
    assert action.get("pair_review")
    assert list(state["docs"]) == (
        ["opened", "p", "fresh"] if start == 27 else ["opened", "p"]
    )
    assert state["pair_search"]["follow"]["hits"] == (["fresh"] if start == 27 else [])
    assert step <= 30
    assert env.search.call_count == int(start == 27)


def test_protected_or_unranked_decisions_keep_control_follow_up():
    for winner in (None, 0):
        reader, state = scenario()
        state["pair_search"]["initial"]["review"]["winner"] = winner
        state["challenge"]["ranking"][0]["supported_conditions"] = ["a", "b"]
        assert reader.next_pair(state, 27)["argument"] == "Index"
        assert "intersection" not in state["pair_search"]
        assert not state["seen"]


@pytest.mark.parametrize(
    "passed,mode,launch",
    [
        (False, "run", False),
        (True, "stop", False),
        (True, "pause", False),
        (True, "run", True),
    ],
)
def test_followup_requires_scored_pass_and_live_control(tmp_path, passed, mode, launch):
    lab = Runs(tmp_path)
    screen, fresh = (
        "concept-subspaces-lab-websearch-" + x for x in ("screen", "fresh")
    )
    folder = tmp_path / screen
    folder.mkdir()
    lab.children[screen] = Mock()
    lab.children[screen].wait.return_value = 0
    lab.launch_search = Mock()
    atomic_json(
        folder / "manifest.json",
        {
            "status": "complete",
            "preview_intersection": True,
            "replay_from": "control",
            "task_ids": [111],
        },
    )
    atomic_json(
        folder / "gate.json", {"qualified": passed, "passed": [111] if passed else []}
    )
    atomic_json(lab.control_path(screen), {"mode": mode})
    lab.follow_intersection(screen, fresh)
    assert lab.launch_search.called == launch
