import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from . import candidate_matrix as cm
from . import run_websearch as runner
from .lab_server import Runs
from .lab_trace import atomic_json, read_json
from .run_matrix import MATCH, check_match, gate, rescore
from .websearch_matrix import MatrixReader
from .websearch_replay import snapshot_hash


def test_joint_gate():
    prior = range(4)
    cohort = range(11)
    assert not gate(prior, range(6), cohort)["qualified"]
    assert not gate(prior, range(1, 11), cohort)["qualified"]
    assert not gate(prior, [0, 1, 2, 3, 4, 5, 5], cohort)["qualified"]
    assert gate(prior, range(7), cohort)["qualified"]
    with pytest.raises(ValueError):
        gate(prior, range(7), range(10))
    with pytest.raises(ValueError):
        gate(prior, range(12), cohort)


def test_refuse_incomplete_and_route_drift(tmp_path):
    atomic_json(tmp_path / "manifest.json", {"status": "blocked"})
    with pytest.raises(ValueError):
        rescore(tmp_path, [], Mock())
    baseline = dict.fromkeys(MATCH, "same")
    for field in MATCH:
        with pytest.raises(ValueError):
            check_match(baseline, {**baseline, field: "different"})


@pytest.mark.parametrize(
    "phase,mode,exit_code,qualified,start",
    [
        ("complete", "run", 0, True, True),
        ("complete", "run", 0, False, False),
        ("complete", "stop", 0, True, False),
        ("complete", "pause", 0, True, False),
        ("complete", "run", 1, True, False),
        ("blocked", "run", 0, True, False),
    ],
)
def test_auto_advance(tmp_path, phase, mode, exit_code, qualified, start):
    lab = Runs(tmp_path)
    name = "concept-subspaces-lab-websearch-trial"
    (tmp_path / name).mkdir()
    lab.children[name] = Mock()
    lab.children[name].wait.return_value = exit_code
    atomic_json(lab.control_path(name), {"mode": mode})
    atomic_json(tmp_path / name / "manifest.json", {"status": phase})
    atomic_json(tmp_path / name / "gate.json", {"qualified": qualified})
    with patch.object(lab, "launch_search") as launch:
        lab.follow_matrix(name, "original", "fresh")
        assert launch.call_count == int(start)


def test_grounding_and_conflict():
    raw = {
        "requirements": ["sealed", "portable", "fabricated"],
        "candidates": [
            {"name": n, "origin": i, "probe": "x"}
            for n, i in [("Iris", "p1"), ("Iris", "p2"), ("Ghost", "p2")]
        ],
    }
    sources = {"p1": "Iris is sealed", "p2": "Iris is fixed"}
    board = cm.plan("Find sealed portable units", sources, raw)
    assert len(board["subjects"]) == len(board["requirements"]) == 2

    def mark(pid, r="r1", status="support"):
        return {"passage": pid, "candidate": "p", "status": status, "requirement": r}

    raw = {
        "marks": [
            mark("p1"),
            mark("p1"),
            mark("snippet", "F"),
            mark("p2", "r2", "conflict"),
        ],
        "issue": "",
        "probe": "",
    }

    def judge(q, c, items, **kwargs):
        return dict.fromkeys(items, 0.9)

    report = cm.assess(
        "Find sealed portable units",
        board,
        sources,
        lambda *a: raw,
        judge,
        {"subject": "Iris", "answer": "unit"},
    )
    assert len(report["marks"]) == 3
    assert report["rows"]["p"]["supported"] == 1
    assert report["rows"]["p"]["cells"] == {"F": "?", "r1": "+p1", "r2": "-p2"}
    assert "Contradicted" in cm.weakness(report)
    assert cm.conforms(raw, cm.CHECK) and not cm.conforms(
        {"marks": [{}], "issue": "", "probe": ""}, cm.CHECK
    )


def test_frozen_actor_and_restore(tmp_path):
    control = tmp_path / "control"
    atomic_json(control, {"mode": "run", "revision": 1})
    mon = runner.Monitor(tmp_path, control)
    folder = tmp_path / "task-2"
    folder.mkdir()
    query = "Which unit is sealed and portable?"
    archive = {
        "entries": {
            "7:0": {
                "kind": "source",
                "docid": "7",
                "text": "Iris is sealed",
                "turn": 0,
            },
            "l1": {"kind": "lead", "docid": "8", "text": "Vega is portable", "turn": 0},
        },
        "docs": {"7": "Iris is sealed"},
        "turns": 1,
    }
    atomic_json(folder / "archive.json", archive)
    atomic_json(folder / "indexed-recall.json", {"discovery": {"7:0": 0.8}})
    row = {
        "id": 2,
        "questions": [query],
        "answers": ["SCORER_ONLY"],
        "snapshot": {"query": query, "context": "v2"},
    }
    env = Mock()
    env.search.return_value = json.dumps([{"docid": "9", "snippet": "Vega"}])
    env.get_document.side_effect = lambda doc: json.dumps(
        {"docid": doc, "text": "Vega is sealed and portable."}
    )
    scorer = SimpleNamespace(
        extract_exact_answer=str,
        normalize_answer=str,
        _split_gold_alternatives=lambda s: [s],
        answer_matches=lambda x, y: x == y,
    )
    moves = iter(["open:8", "check_candidate", "open:9", "finish:9:0"])

    def reply(messages, **kwargs):
        assert "SCORER_ONLY" not in str(messages)
        data = json.loads(messages[-1]["content"])
        if "inventory" in data:
            value = {
                "requirements": ["sealed", "portable"],
                "candidates": [
                    {"name": "Vega", "origin": "l1", "probe": "Vega details"}
                ],
            }
        elif "subjects" in data:
            marks = []
            if "p" in data["subjects"]:
                marks = [
                    {
                        "candidate": "p",
                        "requirement": r,
                        "status": "support",
                        "passage": "9:0",
                    }
                    for r in ("r1", "r2", "F")
                ]
            value = {"marks": marks, "probe": "", "issue": ""}
        else:
            assert data["PCMS"] == "v2" and "l1" not in data["passages"]
            choice = next(moves)
            assert choice in data["choices"]
            value = {
                "choice": choice,
                "value": "Vega",
                "candidate": "Vega",
                "note": "",
                "passages": [],
                "next_query": "new clue",
                "test": "portable",
                "fit": "supported",
            }
        return {"choices": [{"message": {"content": json.dumps(value)}}]}

    client = Mock()
    client.complete.side_effect = reply

    def judge(q, c, items, **kwargs):
        return dict.fromkeys(items, 0.95)

    with (
        patch.object(runner, "client_for", return_value=nullcontext(client)),
        patch.object(runner, "JevRelevance", return_value=judge),
    ):
        runner.run_task(
            row,
            mon,
            {},
            scorer,
            env,
            Mock(),
            candidate_check=True,
            matrix=True,
            persistent_subspaces=True,
            archive_hash=snapshot_hash(archive),
        )
    saved = read_json(folder / "step-0.json")
    assert saved["answer"] == "Vega" and not saved["history"][-1]["review"]["blocked"]
    assert read_json(folder / "archive.json") == archive
    analyst = Mock()
    recovered = MatrixReader(
        folder, query, Mock(), Mock(), snapshot_hash(archive), analyst, 0
    )
    recovered.initialize({})
    analyst.run.assert_not_called()
    with pytest.raises(ValueError):
        recovered.seed({})
    action = {
        "review_input": {"subject": "Iris", "answer": "unsupported", "passages": {}},
        "citations": [],
        "argument": "unsupported",
        "action": "finish",
    }
    recovered.ask = lambda *a: {
        "marks": [],
        "issue": "missing proof",
        "probe": "different query",
    }
    recovered.review(saved, action, 6)
    assert action["action"] == "search" and action["review"]["blocked"]
