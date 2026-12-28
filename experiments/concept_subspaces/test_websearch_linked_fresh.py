from unittest.mock import patch

import pytest

from .lab_server import Runs
from .lab_trace import atomic_json
from .run_linked_fresh import FLAGS, PROTOCOL, FreshLinked, rm


def prepare(tmp_path):
    control = tmp_path / "replay"
    control.mkdir()
    ids = list(range(11))
    settings = dict.fromkeys(rm.MATCH, True)
    settings.update(task_ids=ids, max_steps=30)
    config = {
        **settings,
        **dict.fromkeys(FLAGS, True),
        "status": "complete",
        "actor_protocol": PROTOCOL,
        "replay_from": "old",
        "source_sha256": {},
        "final_recall": "test",
        "verifier": "test",
        "transport_reuse": "sockets",
    }
    atomic_json(control / "manifest.json", config)
    atomic_json(
        control / "search-summary.json",
        {
            "tasks": 11,
            "blocked": [],
            "taskRows": [{"id": i, "scores": [int(i < 7)]} for i in ids],
        },
    )
    atomic_json(control / "linked-fields.json", {"passed": ids[:7]})
    manifest = {**settings, "actor_protocol": rm.V2, "source_sha256": {}}
    rows = [{"id": i, "questions": ["intermediate", "final"]} for i in ids]
    return FreshLinked(control), manifest, rows


def test_new_journals_no_frozen_inputs(tmp_path):
    trial, manifest, rows = prepare(tmp_path)
    out = tmp_path / "trial"
    out.mkdir()
    result = trial.register(out, rows, manifest)
    assert result is rows and all(
        len(r["questions"]) == 2 and "snapshot" not in r for r in result
    )
    assert not list(out.iterdir())
    assert manifest["fresh_linked"] and manifest["online_protocol"] == rm.V2
    assert manifest["retain_passes"] == list(range(7))
    assert "replay_from" not in manifest and "progress_from" not in manifest


def test_reject_changed_actor_and_cross_session_inputs(tmp_path):
    trial, manifest, rows = prepare(tmp_path)
    out = tmp_path / "trial"
    for change in (
        {"max_steps": 31},
        {"model": "alternative"},
        {"replay_from": "other"},
    ):
        with pytest.raises(ValueError):
            trial.register(out, rows, {**manifest, **change})
    with pytest.raises(ValueError):
        trial.register(out, [{**r, "snapshot": {}} for r in rows], manifest)
    trial.config["source_sha256"]["linked_fields.py"] = "changed"
    with pytest.raises(ValueError):
        trial.register(out, rows, manifest)


def test_separate_lab_launch(tmp_path):
    lab = Runs(tmp_path)
    name = "concept-subspaces-lab-websearch-fresh-test"
    with patch("subprocess.Popen") as popen:
        for conflict in (
            {"task_ids": [0]},
            {"matrix_from": "trial"},
            {"replay_from": "x"},
        ):
            with pytest.raises(ValueError):
                lab.launch_search(name, fresh_linked_from="control", **conflict)
        popen.assert_not_called()
        lab.launch_search(name, fresh_linked_from="control")
        cmd = popen.call_args.args[0]
        assert "experiments.concept_subspaces.lab_fresh_worker" in cmd
        assert cmd[-2:] == ["--fresh-linked-from", "control"]
