"""Regression tests for live progress updates on Windows."""

import os
import threading
from unittest.mock import patch

import pytest

from . import lab_fresh_worker as lab
from . import run_websearch
from .lab_trace import atomic_json, read_json


@pytest.mark.skipif(os.name != "nt", reason="Windows rename lock")
def test_windows_progress_retries_while_reader_closes(tmp_path):
    path = tmp_path / "progress.json"
    atomic_json(path, {"questions": 8})
    with open(path, "rb") as reader:
        release = threading.Timer(0.35, reader.close)
        release.start()
        try:
            lab.publish(path, {"questions": 9})
        finally:
            release.join()
    assert read_json(path) == {"questions": 9}
    assert not list(tmp_path.glob("*.tmp"))


def test_persistent_display_lock_cannot_drop_results_or_hide_other_errors(tmp_path):
    locked = PermissionError("locked")
    locked.winerror = 5
    with patch.object(lab, "atomic_json", side_effect=locked) as write, patch.object(lab.time, "sleep"):
        lab.publish(tmp_path / "progress.json", {})
        assert write.call_count == 7
        for name in ("results.json", "manifest.json", "search-summary.json", "step-2.json"):
            with pytest.raises(PermissionError):
                lab.publish(tmp_path / name, {})
        assert write.call_count == 11
        write.side_effect = PermissionError("unrelated")
        with pytest.raises(PermissionError):
            lab.publish(tmp_path / "progress.json", {})


def test_scoped_launcher_restores_writer_after_error():
    def worker():
        assert run_websearch.atomic_json is lab.publish
        raise RuntimeError("interruption")

    with patch.object(lab.run_linked_fresh, "main", side_effect=worker), pytest.raises(RuntimeError):
        lab.main()
    assert run_websearch.atomic_json is atomic_json
