"""Exercise recovery without credentials, task fixtures or model requests."""

import json

import pytest

from .lab_publish_recovery import build_timeline, verify_prefix
from .lab_recover_labels import CachedIndex, CachedOnly, FLAGS, RIVAL_FLAGS, reader_flags
from .subspace_writer import WRITE
from .websearch_replay import records, snapshot_hash


def test_recovery_batch_shares_only_search_runtime(monkeypatch, tmp_path):
    from . import lab_recover_labels as lr

    checked, loaded, resumed = [], [], []
    runtime = (object(), object(), object())
    monkeypatch.setattr(lr.rm, "validate_folder", lambda root, name: tmp_path)
    monkeypatch.setattr(lr, "verified_config", lambda run, key: (None, None, {"turn": key}, {}))
    monkeypatch.setattr(lr.w, "load_env", lambda file: None)
    monkeypatch.setattr(lr.w, "read_json", lambda file: {"workers": 2})

    def check(run, key, turn):
        assert run == tmp_path and turn == key
        if key < 0:
            raise ValueError("unverified hold")
        checked.append(key)

    def load():
        loaded.append(checked[:])
        return runtime

    monkeypatch.setattr(lr, "refusal", check)
    monkeypatch.setattr(lr, "search_runtime", load)
    monkeypatch.setattr(lr, "recover", lambda name, key, runtime: resumed.append((key, name, runtime)))
    with pytest.raises(ValueError, match="distinct"):
        lr.recover_batch("trial", [1, 1])
    with pytest.raises(ValueError, match="unverified"):
        lr.recover_batch("trial", [1, -2])
    assert not loaded and not resumed
    checked.clear()
    lr.recover_batch("trial", [1, 2, 3])
    assert loaded == [[1, 2, 3]]
    assert sorted(resumed) == [(key, "trial", runtime) for key in [1, 2, 3]]


def test_refused_child_batch_reuses_real_sibling_and_finishes_only_new_sources():
    sources = {i: ("doc", f"Notes for {i}.") for i in "abcdef"}
    calls = []

    def replay(prompt, instruction, *, response_schema):
        keys = list(json.loads(prompt)["excerpts"])
        if keys == list("abcd"):
            return '{"a":'  # original truncated batch
        if keys == list("ab"):
            return json.dumps({k: [{"owner": "", "labels": ["Notes"]}] for k in keys})
        assert keys == list("cd")
        digest = snapshot_hash([{"role": "system", "content": instruction},
                                {"role": "user", "content": prompt}])
        return CachedOnly(digest).run(prompt, instruction, response_schema=response_schema)

    def continue_write(prompt, instruction, *, response_schema):
        keys = list(json.loads(prompt)["excerpts"])
        calls.append(keys)
        assert keys == response_schema["required"] == list("ef")
        return json.dumps({k: [{"owner": "", "labels": ["Notes"]}] for k in keys})

    index = CachedIndex()
    index.resume = continue_write
    patch, stats = index.prepare(sources, {}, [], replay, batch_size=4)
    index.apply(sources, patch)
    assert calls == [list("ef")]
    assert set(index.text) == set(sources)
    assert index.unavailable == list("cd")
    assert set(index.inferred) == set("abef")
    assert stats["examined"] + stats["unavailable"] == len(sources)


@pytest.mark.parametrize("restart", [False, True])
def test_second_refusal_in_same_write_preserves_cached_and_unlabeled(tmp_path, restart):
    from .lab_recover_labels import ContinuationLabels, Unavailable, w

    sources = {k: (k, "Report " + k) for k in "abcd"}
    task = tmp_path / "task-7"
    task.mkdir()
    scope = {"group": "search-7", "turn": 1, "operation": "agent"}
    timeline = tmp_path / "timeline.jsonl"
    timeline.touch()
    attempts = []

    def record(prompt):
        messages = [{"role": "system", "content": WRITE}, {"role": "user", "content": prompt}]
        failure = w.ChatRefused("/api/v1/chat/completions", b"content_filter")
        events = [
            {"seq": 1, "kind": "prompt", "title": "Polza completion request", "data": {
                "search_task": 7, "scope": scope, "payload": {"messages": messages}}},
            {"seq": 2, "kind": "error", "title": "Polza request failed", "data": {
                "search_task": 7, "scope": scope, "request": 1, "error": str(failure)}},
        ]
        timeline.write_text("".join(json.dumps(e) + "\n" for e in events))
        return failure

    class Router:
        def __init__(self):
            from types import SimpleNamespace
            self.client = SimpleNamespace(records=[], call_sequence=1, _recovered_attempts=set())

        def run(self, prompt, instruction, *, response_schema):
            key, = json.loads(prompt)["excerpts"]
            attempts.append(key)
            if key == "c":
                error = record(prompt)
                self.client.records.append({
                    "group_id": "search-7", "traveler": 1, "request_status": "failed",
                    "error": str(error), "cost_rub": None, "total_tokens": None,
                })
                raise error
            assert key == "d"
            return json.dumps({key: [{"owner": "", "labels": ["Report"]}]})

    def replay(prompt, instruction, *, response_schema):
        key, = json.loads(prompt)["excerpts"]
        if key == "b":
            raise Unavailable(["b"])
        assert key == "a"
        return json.dumps({"a": [{"owner": "", "labels": ["Report"]}]})

    if restart:
        record(json.dumps({"known": [], "excerpts": {"c": "Report c"}}))
    index = CachedIndex()
    index.continuation = ContinuationLabels(task, {"id": 7, "turn": 1}, 0, Router())
    index.resume = index.continuation.run
    patch, coverage = index.prepare(sources, {}, [], replay, batch_size=1)
    index.apply(sources, patch)
    assert set(index.text) == set(sources) and set(index.inferred) == {"a", "d"}
    assert index.unavailable == ["b", "c"] and coverage["unavailable"] == 2
    assert index.continuation.verified[0]["request"] == 1
    assert attempts == (["d"] if restart else ["c", "d"])
    client = index.continuation.router.client
    assert client._recovered_attempts == {id(row) for row in client.records}
    assert all(row["total_tokens"] is None and row["cost_rub"] is None for row in client.records)
    changed = ContinuationLabels(task, {"id": 7, "turn": 1}, 0, Router())
    with pytest.raises(RuntimeError, match="batch changed"):
        changed.run(json.dumps({"excerpts":{"c":"Other text"}}), WRITE,
                    response_schema={"properties":{"c":{}}})


def test_recovery_requires_all_registered_evidence_reader_flags():
    from .run_search_rival import EVIDENCE_PROTOCOL

    flags = dict.fromkeys(FLAGS + RIVAL_FLAGS, True)
    registration = {"actor_protocol": EVIDENCE_PROTOCOL, **flags}
    assert reader_flags(registration) == flags
    for k in flags:
        with pytest.raises(ValueError):
            reader_flags({**registration, k: False})
    with pytest.raises(ValueError):
        reader_flags({**registration, "actor_protocol": "unknown"})


def test_eligible_recovery_preserves_opening_and_final_selector():
    from .lab_recover_labels import ELIGIBLE_FLAGS
    from .run_search_rival import ELIGIBLE_RIVAL, EVIDENCE_PROTOCOL

    flags = dict.fromkeys(FLAGS + RIVAL_FLAGS + ELIGIBLE_FLAGS, True)
    registration = {"actor_protocol": ELIGIBLE_RIVAL, **flags}
    assert reader_flags(registration) == flags
    assert {"question_first", "eligible_rival", "preview_intersection"} <= flags.keys()
    for k in flags:
        with pytest.raises(ValueError):
            reader_flags({**registration, k: False})
    with pytest.raises(ValueError):
        reader_flags({**registration, "actor_protocol": EVIDENCE_PROTOCOL})


def test_review_resume_omits_only_confirmed_refusal_and_preserves_positions(tmp_path):
    from types import SimpleNamespace
    from .lab_recover_review import ia, reader_for

    spaces = [{"focus": "", "passages": {k: {"quote": "Test " + k}}} for k in "abc"]
    query = "Which name?"
    request = {"field": "name"}
    blocked = ia.blind_input(query, "name", spaces[1])[0]
    hold = {"turn": 2, "position": 1, "input_hash": snapshot_hash(blocked),
            "spaces": 3, "reason": "content restriction"}
    cls = reader_for(hold, tmp_path)
    instance = cls.__new__(cls)
    instance.query, instance.turn = query, 2
    instance.trace = SimpleNamespace(emit=lambda *a, **k: None)
    attempts = []

    def ask(policy, data, schema):
        assert policy == ia.READ
        key, = data["passages"]
        attempts.append(key)
        return {"subject": "Test", "answer": key, "value_ids": [key], "identity_ids": []}

    instance.ask = ask
    with pytest.raises(ValueError, match="inputs changed"):
        instance.read_spaces(request, [spaces[1], spaces[0], spaces[2]])
    assert not attempts
    proposals, positions = instance.read_spaces(request, spaces)
    assert attempts == ["a", "c"]
    assert positions == [0, 2]
    assert [r["answer"] for r in proposals] == attempts


def test_retain_unlabeled_text_without_losing_cached_owner():
    sources = {
        "a": ("first", "Iris has a guide."),
        "b": ("last", "A different source."),
    }
    refused = json.dumps({"known": [], "excerpts": {"b": sources["b"][1]}})
    digest = snapshot_hash(
        [{"role": "system", "content": WRITE}, {"role": "user", "content": refused}]
    )
    recovered = CachedOnly(digest)

    def label(prompt, instruction, *, response_schema):
        if "a" in json.loads(prompt)["excerpts"]:
            return json.dumps({"a": [{"owner": "Iris", "labels": ["guide"]}]})
        return recovered.run(prompt, instruction, response_schema=response_schema)

    index = CachedIndex()
    patch, stats = index.prepare(sources, {}, [], label, batch_size=4)
    assert not index.text
    index.apply(sources, patch)
    assert index.text == {k: v[1] for k, v in sources.items()}
    assert index.unavailable == ["b"] and "b" not in index.inferred
    assert "a" in index.inferred and "a" in index.spaces["guide"]
    assert (stats["new"], stats["examined"], stats["unavailable"]) == (2, 1, 1)
    with pytest.raises(ValueError, match="Unable to index source evidence"):
        CachedIndex().prepare(
            {"b": ("last", "Changed source.")}, {}, [], label, batch_size=4
        )
    with pytest.raises(ValueError, match="Another annotation"):
        recovered.run(refused, "Answer a question", response_schema={})
    with pytest.raises(ValueError, match="explicit evidence link"):
        CachedIndex().prepare(
            sources,
            {"r": {"keys": ["b"], "concepts": ["source"], "subject": None}},
            [],
            label,
            batch_size=4,
        )


def test_merge_keeps_previous_results_and_evidence_immutable(tmp_path):
    base = tmp_path / "base"
    extra = tmp_path / "recovered"
    base.mkdir()
    extra.mkdir()
    (base / "results.json").write_text('[{"turn":0}]')
    (extra / "results.json").write_text('[{"turn":0},{"turn":1}]')
    (base / "actions.jsonl").write_text('{"seq":1}\n')
    (extra / "actions.jsonl").write_text('{"seq":1}\n{"seq":2}\n')
    files = ["results.json", "actions.jsonl", "blocked.json"]
    verify_prefix(extra, base, files)
    (extra / "actions.jsonl").write_text('{"seq":2}\n')
    with pytest.raises(ValueError, match="actions.jsonl"):
        verify_prefix(extra, base, files)
    (extra / "results.json").write_text('[{"turn":1}]')
    with pytest.raises(ValueError, match="results.json"):
        verify_prefix(extra, base, files)


def test_review_merge_only_extends_interrupted_history_and_score_cache(tmp_path):
    from hashlib import sha256

    before, after = tmp_path / "before", tmp_path / "after"
    cache = "online-1/matrix-scores/overlap-checks.json"
    for folder in (before, after):
        (folder / cache).parent.mkdir(parents=True)
    step = {"prior": "context", "history": [{"step": 1}], "pending": {"review": True},
            "docs": {"file": "original"}}
    old = json.dumps(step).encode()
    (before / "step-1.json").write_bytes(old)
    hold = {"stage": "independent_review", "turn": 1, "checkpoint_sha256": sha256(old).hexdigest()}
    (before / cache).write_text(json.dumps({"identity": "scores", "scores": {"a": 0.1}}))
    (after / cache).write_text(json.dumps({"identity": "scores", "scores": {"a": 0.1, "b": 0.9}}))
    step.update(pending=None, history=[{"step": 1}, {"step": 2}])
    (after / "step-1.json").write_text(json.dumps(step))
    files = [cache, "step-1.json"]
    verify_prefix(after, before, files, hold)
    step["history"][0]["step"] = 2
    (after / "step-1.json").write_text(json.dumps(step))
    with pytest.raises(ValueError, match="step-1.json"):
        verify_prefix(after, before, files, hold)
    (after / cache).write_text(json.dumps({"identity": "scores", "scores": {"a": 0.2}}))
    with pytest.raises(ValueError, match="overlap-checks.json"):
        verify_prefix(after, before, files, hold)


def test_pending_review_hold_only_reconciles_exact_crash_after_primary_exits(tmp_path, monkeypatch):
    from filelock import FileLock
    from . import lab_recover_review as review

    manifest = {"status": "failed", "error": review.PENDING_ERROR,
                "total_tasks": 3, "total_questions": 10}
    old = {"id": 8, "remaining": 3}
    hold = {"id": 5, "remaining": 1}
    report = {"phase": "failed", "workers": [], "blocked": [old], "tasks": 1, "questions": 6}
    review.w.atomic_json(tmp_path / "progress.json", report)
    review.w.atomic_json(tmp_path / "manifest.json", manifest)
    monkeypatch.setattr(review, "review_hold", lambda run, row: hold)
    with FileLock(str(tmp_path / ".worker.lock")):
        assert not review.reconcile_hold(tmp_path, hold, hold)
    assert review.w.read_json(tmp_path / "progress.json") == report
    assert review.reconcile_hold(tmp_path, hold, hold)
    assert not review.reconcile_hold(tmp_path, hold, hold)
    assert review.w.read_json(tmp_path / "progress.json") == {
        **report, "phase": "blocked", "blocked": [old, hold]
    }


def test_second_label_hold_keeps_both_receipts_and_refuses_a_changed_answer(tmp_path):
    from hashlib import sha256
    from .lab_publish_recovery import label_receipts, visible_hold
    from .lab_recover_labels import next_write, w, ContinuationLabels

    row = {"id": 13, "questions": ["a", "b", "c", "d", "e"]}
    task = tmp_path / "task-13"
    task.mkdir()
    holds = []
    for turn, key in [(1, "x"), (3, "y")]:
        directory = task / f"online-{turn + 1}"
        directory.mkdir()
        step = task / f"step-{turn}.json"
        w.atomic_json(step, {"answer": "Answer", "history": [{"step": 1}], "pending": None})
        current = w.blocked_search(task, row, turn, chat=True)
        holds.append(current)
        w.atomic_json(directory / "delta.json", {
            "session": {"entries": {key: {"kind": "source"}}}, "memberships": {"inferred": {}}
        })
        w.atomic_json(directory / "attribution-gap.json", {
            "hold": current, "coverage": {"unavailable": 1}, "passage_ids": [key],
        })
    w.atomic_json(task / "results.json", [{}, {}, {}])
    w.atomic_json(task / "blocked.json", holds[1])
    scope = {"turn": 3}
    messages = [{"role": "system", "content": WRITE}, {"role": "user", "content": "pending"}]
    request = {"seq": 2, "kind": "prompt", "data": {
        "scope": scope, "search_task": 13, "payload": {"messages": messages}}}
    (tmp_path / "timeline.jsonl").write_text(json.dumps(request) + "\n")
    events = [
        {"title": "Polza request failed", "data": {"request": 2, "scope": scope,
            "error": "Polza returned HTTP 403 for /api/v1/chat/completions (content restriction)"}},
        {"title": "Task blocked by provider, checkpoint retained", "data": holds[1]},
    ]
    (task / "timeline.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    assert next_write(tmp_path, task, row, holds[0]) == (holds[1], 2, snapshot_hash(messages))
    # The global log includes the error AFTER the authenticated prompt.
    # It must not be interpreted as a second, unpaired refusal on restart.
    failure = dict(events[0], seq=3, kind="error", data=dict(events[0]["data"], search_task=13))
    with (tmp_path / "timeline.jsonl").open("a") as out:
        out.write(json.dumps(failure) + "\n")
    assert not ContinuationLabels(task, holds[1], 2, None).pending
    progress = {"phase": "interrupted", "blocked": []}
    assert visible_hold(task, row, progress, holds[0], 3) == holds[1]
    with (tmp_path / "timeline.jsonl").open("a") as out:
        failure["seq"], failure["data"]["request"] = 5, 4
        out.write(json.dumps(failure) + "\n")
    with pytest.raises(RuntimeError, match="Unverified refusal"):
        ContinuationLabels(task, holds[1], 2, None)
    result = {"hold": holds[0], "unlabeled": ["x", "y"]}
    assert sorted(label_receipts(task, result)) == [1, 3]
    with pytest.raises(ValueError, match="Unaccounted"):
        label_receipts(task, {**result, "unlabeled": ["x"]})
    assert sha256(step.read_bytes()).hexdigest() == holds[1]["checkpoint_sha256"]
    step.write_text("{}")
    with pytest.raises(ValueError, match="checkpoint changed|Missing"):
        visible_hold(task, row, progress, holds[0], 3)
    with pytest.raises(ValueError, match="checkpoint changed|Missing"):
        next_write(tmp_path, task, row, holds[0])
    with pytest.raises(ValueError, match="Inconsistent"):
        label_receipts(task, result)


def test_combined_timeline_maps_new_request_ids(tmp_path):
    main, other, merged = [tmp_path / p for p in ("main", "other", "combined")]
    main.write_text('{"seq":1,"data":{}}\n')
    other.write_text('{"seq":1,"data":{}}\n{"seq":2,"data":{"request":1}}\n')
    assert build_timeline(main, other, merged) == 1
    rows = list(records(merged))
    assert [r["seq"] for r in rows] == [1, 2, 3]
    assert rows[-1]["data"]["request"] == 2
