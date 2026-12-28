from concurrent.futures import ThreadPoolExecutor
import json
import math
import time

import pytest

from constraint_memory.polza import ProviderError

from .lab_server import Runs, event_batch
from .lab_trace import LabPolzaClient, LabStopped, LabTrace, atomic_json, read_json
from .run_travel_benchmark import summarize


def test_websearch_key_is_a_dashboard_asset_outside_experiments(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from . import run_websearch, websearch_env
    from .lab_websearch_gold import export_gold

    runs = Runs(tmp_path)
    name = "concept-subspaces-lab-websearch-test"
    case = tmp_path / name
    case.mkdir()
    atomic_json(case / "manifest.json", {"kind": "websearch", "status": "complete"})
    before = runs.list()
    monkeypatch.setattr(run_websearch, "dataset", lambda: [
        {"id": 8, "questions": ["Earlier question?", "Which planet?"],
         "answers": ["explanation|Juno", "explanation|Vénus"]},
    ])
    monkeypatch.setattr(websearch_env, "load_source", lambda: SimpleNamespace(
        extract_exact_answer=lambda text: text.split("|")[1],
    ))
    export_gold(tmp_path)
    assert runs.list() == before
    assert [f["path"] for f in runs.files(name)] == ["manifest.json"]
    key = read_json(runs.file("concept-subspaces-references", "websearch.json"))
    assert key == {
        "dataset_sha256": websearch_env.DATA_SHA,
        "search_env_sha256": websearch_env.ENV_SHA,
        "answers": {"8": ["Juno", "Vénus"]},
        "final_questions": {"8": "Which planet?"},
    }


def wait_for_state(path, status, operation):
    until = time.monotonic() + 4
    while time.monotonic() < until:
        state = read_json(path, {})
        if state.get("status") == status and state.get("operation") == operation:
            return
        time.sleep(0.03)
    pytest.fail(f"Worker did not reach {status} at {operation}")


def test_restarted_lab_recovers_scores_written_before_summary(tmp_path):
    run = "concept-subspaces-lab-benchmark-interrupted"
    folder = tmp_path / run
    case = folder / "group-002" / "attempt-1"
    for arm in ("mage", "pcms"):
        (case / arm).mkdir(parents=True)
    atomic_json(folder / "manifest.json", {"status": "running", "conditions": ["mage", "pcms"]})
    row = {"group": 2, "partition": "dev", "travelers": 2, "attempt": 1, "status": "running"}
    atomic_json(folder / "benchmark.json", {"groups": [row]})
    atomic_json(case / "pcms" / "result.json", {"task_success": False, "sub_successes": [1, 0]})
    (case / "pcms" / "usage.jsonl").write_bytes(b'{"request_status":"completed","total_tokens":12,"cost_rub":0.5}\n{"')

    assert Runs(tmp_path).benchmark(run)["groups"] == [row]
    atomic_json(case / "mage" / "result.json", {"task_success": True, "sub_successes": [1, 1]})
    recovered = Runs(tmp_path).benchmark(run)
    assert recovered["groups"][0]["status"] == "complete"
    pcms = recovered["splits"]["all"]["arms"]["pcms"]
    assert (pcms["travelers_passed"], pcms["travelers_scored"], pcms["tokens"]) == (1, 2, 12)
    assert pcms["unknown_cost"] == 1
    assert recovered["splits"]["dev"]["paired"] == 1
    assert read_json(folder / "benchmark.json")["groups"] == [row]


def test_pause_step_resume_and_stop_at_boundaries(tmp_path):
    control = tmp_path / "control.json"
    trace = LabTrace(tmp_path, control)
    actions = []
    atomic_json(control, {"mode": "pause", "revision": 0})

    def execute():
        for action in ("one", "two", "three"):
            trace.before(action)
            actions.append(action)
            if action == "two":
                while read_json(control)["mode"] == "run":
                    time.sleep(0.01)

    with ThreadPoolExecutor() as pool:
        worker = pool.submit(execute)
        try:
            wait_for_state(trace.state_path, "paused", "one")
            assert actions == []
            atomic_json(control, {"mode": "step", "revision": 1})
            wait_for_state(trace.state_path, "paused", "two")
            assert actions == ["one"]
            atomic_json(control, {"mode": "run", "revision": 2})
            wait_for_state(trace.state_path, "running", "two")
            atomic_json(control, {"mode": "pause", "revision": 3})
            wait_for_state(trace.state_path, "paused", "three")
            assert actions == ["one", "two"]
        finally:
            atomic_json(control, {"mode": "stop", "revision": 4})
        with pytest.raises(LabStopped):
            worker.result(timeout=4)


def test_trace_correlates_actual_model_payload_response_and_usage(tmp_path):
    trace = LabTrace(tmp_path)
    calls = []

    def transport(method, path, payload):
        calls.append(payload)
        return {"id": "call1", "model": "qwen/qwen3.6-27b", "choices": [{"message": {"content": "OK"}}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 2}}

    with LabPolzaClient(trace=trace, api_key="pza_demo_secret", transport=transport) as client:
        client.complete([{"role": "user", "content": "visible prompt"}])
    raw = trace.timeline.read_text(encoding="utf-8")
    rows = list(map(json.loads, raw.splitlines()))
    assert [row["kind"] for row in rows] == ["prompt", "response", "usage"]
    assert rows[0]["data"]["payload"] == calls[0]
    assert rows[1]["data"]["request"] == rows[2]["data"]["request"] == rows[0]["seq"]
    assert "pza_demo_secret" not in raw


def test_interrupted_stream_retries_reset_for_every_completion(tmp_path, monkeypatch):
    monkeypatch.setattr("experiments.concept_subspaces.lab_trace.time.sleep", lambda delay: None)
    trace = LabTrace(tmp_path)
    attempts = []

    def transport(method, path, payload):
        attempts.append(payload)
        if len(attempts) % 4:
            raise ProviderError("Polza completion stream failed (read_failed)", request_sent=True, request_id="lost")
        return {"id": "new", "model": "qwen/qwen3.6-27b", "choices": [{"message": {"content": "OK"}}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 2}}

    with LabPolzaClient(trace=trace, api_key="pza_demo_secret", transport=transport,
                        transient_retries=3, max_total_tokens=math.inf, max_cost_rub=None) as client:
        for prompt in ("first prompt", "second prompt"):
            assert client.complete([{"role": "user", "content": prompt}])["id"] == "new"
        assert [record["request_status"] for record in client.records] == (["failed"] * 3 + ["completed"]) * 2
        assert client.records[0]["billing_status"] == "unknown_after_failed_request"
    assert attempts == [attempts[0]] * 4 + [attempts[4]] * 4
    rows = list(map(json.loads, trace.timeline.read_text(encoding="utf-8").splitlines()))
    assert len([row for row in rows if row["kind"] == "prompt"]) == 8
    assert [row["data"]["delay_seconds"] for row in rows
            if row["title"] == "Retrying transient Polza failure"] == [10, 20, 40] * 2


def test_transient_retries_keep_unknown_usage_and_retry_same_request(tmp_path, monkeypatch):
    monkeypatch.setattr("experiments.concept_subspaces.lab_trace.time.sleep", lambda delay: None)
    attempts = []

    def transport(method, path, payload):
        attempts.append(payload)
        if len(attempts) == 1:
            raise ProviderError("Polza returned HTTP 503 for /api/v1/chat/completions")
        if len(attempts) == 2:
            raise ProviderError("Polza completion stream failed (provider_error)", request_sent=True)
        return {"id": "ok", "model": "qwen/qwen3.6-27b", "choices": [{"message": {"content": "OK"}}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 2}}

    with LabPolzaClient(trace=LabTrace(tmp_path), api_key="pza_demo_secret", transport=transport,
                        transient_retries=2, max_total_tokens=math.inf, max_cost_rub=None) as client:
        assert client.complete([{"role": "user", "content": "Continue"}])["id"] == "ok"
        assert [record["request_status"] for record in client.records] == ["failed", "failed", "completed"]
        assert all(record["cost_rub"] is None for record in client.records[:2])
    assert attempts[0] == attempts[1] == attempts[2]


@pytest.mark.parametrize(("status", "expected_attempts"), [(503, 4), (499, 4), (401, 1)])
def test_jev_retries_transient_failures_and_propagates_exhaustion(tmp_path, monkeypatch, status, expected_attempts):
    monkeypatch.setattr("experiments.concept_subspaces.lab_trace.time.sleep", lambda delay: None)
    attempts = []
    payload = {"model": "typesafe/jev", "state": {}, "questions": {}}

    def transport(method, path, body):
        attempts.append((method, path, body))
        raise ProviderError(f"Polza returned HTTP {status} for /api/v1/systemone")

    with LabPolzaClient(trace=LabTrace(tmp_path), api_key="pza_demo_secret", transport=transport,
                        transient_retries=3) as client:
        with pytest.raises(ProviderError, match=f"HTTP {status}"):
            client.system_one(payload)
        assert [row["request_status"] for row in client.records] == ["failed"] * expected_attempts
    assert attempts == [("POST", "/systemone", payload)] * expected_attempts


def test_provider_failure_counts_usage_but_does_not_count_as_an_accuracy_loss():
    rows = {
        1: {"status": "complete", "travelers": 2,
            "pcms": {"task_success": True, "sub_successes": [1, 1]}},
        2: {"status": "failed", "failure_kind": "provider", "travelers": 3,
            "pcms": {"usage": {"requests": 4, "failed": 4, "unknown_cost": 4}}},
    }
    partitions = {"all": [1, 2], "dev": [1, 2], "validation": [], "holdout": []}
    all_groups = summarize(rows, partitions, ["pcms"])["all"]
    assert (all_groups["planned"], all_groups["paired"], all_groups["provider_unscored"]) == (2, 1, 1)
    arm = all_groups["arms"]["pcms"]
    assert (arm["groups_passed"], arm["travelers_passed"], arm["travelers_scored"]) == (1, 2, 2)
    assert arm["average_group_progress"] == 1
    assert (arm["requests"], arm["unknown_cost"]) == (4, 4)


def test_breakpoint_skips_current_match_and_pauses_before_next_match(tmp_path):
    control = tmp_path / "control.json"
    trace = LabTrace(tmp_path, control)
    actions = []
    atomic_json(control, {"mode": "pause", "revision": 0})

    def execute():
        for operation, category in (("first", "model"), ("middle", "memory"), ("second", "model")):
            trace.before(operation, category=category)
            actions.append(operation)

    with ThreadPoolExecutor() as pool:
        worker = pool.submit(execute)
        try:
            wait_for_state(trace.state_path, "paused", "first")
            skip = read_json(trace.state_path)["checkpoint"]
            atomic_json(control, {"mode": "run_to", "revision": 1, "target": "model", "skip": skip})
            wait_for_state(trace.state_path, "paused", "second")
            assert actions == ["first", "middle"]
        finally:
            atomic_json(control, {"mode": "stop", "revision": 2})
        with pytest.raises(LabStopped):
            worker.result(timeout=4)


def test_partial_timeline_line_is_read_after_flush(tmp_path):
    trace = LabTrace(tmp_path)
    trace.emit("run", "Ready")
    first = event_batch(trace.timeline, 0)
    with trace.timeline.open("ab") as stream:
        stream.write(b'{"seq":2,"at":"now","kind":"run","title":"Done","data":{}}')
    assert event_batch(trace.timeline, first["next"]) == {"events": [], "next": first["next"]}
    with trace.timeline.open("ab") as stream:
        stream.write(b"\n")
    assert event_batch(trace.timeline, first["next"])["events"][0]["title"] == "Done"


def test_previous_run_files_are_read_only_and_confined_to_run_directory(tmp_path):
    runs = Runs(tmp_path)
    name = "concept-subspaces-previous"
    folder = tmp_path / name
    folder.mkdir()
    (folder / "manifest.json").write_text('{"status":"running"}')
    (tmp_path / "external.json").write_text("{}")
    assert runs.describe(name)["managed"] is False
    with pytest.raises(ValueError, match="read-only"):
        runs.command(name, "stop")
    with pytest.raises(FileNotFoundError):
        runs.file(name, "../external.json")

def test_checkpoint_retry_delays_are_bounded_and_only_extended_for_transient_pcms_provider_failures():
    from .run_travel_benchmark import checkpoint_retry_delay
    error = "Polza returned HTTP 503 for /api/v1/systemone"
    assert [checkpoint_retry_delay(error, "provider", i, True) for i in range(4)] == [60, 300, 900, None]
    assert checkpoint_retry_delay(error, "provider", 1, False) is None
    assert checkpoint_retry_delay("HTTP 401", "provider", 0, True) is None
    assert checkpoint_retry_delay("router validation failed", None, 0, True) is None

def test_persistent_mixed_outage_retries_one_decision_with_billing_history(tmp_path, monkeypatch):
    waits, attempts = [], []
    monkeypatch.setattr("experiments.concept_subspaces.lab_trace.time.sleep", waits.append)
    failures = [
        "Polza network request failed (TimeoutError); safe connection retries exhausted",
        "Polza returned HTTP 503 for /api/v1/chat/completions",
        "Polza completion stream failed (read_failed)",
        "Polza completion stream failed (truncated)",
        "Polza completion stream failed (provider_error): Polza stream returned a provider error",
        "Polza network request failed (ConnectionResetError)",
        "Polza completion stream failed (provider_error)",
    ]

    def transport(method, path, body):
        attempts.append(json.dumps(body, sort_keys=True))
        if failures:
            message = failures.pop(0)
            raise ProviderError(message, request_sent="network" not in message)
        return {"id": "ok", "model": "qwen/qwen3.6-27b", "choices": [{"message": {"content": "OK"}}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 2}}

    with LabPolzaClient(trace=LabTrace(tmp_path), api_key="test", transport=transport,
                        transient_retries=3, persistent_backoff=True, max_total_tokens=math.inf,
                        max_cost_rub=None) as client:
        assert client.complete([{"role": "user", "content": "choose"}])["id"] == "ok"
        assert [r["request_status"] for r in client.records] == ["failed"] * 7 + ["completed"]
        assert client.records[0]["billing_status"] == "not_sent"
        assert client.records[4]["billing_status"] == "unknown_after_failed_request"
    assert len(set(attempts)) == 1
    assert waits == [10, 20, 40, 80, 160, 300, 300]


@pytest.mark.parametrize(("error", "count"), [
    ("Polza returned HTTP 401", 1), ("Polza returned HTTP 402", 1),
    ("Polza returned HTTP 400", 1), ("Polza completion stream failed (invalid_stream)", 4),
])
def test_persistent_mode_does_not_loop_on_permanent_failures(tmp_path, monkeypatch, error, count):
    monkeypatch.setattr("experiments.concept_subspaces.lab_trace.time.sleep", lambda delay: None)
    attempts = []

    def transport(method, path, body):
        attempts.append(body)
        assert len(attempts) <= count
        raise ProviderError(error, request_sent=False)

    with LabPolzaClient(trace=LabTrace(tmp_path), api_key="test", transport=transport,
                        transient_retries=3, persistent_backoff=True) as client:
        with pytest.raises(ProviderError):
            client.complete([{"role": "user", "content": "choose"}])
    assert len(attempts) == count


@pytest.mark.parametrize(("body", "attempts"), [
    (b"{}", 1), (b"temporarily unavailable", 2), (b"rate limit", 2),
    (b"permission denied", 1), (b"moderation", 1),
])
def test_chat_refusal_limits_retries_to_transient_responses(tmp_path, monkeypatch, body, attempts):
    from constraint_memory.polza import ChatRefused
    waits, calls = [], []
    monkeypatch.setattr("experiments.concept_subspaces.lab_trace.time.sleep", waits.append)

    def transport(method, path, payload):
        calls.append(json.dumps(payload, sort_keys=True))
        assert len(calls) <= attempts
        raise ChatRefused(path, body)

    with LabPolzaClient(trace=LabTrace(tmp_path), api_key="test", transport=transport,
                        transient_retries=3, persistent_backoff=True, max_total_tokens=math.inf,
                        max_cost_rub=None) as client:
        with pytest.raises(ChatRefused):
            client.complete([{"role": "user", "content": "choose"}])
        assert len(calls) == attempts and len(set(calls)) == 1
        assert waits == [10] * (attempts - 1)
        assert len(client.records) == attempts
        assert all(r["request_status"] == "failed" for r in client.records)


@pytest.mark.parametrize(("body", "prior", "attempts"), [
    (b"{}", True, 2), (b"{}", False, 1), (b"temporarily unavailable", False, 2),
    (b"access denied", True, 1), (b"content_filter", True, 1), (b"<html>", True, 1),
])
def test_embedding_refusal_is_bounded(tmp_path, monkeypatch, body, prior, attempts):
    from constraint_memory.polza import EmbeddingRefused
    from .websearch_env import embed, MODEL
    calls = []
    monkeypatch.setattr("experiments.concept_subspaces.lab_trace.time.sleep", lambda _: None)

    def transport(method, path, payload):
        calls.append((method, path, payload.copy()))
        assert len(calls) <= attempts
        raise EmbeddingRefused(path, body)

    with LabPolzaClient(trace=LabTrace(tmp_path), api_key="test", transport=transport,
                        transient_retries=3, persistent_backoff=True) as client:
        if prior:
            client.records.append(dict(operation="search-embedding", request_status="completed", model=MODEL))
        with pytest.raises(EmbeddingRefused):
            client._with_retries(embed, client, "same query")
        assert calls == [("POST", "/embeddings", {"model": MODEL, "input": "same query"})] * attempts
        assert client.records[-1]["cost_rub"] is None


def test_embedding_connection_timeout_is_unbilled(tmp_path):
    from .websearch_env import embed

    def transport(*args):
        raise ProviderError("Polza network request failed (TimeoutError); safe connection retries exhausted",
                            request_sent=False)

    with LabPolzaClient(trace=LabTrace(tmp_path), api_key="test", transport=transport) as client:
        with pytest.raises(ProviderError):
            embed(client, "test")
        assert client.records[-1]["billing_status"] == "not_sent"
        assert client.records[-1]["cost_rub"] == 0


def test_network_backoff_respects_pause_and_stop(tmp_path):
    control = tmp_path / "control.json"
    atomic_json(control, {"mode": "run", "revision": 0})
    trace = LabTrace(tmp_path, control)
    attempts = []

    def transport(method, path, body):
        attempts.append(body)
        raise ProviderError("Polza network request failed (TimeoutError)", request_sent=False)

    with LabPolzaClient(trace=trace, api_key="test", transport=transport,
                        persistent_backoff=True) as client, ThreadPoolExecutor() as pool:
        worker = pool.submit(client.complete, [{"role": "user", "content": "choose"}])
        try:
            wait_for_state(trace.state_path, "running", "Retry Polza request")
            atomic_json(control, {"mode": "pause", "revision": 1})
            wait_for_state(trace.state_path, "paused", "Waiting to retry Polza request")
        finally:
            atomic_json(control, {"mode": "stop", "revision": 2})
        with pytest.raises(LabStopped):
            worker.result(timeout=4)
        assert len(attempts) == 1


@pytest.mark.parametrize("status", [429, 502, 503, 504])
def test_persistent_backoff_reuses_payload_until_jev_recovers(tmp_path, monkeypatch, status):
    waits, attempts = [], []
    monkeypatch.setattr("experiments.concept_subspaces.lab_trace.time.sleep", waits.append)
    payload = {"model": "typesafe/jev", "state": {}, "questions": {}}

    def transport(method, path, body):
        attempts.append(body)
        if len(attempts) <= 8:
            raise ProviderError(f"Polza returned HTTP {status} for /api/v1/systemone")
        return {"id": "ok", "model": "typesafe/jev", "answers": {}}

    with LabPolzaClient(trace=LabTrace(tmp_path), api_key="test", transport=transport,
                        transient_retries=3, persistent_backoff=True) as client:
        assert client.system_one(payload)["id"] == "ok"
    assert attempts == [payload] * 9
    assert waits == [10, 20, 40, 80, 160, 300, 300, 300]
