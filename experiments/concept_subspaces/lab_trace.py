"""Append-only experiment events and cooperative control at operation boundaries."""

import json
import math
import os
import re
import time
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from pathlib import Path

from constraint_memory.polza import (
    ChatRefused,
    EmbeddingRefused,
    PolzaClient,
    ProviderError,
)
from constraint_memory.secrets import redact


class LabStopped(Exception):
    pass


def json_default(value):
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, set):
        return sorted(value, key=str)
    return str(value)


def json_object(value):
    return redact(json.loads(json.dumps(value, ensure_ascii=False, default=json_default)))


def read_json(path, default=None):
    for attempt in range(5):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return default
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.02)


def atomic_json(path, value):
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    for attempt in range(5):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.02)


class LabTrace:
    def __init__(self, directory: Path, control: Path | None = None, state_path: Path | None = None):
        self.timeline = directory / "timeline.jsonl"
        self.control = control
        self.state_path = state_path or (control.with_suffix(".state.json") if control else None)
        self.sequence = 0
        self.last_step = None

    def resume(self):
        """Continue numbering after the last complete event written by an exited worker."""
        if not self.timeline.exists():
            return
        with self.timeline.open("r+b") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    stream.truncate(offset)
                    break
                self.sequence = json.loads(line)["seq"]

    def emit(self, kind, title, **data):
        self.sequence += 1
        row = {"seq": self.sequence, "at": datetime.now(UTC).isoformat(), "kind": kind,
               "title": title, "data": json_object(data)}
        with self.timeline.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        return self.sequence

    def before(self, operation, *, category=None, **details):
        if self.control is None:
            return
        sequence = self.emit("checkpoint", operation, category=category, **details)
        waiting = None
        while True:
            command = read_json(self.control, {"mode": "pause", "revision": 0})
            mode = command["mode"]
            revision = command["revision"]
            if mode == "stop":
                self.emit("control", "Stopped at checkpoint", operation=operation, checkpoint=sequence)
                self._status("stopped", operation, sequence, revision)
                raise LabStopped(operation)
            passes_breakpoint = mode == "run_to" and (category != command["target"] or sequence == command.get("skip"))
            if mode == "run" or passes_breakpoint or (mode == "step" and revision != self.last_step):
                if mode == "step":
                    self.last_step = revision
                if waiting is not None:
                    self.emit("control", "Continued from checkpoint", operation=operation, checkpoint=sequence)
                self._status("executing_step" if mode == "step" else "running", operation, sequence, revision)
                return
            if waiting != revision:
                self._status("paused", operation, sequence, revision)
                self.emit("control", "Paused at checkpoint", operation=operation, checkpoint=sequence)
                waiting = revision
            time.sleep(0.15)

    def _status(self, status, operation, sequence, revision):
        atomic_json(self.state_path, {"status": status, "operation": operation,
                                      "checkpoint": sequence, "revision": revision})


class LabPolzaClient(PolzaClient):
    """Trace the exact completion payload and returned data without HTTP headers."""

    def __init__(self, *, trace, transient_retries=0, persistent_backoff=False, **kwargs):
        super().__init__(**kwargs)
        self.trace = trace
        self.call_sequence = None
        self.persistent_backoff = persistent_backoff
        self.transient_retries = transient_retries
        self._recovered_attempts = set()

    def _check_budget(self, messages, output_cap, tools=None):
        if self.max_total_tokens == math.inf and self.max_cost_rub is None and self._recovered_attempts:
            unknown = [record for record in self.records if record.get("group_id") == self.group_id
                       and record.get("total_tokens") is None]
            if unknown and all(id(record) in self._recovered_attempts for record in unknown):
                return  # No aggregate cap is configured. Preserve unknown usage in the ledger.
        super()._check_budget(messages, output_cap, tools)

    def complete(self, *args, **kwargs):
        return self._with_retries(super().complete, *args, **kwargs)

    def _with_retries(self, send, *args, **kwargs):
        retries = 0
        unavailable = 0
        retried_refusal = False
        while True:
            self.call_sequence = None
            records_before = len(self.records)
            try:
                return send(*args, **kwargs)
            except ProviderError as error:
                failed = self.records[-1] if len(self.records) > records_before else {}
                message = str(error)
                retryable = re.match(r"Polza (?:returned|public transport warmup returned) HTTP (?:429|499|500|502|503|504)\b", message) or message.startswith((
                    "Polza network request failed",
                    "Polza completion stream failed",
                    "Polza returned an invalid JSON response",
                ))
                if isinstance(error, ChatRefused) or (
                    isinstance(error, EmbeddingRefused) and failed.get("operation") == "search-embedding"
                ):
                    if retried_refusal:
                        raise
                    # Explicit access and content denials stop. An unspecified
                    # refusal is only retried once on a previously working model.
                    retryable = error.reason in {"rate limit", "temporary outage"}
                    if isinstance(error, EmbeddingRefused) and error.reason == "unspecified":
                        retryable = any(row.get("operation") == "search-embedding"
                                        and row.get("model") == failed.get("model")
                                        and row.get("request_status") == "completed"
                                        for row in self.records[:records_before])
                    retried_refusal = True
                # A connection loss between 503s must not exhaust the short retry
                # budget. Keep malformed streams, validation and billing errors bounded.
                persistent = self.persistent_backoff and (
                    re.match(r"Polza (?:returned|public transport warmup returned) HTTP (?:429|502|503|504)\b", message)
                    or message.startswith("Polza network request failed")
                    or re.match(r"Polza completion stream failed \((?:read_failed|truncated|provider_error)\)", message)
                )
                if (not persistent and retries >= self.transient_retries) or not retryable or failed.get("request_status") != "failed":
                    raise
                if persistent:
                    delay = min(300, 10 * 2 ** min(unavailable, 5))
                    unavailable += 1
                else:
                    delay = 10 * 2 ** retries
                    retries += 1
                self._discard_connection()
                self._recovered_attempts.add(id(failed))
                self.trace.emit("error", "Retrying transient Polza failure", request=self.call_sequence,
                                request_id=error.request_id, operation=failed["operation"],
                                error=message, retry=unavailable if persistent else retries, delay_seconds=delay,
                                previous_billing_known=failed["cost_rub"] is not None)
                self.trace.before("Retry Polza request", category="model", request=self.call_sequence)
                if persistent and self.trace.control:
                    deadline = time.monotonic() + delay
                    while (remaining := deadline - time.monotonic()) > 0:
                        if read_json(self.trace.control, {"mode": "pause"}).get("mode") != "run":
                            self.trace.before("Waiting to retry Polza request", category="model")
                        time.sleep(min(1, remaining))
                else:
                    time.sleep(delay)

    def _request(self, method, path, payload=None, authenticated=True):
        if method != "POST" or path != "/chat/completions":
            return super()._request(method, path, payload, authenticated)
        scope = {"group": self.group_id, "turn": self.traveler, "operation": self.operation}
        self.call_sequence = self.trace.emit("prompt", "Polza completion request", scope=scope, payload=payload)
        self.trace.before("Send model request", category="model", request=self.call_sequence, scope=scope)
        try:
            response = super()._request(method, path, payload, authenticated)
        except Exception as error:
            self.trace.emit("error", "Polza request failed", request=self.call_sequence,
                            scope=scope, error=str(error))
            raise
        self.trace.emit("response", "Polza completion response", request=self.call_sequence,
                        scope=scope, response=response)
        return response

    def system_one(self, payload):
        previous = self.call_sequence
        self.call_sequence = None
        try:
            return self._with_retries(super().system_one, payload)
        finally:
            self.call_sequence = previous

    def _record_usage(self, record):
        if (record.get("operation") == "search-embedding" and record.get("request_status") == "failed"
                and record.get("cost_rub") is None
                and record.get("error", "").startswith("Polza network request failed (")
                and record["error"].endswith("; safe connection retries exhausted")):
            record.update(request_sent=False, billing_status="not_sent", total_tokens=0, cost_rub=0)
        super()._record_usage(record)
        self.trace.emit("usage", "Provider usage", request=self.call_sequence, **record)

    def _transport_event(self, values):
        super()._transport_event(values)
        self.trace.emit("transport", "Polza transport", request=self.call_sequence, **values)
