"""Offline checks for the stopped worker's targeted label retry."""
import json

import pytest

from .lab_repair_index import WRITE, truncated_pairs


@pytest.mark.parametrize(
    "change",
    ["none", "turn", "instruction", "prompt", "batch", "cap", "reason", "valid", "missing"],
)
def test_only_retry_matching_truncated_singleton(tmp_path, change):
    task = tmp_path / "test"
    (task / "memory-router").mkdir(parents=True)
    bills, calls = [], []
    for i, instruction in enumerate([WRITE, WRITE + " Use every supplied ID. Be concise."]):
        excerpts = {"a": "Example"}
        if change == "batch":
            excerpts["b"] = "Example"
        if change == "prompt" and i:
            excerpts["a"] = "Changed"
        prompt = json.dumps({"known": [], "excerpts": excerpts})
        calls.append({
            "request_id": str(i),
            "turn": int(change == "turn" and i),
            "messages": [
                {"role": "system", "content": "Other" if change == "instruction" else instruction},
                {"role": "user", "content": prompt},
            ],
            "response": '{"a":[]}' if change == "valid" and i else '{"a":[',
        })
        if not (change == "missing" and i):
            bills.append({
                "request_id": str(i),
                "finish_reason": "stop" if change == "reason" and i else "length",
                "output_cap": 1024 if change == "cap" else 768,
            })
    for path, rows in [("memory-router/author_calls.jsonl", calls), ("usage.jsonl", bills)]:
        (task / path).write_text("".join(json.dumps(row) + "\n" for row in rows))
    pairs = list(truncated_pairs(task, 0))
    assert pairs == ([(calls[-1]["messages"], ["a"], ["0", "1"])] if change == "none" else [])
