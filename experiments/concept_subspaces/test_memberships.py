import json
from unittest.mock import Mock

import pytest

from .compare_websearch import membership_use
from .jev import JevRelevance
from .lab_trace import LabTrace, atomic_json, read_json
from .memberships import prioritize
from .overlap import ABOUT, FOCUS
from .websearch_memberships import MembershipReader, audit
from .websearch_replay import snapshot_hash


def test_shared_label_can_surface_an_indirect_match():
    rows = {k: {} for k in "abcd"}
    index = {
        "focus": ["x", "y"],
        "labels": {"a": [], "b": [], "c": ["iris"], "d": ["iris"]},
        "scores": {
            "x": {"a": 1, "b": 0, "c": 0.8, "d": 0},
            "y": {"a": 0, "b": 1, "c": 0, "d": 0.8},
        },
    }
    discovery = dict.fromkeys(rows, 0.2)
    plan = prioritize(rows, index, discovery)
    assert plan["individual"] == {"x": "a", "y": "b"}
    assert plan["witnesses"] == {"x": "c", "y": "d"}
    index["scores"]["y"]["d"] = 0.5
    assert prioritize(rows, index, discovery)["shared"] is None
    del index["scores"]["x"]["b"]
    with pytest.raises(ValueError, match="incomplete"):
        prioritize(rows, index, discovery)


def test_complete_index_then_narrow_recover_and_validate(tmp_path):
    from tokenizers import Tokenizer

    from constraint_memory.config import verify_tokenizer

    from .run_live import ROOT

    tokenizer = Tokenizer.from_file(str(verify_tokenizer(ROOT)[0]))

    def measure(t):
        return len(tokenizer.encode(t, add_special_tokens=False).ids)

    rows = {
        str(i): {
            "text": f"Device {i} under inspection.",
            "docid": str(i),
            "turn": 1,
            "kind": "source",
        }
        for i in range(25)
    }
    rows["24"]["text"] = "The power supply received clearance."
    rows["lead"] = {"text": "Certifier", "docid": "24", "kind": "lead", "turn": 0}
    archive = {"entries": rows, "docs": {}}
    atomic_json(tmp_path / "archive.json", archive)
    trace = LabTrace(tmp_path)
    client = Mock()
    scored = []
    interrupted = False

    def respond(payload):
        nonlocal interrupted
        keys = payload["questions"]
        semantic = all(q["instructions"] == ABOUT.format(id=k) for k, q in keys.items())
        if semantic and "12" in keys and not interrupted:
            interrupted = True
            raise TimeoutError
        if semantic:
            scored.extend(keys)
        return {
            "model": "typesafe/jev",
            "answers": {
                k: {
                    "type": "noul",
                    "noul": float(k == "24") if semantic else float(k != "24"),
                }
                for k in keys
            },
        }

    client.system_one.side_effect = respond
    folder = tmp_path / "memory-router"
    folder.mkdir()
    router = Mock()

    def label(prompt, instruction, *, response_schema):
        focus = instruction.startswith(FOCUS)
        if not focus:
            assert "How was it approved?" not in prompt
        response = json.dumps(
            {k: ["approval"] if focus else ["unit"] for k in json.loads(prompt)}
        )
        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": prompt},
        ]
        with (folder / "author_calls.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps({"messages": messages, "response": response}) + "\n")
        return response

    router.run.side_effect = label
    query = "How was it approved?"

    def project():
        reader = MembershipReader(
            tmp_path, query, JevRelevance(client, trace), trace, snapshot_hash(archive)
        )
        return reader.project("", router, measure)

    with pytest.raises(TimeoutError):
        project()
    assert not (tmp_path / "overlap-recall.json").exists()
    assert router.run.call_count == 3
    context = project()
    assert "power supply" in context and measure(context) <= 1024
    assert scored == list(rows)
    assert router.run.call_count == 4
    result = read_json(tmp_path / "overlap-recall.json")
    meta = result["memberships"]
    assert len(meta["chosen"]) == 12 and meta["promoted"] == ["24"]
    assert meta["checks"] == meta["sources"] == 25
    calls = client.system_one.call_count
    assert (
        project() == context
        and router.run.call_count == 4
        and client.system_one.call_count == calls
    )
    snapshot = {"query": query, "context": ""}
    assert audit(tmp_path, snapshot, archive) == context
    saved = read_json(tmp_path / "source-memberships.json")
    saved["index"]["scores"]["approval"]["24"] = 0
    atomic_json(tmp_path / "source-memberships.json", saved)
    with pytest.raises(ValueError, match="Different full membership checkpoint"):
        audit(tmp_path, snapshot, archive)


def test_promoted_source_needs_exact_evidence(tmp_path):
    control = tmp_path / "old"
    control.mkdir()
    atomic_json(control / "overlap-labels.json", {"ids": ["old"]})
    atomic_json(
        tmp_path / "archive.json",
        {"entries": {"extra": {"docid": "1", "text": "Iris failed."}}},
    )
    atomic_json(
        tmp_path / "overlap-recall.json",
        {
            "view": {"focus": ["approval"]},
            "selected": ["old", "extra"],
            "memberships": {
                "checks": 3,
                "sources": 3,
                "promoted": ["old", "extra", "missed"],
            },
        },
    )
    for text, expected in [("Iris approved.", []), ("Iris failed.", ["extra"])]:
        atomic_json(
            tmp_path / "step-0.json", {"citations": [{"docid": "1", "quote": text}]}
        )
        assert membership_use(tmp_path, control)["cited"] == expected
