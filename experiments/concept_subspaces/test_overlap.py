import json
from unittest.mock import Mock

import pytest

from .jev import JevRelevance
from .lab_trace import LabTrace, atomic_json, read_json
from .memory import Memory, Snapshot
from .overlap import ABOUT, TOGETHER, ObservationIndex, classify, pack, retrieve
from .websearch_overlap import OverlapReader, audit
from .websearch_replay import snapshot_hash


def example():
    return {
        "a": {
            "kind": "source",
            "origin": "manual",
            "text": "Iris is portable and uses Orion.",
        },
        "b": {
            "kind": "source",
            "origin": "report",
            "text": "Orion passed the 2024 inspection.",
        },
        "c": {
            "kind": "lead",
            "origin": "report",
            "text": "The constellation Orion is easy to see.",
        },
    }


def test_shared_references_and_retraction():
    rows = example()
    idx = ObservationIndex()
    idx.write("a", rows["a"], ["iris", "orion", "iris"])
    idx.write("b", rows["b"], ["orion", "inspection"])
    assert idx.intersection("orion", "iris") == {"a"}
    assert idx.intersection("orion", "absent") == set()
    assert idx.union("iris", "orion") == {"a", "b"}
    assert idx.records["a"] is rows["a"]
    idx.write("a", rows["b"], ["report"])
    idx.discard("b")
    assert idx.postings() == {"report": ["a"]}


def test_current_snapshot_drops_superseded_labels():
    rows = (
        Memory(
            "a",
            1,
            "spec",
            ("iris", "orion"),
            "Orion installed",
            table="device",
            row="board",
        ),
        Memory(
            "b",
            2,
            "spec",
            ("iris", "vega"),
            "Vega installed",
            table="device",
            row="board",
        ),
    )
    early = ObservationIndex.from_snapshot(Snapshot(rows, through=1))
    now = ObservationIndex.from_snapshot(Snapshot(rows, through=2))
    assert early.intersection("iris", "orion") == {"a"}
    assert now.intersection("iris", "vega") == {"b"} and not now.union("orion")


def test_trace_rebuild_rejects_modified_memberships(tmp_path):
    from tokenizers import Tokenizer

    from constraint_memory.config import verify_tokenizer

    from .run_live import ROOT

    tokenizer = Tokenizer.from_file(str(verify_tokenizer(ROOT)[0]))
    archive = {
        "entries": {
            k: dict(r, docid=r["origin"], turn=0) for k, r in example().items()
        },
        "docs": {},
    }
    atomic_json(tmp_path / "archive.json", archive)
    trace = LabTrace(tmp_path)
    client = Mock()
    client.system_one.side_effect = lambda p: {
        "model": "typesafe/jev",
        "answers": {k: {"type": "noul", "noul": 0.95} for k in p["questions"]},
    }
    reader = OverlapReader(
        tmp_path, "?", JevRelevance(client, trace), trace, snapshot_hash(archive)
    )
    folder = tmp_path / "memory-router"
    folder.mkdir()
    router = Mock()

    def label(prompt, instruction, *, response_schema):
        response = json.dumps({key: ["orion"] for key in json.loads(prompt)})
        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": prompt},
        ]
        with (folder / "author_calls.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps({"messages": messages, "response": response}) + "\n"
            )
        return response

    router.run.side_effect = label
    snapshot = {"query": "?", "context": ""}
    context = reader.project(
        "", router, lambda t: len(tokenizer.encode(t, add_special_tokens=False).ids)
    )
    assert audit(tmp_path, snapshot, archive) == context
    path = tmp_path / "overlap-labels.json"
    labels = read_json(path)
    labels["tags"]["labels"]["a"] = ["unexpected"]
    atomic_json(path, labels)
    with pytest.raises(ValueError, match="Different observation labels"):
        audit(tmp_path, snapshot, archive)


def test_independent_labels_and_small_repair():
    calls = []

    def label(prompt, system, *, response_schema):
        calls.append(json.loads(prompt))
        assert set(response_schema["required"]) == calls[-1].keys()
        return [
            '{"x0":',
            '{"x0":[" IRIS "],"x1":["orion"],"x2":[]}',
            '{"x0":["Review","review"]}',
        ][len(calls) - 1]

    tags = classify("query only", example(), label)
    assert calls[-1] == {"x0": "query only"}
    assert all("query only" not in list(call.values()) for call in calls[:-1])
    assert tags == {
        "focus": ["review"],
        "labels": {"a": ["iris"], "b": ["orion"], "c": []},
    }


def test_semantic_overlap_ambiguous_names_and_packing():
    rows = example()
    tags = {
        "labels": {"a": ["orion", "device"], "b": ["device", "orion"], "c": ["orion"]},
        "focus": ["mobile", "approval"],
    }

    def judge(q, c, items, *, question):
        if question == ABOUT:
            return {
                k: 0.9 if (c, k) in (("mobile", "a"), ("approval", "b")) else 0
                for k in items
            }
        assert question == TOGETHER and len(items) == 3
        return {k: 0.5 if "constellation" in s else 0.9 for k, s in items.items()}

    view = retrieve("?", rows, tags, judge, {})
    assert view["order"][0] == ["a", "b"]
    assert view["matches"] == {"mobile": ["a"], "approval": ["b"]}
    context, selected = pack(rows["a"]["text"], rows, view, len, 500)
    assert selected == ["a", "b"] and context.count(rows["a"]["text"]) == 1
    assert "constellation" not in context and "mobile" not in context
    assert pack("", rows, {"order": [["a", "b"]]}, len, len(context) - 1) == ("", [])
    assert "unverified" in pack("", rows, {"order": [["c"]]}, len, 500)[0]


def test_no_lexical_gate_for_unlabeled_records():
    rows = example()
    tags = {"labels": {key: [] for key in rows}, "focus": ["handheld"]}

    def judge(q, c, items, *, question):
        assert question == ABOUT
        return {k: float(k == "a") for k in items}

    view = retrieve("?", rows, tags, judge, {})
    assert view["order"] == [["a"]] and not view["groups"]
    with pytest.raises(ValueError):
        retrieve("?", rows, tags, lambda *a, **kw: {}, {})


def test_recover_after_pair_failure(tmp_path):
    rows = example()
    archive = {
        "entries": {k: dict(r, docid=r["origin"], turn=0) for k, r in rows.items()},
        "docs": {},
    }
    atomic_json(tmp_path / "archive.json", archive)
    calls = []

    def judge(q, c, items, *, question):
        calls.append(question)
        if question == TOGETHER and calls.count(question) == 1:
            raise TimeoutError
        return dict.fromkeys(items, 0.9)

    def reader():
        return OverlapReader(tmp_path, "?", judge, Mock(), snapshot_hash(archive))

    router = Mock()
    router.run.side_effect = [
        '{"x0":["iris","orion"],"x1":["orion"],"x2":[]}',
        '{"x0":["mobile"]}',
    ]
    with pytest.raises(TimeoutError):
        reader().project("", router, len)
    context = reader().project("", router, len)
    assert "Iris" in context and "inspection" in context
    assert read_json(tmp_path / "overlap-recall.json")["context"] == context
    assert reader().project("", router, len) == context
    assert (
        calls.count(ABOUT) == 1
        and calls.count(TOGETHER) == 2
        and router.run.call_count == 2
    )
    with pytest.raises(ValueError, match="Different overlap"):
        reader().project("changed", router, len)
