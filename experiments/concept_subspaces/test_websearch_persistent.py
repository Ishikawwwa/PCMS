import json
from unittest.mock import Mock

import pytest

from .indexed_memory import EVENT
from .jev import JevRelevance
from .lab_trace import LabTrace, atomic_json, read_json
from .websearch_persistent import PersistentReader, attribution, audit, import_history
from .websearch_replay import snapshot_hash


def history():
    for step, clue in enumerate(("matte", "recyclable"), 1):
        quote = f"Document {step}: Sol is {clue}."
        yield {
            "event": {"id": f"session-{step}", "kind": "tool", "text": quote},
            "extraction": {
                "memories": [
                    {
                        "quote": quote,
                        "concepts": ["Sol", "traits", clue],
                        "subject": "Sol",
                        "status": "confirmed",
                        "table": "traits",
                        "row": clue,
                    }
                ]
            },
        }
    raise AssertionError("Future record accessed")


def inputs():
    return {
        "turns": 2,
        "docs": {},
        "entries": {
            str(i): {
                "kind": "source",
                "text": f"Sol is {clue}.",
                "docid": str(i),
                "turns": [i - 1],
                "turn": i - 1,
            }
            for i, clue in enumerate(("matte", "recyclable"), 1)
        },
    }


def test_only_matching_sources_confer_ownership():
    archive = inputs()
    archive["entries"]["1"]["text"] = "Changed."
    idx = import_history(history(), archive)
    assert "matte" not in idx.owners and "recyclable" in idx.owners


def exercise(folder):
    from tokenizers import Tokenizer

    from constraint_memory.config import verify_tokenizer

    from .run_live import ROOT

    tokenizer = Tokenizer.from_file(str(verify_tokenizer(ROOT)[0]))

    def measure(t):
        return len(tokenizer.encode(t, add_special_tokens=False).ids)

    folder.mkdir()
    archive = inputs()
    idx = import_history(history(), archive)
    atomic_json(folder / "archive.json", archive)
    h = idx.save(folder / "subspaces.json")
    atomic_json(folder.parent / "manifest.json", {"subspaces_sha256": {"1": h}})
    question = "Which surface is matte and recyclable?"
    trace = LabTrace(folder)
    snapshot = {"query": question, "context": "", "source_turn": 2}
    trace.emit(
        "retrieval",
        "Frozen final context",
        turn=0,
        snapshot_sha256=snapshot_hash(snapshot),
        **snapshot,
    )

    def respond(payload):
        return {
            "model": "typesafe/jev",
            "answers": {
                k: {"type": "noul", "noul": 0.95} for k in payload["questions"]
            },
        }

    model = Mock()
    model.system_one.side_effect = [respond({"questions": {"1": {}}}), TimeoutError()]
    router = Mock()

    def route(prompt, system, *, response_schema):
        value = json.dumps(
            {
                "groups": [
                    {
                        "owner": "",
                        "target": "surface",
                        "conditions": [
                            {"text": c, "labels": [c]} for c in ("matte", "recyclable")
                        ],
                    }
                ]
            }
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        directory = folder / "memory-router"
        directory.mkdir()
        (directory / "author_calls.jsonl").write_text(
            json.dumps({"messages": messages, "response": value}) + "\n",
            encoding="utf-8",
        )
        return value

    router.run.side_effect = route

    def read():
        reader = PersistentReader(
            folder, question, JevRelevance(model, trace), trace, snapshot_hash(archive)
        )
        return reader.project("", router, measure)

    with pytest.raises(TimeoutError):
        read()
    assert not (folder / "indexed-recall.json").exists()
    model.system_one.side_effect = respond
    context = read()
    assert "Sol is matte." in context and "Sol is recyclable." in context
    assert measure(context) <= 1024
    assert (
        read() == context
        and model.system_one.call_count == 3
        and router.run.call_count == 1
    )
    assert audit(folder, snapshot, archive) == context
    assert (
        read_json(folder / "indexed-recall.json")["groups"][0]["passage_intersection"]
        == []
    )
    return snapshot, archive


def test_recovery_and_audited_prompt(tmp_path):
    folder = tmp_path / "task-1"
    snapshot, archive = exercise(folder)
    atomic_json(
        folder / "step-0.json",
        {"citations": [{"docid": "1", "quote": "Sol is matte."}]},
    )
    assert attribution(folder)["cited"] == ["1"]
    atomic_json(folder / "step-0.json", {"citations": [{"docid": "1", "quote": "Sol"}]})
    assert not attribution(folder)["cited"]
    saved = read_json(folder / "indexed-recall.json")
    assert saved["delivered"] == [{"group": 0, "owner": "Sol", "ids": ["1", "2"]}]
    saved["context"] = "altered"
    atomic_json(folder / "indexed-recall.json", saved)
    with pytest.raises(ValueError, match="Changed indexed retrieval"):
        audit(folder, snapshot, archive)
    assert EVENT in (folder / "timeline.jsonl").read_text(encoding="utf-8")
