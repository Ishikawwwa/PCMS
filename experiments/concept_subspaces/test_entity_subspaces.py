import json
from unittest.mock import Mock

import pytest

from .entity_subspaces import MEMBER, extract, memberships, request_spans, target_ids
from .jev import JevRelevance
from .lab_trace import LabTrace, atomic_json, read_json
from .websearch_memberships import EntityReader, audit_entities
from .websearch_replay import snapshot_hash

QUERY = "Iris uses a controller. The builder owns Orion and Vega. What is the controller's serial number?"
INVENTORY = {
    "s1": ["a controller", "Iris"],
    "s2": ["the builder", "Orion", "Vega"],
    "s3": [],
}
OWNERS = {
    "s1": ["E1", "E2"],
    "s2": ["E3", "E4", "E5"],
    "s3": ["E2"],
    "wanted": [{"entity": "E2", "field": "serial number"}],
}


def example():
    return extract(QUERY, Mock(side_effect=[json.dumps(INVENTORY), json.dumps(OWNERS)]))


def test_extractive_targets_can_be_unnamed_and_nested():
    plan = example()
    assert len(plan["entities"]) == 5
    assert target_ids(plan) == ["E2"]
    assert plan["entities"]["E2"] == {
        "mention": "a controller",
        "at": "s1",
        "spans": ["s1", "s3"],
        "wanted": ["serial number"],
    }
    assert plan["entities"]["E3"]["spans"] == ["s2"]
    assert len(request_spans("Appliance - Large - Round - Made in U.S. factories")) == 4
    assert list(request_spans("1. A prototype. 2. A release.").values()) == [
        "1. A prototype.",
        "2. A release.",
    ]


def test_namesakes_are_kept_separate():
    plan = extract(
        "Lee owns Iris. Lee built Atlas. Who owns Iris?",
        Mock(
            side_effect=[
                json.dumps({"s1": ["Lee", "Iris"], "s2": ["Lee", "Atlas"], "s3": []}),
                json.dumps(
                    {
                        "s1": ["E1", "E2"],
                        "s2": ["E3", "E4"],
                        "s3": ["E1", "E2"],
                        "wanted": [{"entity": "E1", "field": "Who"}],
                    }
                ),
            ]
        ),
    )
    assert plan["entities"]["E1"]["spans"] == ["s1", "s3"]
    assert plan["entities"]["E3"]["spans"] == ["s2"]


def test_repair_rejects_invented_targets_and_unbound_mentions():
    call = Mock(
        side_effect=[
            json.dumps({**INVENTORY, "s1": ["An invented device"]}),
            json.dumps(INVENTORY),
            json.dumps({**OWNERS, "wanted": [{"entity": "E2", "field": "weight"}]}),
            json.dumps(OWNERS),
        ]
    )
    assert extract(QUERY, call) == example()
    assert call.call_count == 4
    with pytest.raises(ValueError, match="ground entity"):
        extract("Original subject", Mock(return_value='{"s1":["new subject"]}'))


def test_unresolved_and_overlapping_entity_memberships():
    def judge(q, c, items, *, question):
        assert question == MEMBER
        row = json.loads(c)
        if row["subject"] == "a controller":
            assert row["requested"] == ["serial number"] and len(row["context"]) == 2
        return {k: float(row["subject"] in {"a controller", "Iris"}) for k in items}

    out = memberships(
        QUERY,
        {"x": {"text": "A linked observation"}},
        example(),
        judge,
        lambda *_: None,
    )
    assert set(out["labels"]["x"]) == {"E1", "E2"}
    assert out["scores"]["E5"] == {"x": 0.0}


def test_real_reader_recovery_and_audit(tmp_path):
    from tokenizers import Tokenizer

    from constraint_memory.config import verify_tokenizer

    from .run_live import ROOT

    tokenizer = Tokenizer.from_file(str(verify_tokenizer(ROOT)[0]))

    def measure(t):
        return len(tokenizer.encode(t, add_special_tokens=False).ids)

    rows = {
        str(i): {"text": f"Record {i}", "docid": str(i), "turn": 1, "kind": "source"}
        for i in range(25)
    }
    rows["24"]["text"] = "The controller bears number 37."
    rows["lead"] = {"text": "Controller", "docid": "24", "kind": "lead", "turn": 0}
    archive = {"entries": rows, "docs": {}}
    atomic_json(tmp_path / "archive.json", archive)
    trace = LabTrace(tmp_path)
    atomic_json(
        tmp_path / "concept-catalog.json",
        {"Iris": {"aliases": [], "records": {"session-1:0": ["24"]}}},
    )
    client = Mock()
    checked = []
    interrupted = False

    def respond(payload):
        nonlocal interrupted
        keys = payload["questions"]
        semantic = all(
            q["instructions"] == MEMBER.format(id=k) for k, q in keys.items()
        )
        if semantic and "12" in keys and not interrupted:
            interrupted = True
            raise TimeoutError
        if semantic:
            checked.extend(keys)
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
        assert "Record" not in prompt
        response = json.dumps(
            {i: i for i in response_schema["properties"]}
            if "E1" in response_schema["properties"]
            else OWNERS
            if "wanted" in response_schema["properties"]
            else INVENTORY
        )
        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": prompt},
        ]
        with (folder / "author_calls.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps({"messages": messages, "response": response}) + "\n")
        return response

    router.run.side_effect = label

    def project():
        reader = EntityReader(
            tmp_path, QUERY, JevRelevance(client, trace), trace, snapshot_hash(archive)
        )
        return reader.project("", router, measure)

    with pytest.raises(TimeoutError):
        project()
    assert read_json(tmp_path / "request-entities.json")["entities"]["Iris"][
        "record_ids"
    ] == ["session-1:0"]
    assert not (tmp_path / "overlap-recall.json").exists()
    context = project()
    assert "number 37" in context and measure(context) <= 1024
    assert len(checked) == 5 * len(rows)
    assert router.run.call_count == 3
    result = read_json(tmp_path / "overlap-recall.json")
    meta = result["memberships"]
    assert len(meta["chosen"]) == 12 and meta["promoted"] == ["24"]
    assert meta["checks"] == meta["sources"] * 5
    assert read_json(tmp_path / "source-memberships.json")["plan"]["direct"] == {
        "Iris": "24"
    }
    calls = client.system_one.call_count
    assert (
        project() == context
        and router.run.call_count == 3
        and client.system_one.call_count == calls
    )
    snapshot = {"query": QUERY, "context": ""}
    assert audit_entities(tmp_path, snapshot, archive) == context
    atomic_json(tmp_path / "request-entities.json", {})
    with pytest.raises(ValueError, match="Different request entity"):
        audit_entities(tmp_path, snapshot, archive)
