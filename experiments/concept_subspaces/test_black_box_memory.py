import json

import pytest

from .black_box_memory import BlackBoxMemory
from .lab_trace import LabTrace
from .live_memory import Evidence


@pytest.mark.parametrize("invalid", [{"span": 999}, {"span": 0, "concepts": ["Marge"],
                          "subject": "Marge", "table": "Room", "row": {"field": "selection"}}])
def test_failed_repair_preserves_original_request_and_allows_next_write(tmp_path, invalid):
    calls = []

    def complete(operation, system, data, schema):
        calls.append(operation)
        if data["source_kind"] == "user":
            assert data["evidence_subject"] == "Marge"
            return {"records": [invalid]}
        return {"records": [{"span": 0, "concepts": ["Marge Hotel", "Hazel Hotel"], "subject": "Hazel",
                             "table": "Accommodation", "row": "selection", "status": "confirmed"}]}

    path = tmp_path / "memory.jsonl"
    trace = LabTrace(tmp_path)
    memory = BlackBoxMemory(path, complete, len, trace)
    request = Evidence("request", "user", "I am Marge. I need a better room than Hazel's.", subject="Marge")
    records = memory.observe(request)
    assert calls == ["write", "write-repair"]
    assert [r.text for r in records] == ["I am Marge.", "I need a better room than Hazel's."]
    assert all(r.concepts == ("Marge",) and r.table is None for r in records)
    assert "Using unstructured evidence after writer repair failed" in trace.timeline.read_text(encoding="utf-8")
    assert json.loads(path.read_bytes().splitlines()[0])["extraction"]["unstructured_fallback"]
    restored = BlackBoxMemory(path, complete, len)
    assert not restored.pending_path.exists()
    assert restored.observe(request) == records
    restored.observe(Evidence("selection", "tool", "Marge selected room 18.", subject="Marge"))
    assert restored.snapshot().rows["Accommodation"]['["Marge","selection"]'].subject == "Marge"


def test_trusted_observation_subject_overrides_shared_topic_from_writer(tmp_path):
    def complete(operation, system, data, schema):
        assert data["evidence_subject"] in {"Orchid", "Maple"}
        return {"records": [{"span": 0, "concepts": ["Deployment"], "status": "confirmed",
                             "table": "Deployment", "row": "region", "subject": "Deployment"}]}

    path = tmp_path / "memory.jsonl"
    path.with_suffix(".pending.json").write_text(
        '{"id":"one","kind":"tool","text":"Orchid switched to west."}', encoding="utf-8")
    memory = BlackBoxMemory(path, complete, len)
    memory.observe(Evidence("one", "tool", "Orchid switched to west.", subject="Orchid"))
    memory.observe(Evidence("two", "tool", "Maple switched to north.", subject="Maple"))
    restored = BlackBoxMemory(path, complete, len)
    snapshot = restored.snapshot()
    for subject, source in (("Orchid", "one"), ("Maple", "two")):
        row = snapshot.rows["Deployment"][f'["{subject}","region"]']
        assert row.subject == subject
        assert row.source == source
        assert snapshot.available(row)
        assert row in snapshot.subspaces[subject]


def test_ordered_tool_updates_keep_both_records_and_use_latest_row(tmp_path):
    def complete(operation, system, data, schema):
        assert operation == "write"
        return {"records": [
            {"span": index, "concepts": [subject], "status": "confirmed",
             "table": "Deployment", "row": "region", "subject": subject, "constraint_family": None}
            for index, subject in ((2, "Orchid"), (1, "Maple"), (0, "Orchid"))
        ]}

    path = tmp_path / "memory.jsonl"
    memory = BlackBoxMemory(path, complete, len)
    memory.observe(Evidence("changes", "tool", "Orchid switched to west.\nMaple switched to north.\nOrchid switched to east."))
    restored = BlackBoxMemory(path, complete, len)
    snapshot = restored.snapshot()
    records = snapshot.subspaces["Orchid"]
    assert [record.text for record in records] == ["Orchid switched to west.", "Orchid switched to east."]
    orchid_key, maple_key = '["Orchid","region"]', '["Maple","region"]'
    rows = snapshot.rows["Deployment"]
    assert rows[orchid_key] == records[1]
    assert rows[maple_key] == snapshot.subspaces["Maple"][0]
    assert snapshot.available(rows[maple_key])
    assert restored.catalog(snapshot)["row_subjects"]["Deployment"] == {orchid_key: "Orchid", maple_key: "Maple"}
    assert not snapshot.available(records[0])


def test_similar_constraints_share_a_family_and_keep_distinct_scopes(tmp_path):
    def complete(operation, system, data, schema):
        current = data["current_row_keys"]
        if data["source_kind"] == "tool":
            assert current == {"Orchid": [{"subject": "Orchid", "field": f"constraint / latency / {scope}"}
                                          for scope in ("startup", "steady state")]}
            assert data["known_constraint_families"] == {"Orchid": ["latency"]}
            rows = [(None, "observed / latency")]
        else:
            rows = [("Latency", "startup"), ("latency", "steady state")]
        return {"records": [{"span": 0, "concepts": ["Latency", "latency_20_to_40_ms"], "status": "confirmed",
                             "table": "Orchid", "row": row, "subject": "Orchid", "constraint_family": family}
                            for family, row in rows]}

    path = tmp_path / "memory.jsonl"
    memory = BlackBoxMemory(path, complete, len)
    requirement = "Orchid must respond in 20–40 ms at startup and within 10 ms in steady state."
    memory.observe(Evidence("requirement", "user", requirement))
    memory.observe(Evidence("sample", "tool", "Orchid responded in 32 ms."))
    snapshot = BlackBoxMemory(path, complete, len).snapshot()
    assert set(snapshot.subspaces) == {"Orchid", "Latency"}
    rows = snapshot.rows["Orchid"]
    for scope in ("startup", "steady state"):
        row = rows[f'["Orchid","constraint / latency / {scope}"]']
        assert (row.text, row.source, row.constraint_family) == (requirement, "requirement", "latency")
    observed = rows['["Orchid","observed / latency"]']
    assert observed.source == "sample"
    assert observed.constraint_family is None


@pytest.mark.parametrize("entity,field,before,after,query", [
    ("Neri", "meeting room", "Room A", "Room B", "Where should Neri meet the team?"),
    ("Orchid", "deployment region", "west", "east", "Where is Orchid deployed now?"),
])
def test_recall_uses_current_source_across_domains(tmp_path, entity, field, before, after, query):
    def complete(operation, system, data, schema):
        if operation == "read":
            assert data["query"] == query
            assert len(data["records"]) == 1
            return {"required_ids": list(data["records"]), "concepts": []}
        assert data["source_kind"] == "tool"
        return {"records": [{"span": data["spans"][0]["span"], "concepts": [entity],
                             "status": "confirmed", "table": entity, "row": field, "subject": entity}]}

    journal = tmp_path / "memory.jsonl"
    memory = BlackBoxMemory(journal, complete, len)
    original = f"{entity}: {field} = {before}"
    updated = f"{entity}: {field} = {after}"
    memory.observe(Evidence("old", "tool", original))
    memory.observe(Evidence("new", "tool", updated))
    restored = BlackBoxMemory(journal, complete, len)

    current = restored.recall(query, token_limit=200)
    assert current["delivered_ids"] == ["new:0"]
    assert updated in current["context"]
    historical = restored.recall(query, token_limit=200, through=1)
    assert historical["delivered_ids"] == ["old:0"]
    assert original in historical["context"]
    assert restored.recall(query, token_limit=1)["delivered_ids"] == []


def test_exact_reference_precedes_more_recent_related_record(tmp_path):
    def complete(operation, system, data, schema):
        if operation == "read":
            return {"required_ids": ["invented:0", "key:0"], "concepts": ["Aurora"]}
        return {"records": [{"span": 0, "concepts": ["Aurora"], "status": "confirmed",
                             "table": None, "row": None, "subject": None}]}

    memory = BlackBoxMemory(tmp_path / "memory.jsonl", complete, len)
    memory.observe(Evidence("key", "tool", "Aurora uses key K7."))
    memory.observe(Evidence("label", "tool", "Aurora uses label L2."))
    result = memory.recall("Which key does Aurora use?", token_limit=60)
    assert result["initial_ids"][0] == "label:0"
    assert result["delivered_ids"] == ["key:0"]
    assert result["tokens"] <= 60


def test_jev_reads_each_routed_concept_and_packs_full_source_within_budget(tmp_path):
    judged = []

    def complete(operation, system, data, schema):
        if operation == "concept-route":
            assert "records" not in data
            return {"concepts": ["Neri", "Orchid", "unknown"]}
        assert operation == "write"
        entity = data["spans"][0]["text"].split()[0]
        return {"records": [{"span": 0, "concepts": [entity], "status": "confirmed",
                             "table": None, "row": None, "subject": None}]}

    def judge(query, concept, records):
        judged.append((concept, list(records)))
        return {record_id: 0.1 if record_id == "lunch:0" else 0.9 for record_id in records}

    memory = BlackBoxMemory(tmp_path / "memory.jsonl", complete, len,
                            read_mode="jev-compact", judge=judge)
    meeting = "Neri has booked Room B for the team meeting this afternoon."
    memory.observe(Evidence("meeting", "tool", meeting))
    memory.observe(Evidence("copy", "tool", meeting))
    memory.observe(Evidence("lunch", "tool", "Neri has ordered lunch."))
    memory.observe(Evidence("region", "tool", "Orchid was deployed to the east region earlier this morning."))
    result = memory.recall("Where is the meeting and where is Orchid deployed?", token_limit=256)
    assert judged == [("Neri", ["meeting:0", "copy:0", "lunch:0"]), ("Orchid", ["region:0"])]
    assert result["delivered_ids"] == ["meeting:0", "region:0"]
    assert result["tokens"] <= 256
    assert result["context"].count(meeting) == 1
    constrained = memory.recall("Where is the meeting and where is Orchid deployed?", token_limit=110)
    assert constrained["delivered_ids"] == ["meeting:0"]
    assert meeting in constrained["context"]


def test_dependency_packing_preserves_distinct_facts_within_budget(tmp_path):
    def complete(operation, system, data, schema):
        if operation == "concept-route":
            return {"concepts": ["Neri", "Kai"], "dependencies": [
                {"subject": "Neri", "table": "Meeting"},
                {"subject": "Kai", "table": "Deployment"},
                {"subject": "Kai", "table": "Meeting"},
            ]}
        subject, table = data["spans"][0]["text"].split()[:2]
        return {"records": [{"span": 0, "concepts": [subject, table], "status": "confirmed",
                             "table": table, "row": "state", "subject": subject,
                             "constraint_family": None}]}

    def judge(query, concept, records):
        return {key: {"meeting:0": 0.99, "lunch:0": 0.9, "deployment:0": 0.8}[key] for key in records}

    memory = BlackBoxMemory(tmp_path / "memory.jsonl", complete, len,
                            read_mode="jev-dependencies", judge=judge)
    memory.observe(Evidence("meeting", "tool", "Neri Meeting in Room B."))
    memory.observe(Evidence("lunch", "tool", "Neri Lunch starts at noon."))
    memory.observe(Evidence("deployment", "tool", "Kai Deployment is in the east region."))
    result = memory.recall("Where are the meeting and deployment?", token_limit=145)
    assert result["initial_ids"] == ["meeting:0", "lunch:0", "deployment:0"]
    assert result["delivered_ids"] == ["meeting:0", "deployment:0"]
    assert result["tokens"] <= 145


def test_jev_routes_clauses_to_their_concepts_and_keeps_cutoff(tmp_path):
    judged = []

    def complete(operation, system, data, schema):
        if operation == "concept-route":
            assert list(data["clauses"]) == [1, 2, 3]
            return {"concepts": ["Kai"], "dependencies": [], "clause_links": [
                {"concept": "Neri", "clause": 1}, {"concept": "Neri", "clause": 1},
                {"concept": "Neri", "clause": 2}, {"concept": "Kai", "clause": 99},
            ]}
        entity = data["spans"][0]["text"].split()[0]
        return {"records": [{"span": 0, "concepts": [entity], "status": "confirmed",
                             "table": None, "row": None, "subject": None}]}

    query = "Where did Neri book?\nWhen did Neri book?\nCheck Kai."

    def judge(question, concept, records):
        judged.append((concept, question))
        return {key: (0.8 if question == "Where did Neri book?" else 0.5) for key in records}

    memory = BlackBoxMemory(tmp_path / "memory.jsonl", complete, len,
                            read_mode="jev-clauses", judge=judge)
    memory.observe(Evidence("booking", "tool", "Neri booked Room B."))
    memory.observe(Evidence("other", "tool", "Kai uses Room A."))
    result = memory.recall(query, token_limit=256)
    assert judged == [("Kai", query), ("Neri", "Where did Neri book?"), ("Neri", "When did Neri book?")]
    assert result["delivered_ids"] == ["booking:0"]

@pytest.mark.parametrize("linked,expected", [(True, ["b:0", "a:0"]), (False, ["a:0"])])
def test_clause_gap_fill_retains_unlinked_baseline_and_searches_missing_clause(tmp_path, linked, expected):
    def complete(operation, system, data, schema):
        if operation == "concept-route":
            return {"concepts": ["Neri"], "dependencies": []}
        if operation == "clause-links":
            return {"clause_links": [{"concept": "Neri", "clause": 2}] if linked else []}
        return {"records": [{"span": 0, "concepts": ["Neri"], "status": "confirmed",
                             "table": None, "row": None, "subject": None}]}

    query = "Where did Neri book? When did Neri book?"
    def judge(question, concept, records):
        target = "a:0" if question == query else "b:0"
        return {key: 0.9 if key == target else 0.5 for key in records}

    memory = BlackBoxMemory(tmp_path / "memory.jsonl", complete, len, read_mode="jev-gap-fill", judge=judge)
    memory.observe(Evidence("a", "tool", "Neri booked Room B."))
    memory.observe(Evidence("b", "tool", "Neri booked yesterday."))
    assert memory.recall(query, token_limit=256)["delivered_ids"] == expected

@pytest.mark.parametrize("broken", ["length", "shape"])
def test_failed_routes_deliver_source_evidence(tmp_path, broken):
    def complete(operation, system, data, schema):
        if operation in ("concept-route", "clause-links"):
            if broken == "length":
                raise ValueError("router exceeded its output limit")
            return {"concepts": [{}], "clause_links": [{"concept": [], "clause": 1}]}
        return {"records": [{"span": 0, "concepts": ["Orchid"], "status": "confirmed",
                             "table": None, "row": None, "subject": None}]}
    memory = BlackBoxMemory(tmp_path / "memory.jsonl", complete, len, read_mode="jev-gap-fill",
                            judge=lambda query, concept, records: {key: 0.9 for key in records})
    memory.observe(Evidence("source", "tool", "Orchid uses bay four."))
    assert memory.recall("Where is Orchid?", token_limit=128)["delivered_ids"] == ["source:0"]
