import json
from decimal import Decimal
from unittest.mock import Mock, patch

import pytest

from .audit_incremental import matched_spend
from .incremental_index import MembershipIndex
from .lab_trace import LabTrace, atomic_json, read_json
from .live_memory import Evidence
from .websearch_incremental import EfficientMemory, OnlineMemory


def test_cost_audit_stops_at_each_scored_write_and_counts_a_recovered_call_once(
    tmp_path,
):
    log = tmp_path / "timeline.jsonl"
    rows = [
        {
            "task": "task-1",
            "session": 1,
            "before_rub": Decimal("1.11"),
            "after_rub": Decimal("0.11"),
        },
        {
            "task": "task-2",
            "session": 1,
            "before_rub": Decimal("2.22"),
            "after_rub": Decimal("2.22"),
        },
    ]

    def emit(task, cost, request):
        body = {"search_task": task, "request_id": request, "turn": 0, "cost_rub": cost}
        item = {
            "kind": "usage" if request else "score",
            "title": "Charge" if request else "Question scored",
            "data": body,
        }
        with log.open("a", encoding="utf-8") as file:
            file.write(json.dumps(item) + "\n")

    emit(1, 1.11, "a")
    emit(1, 1.11, "a")
    emit(2, 2.22, "b")
    emit(1, None, None)
    emit(1, 7, "outside")
    emit(2, None, "unknown")
    assert matched_spend(log, rows) is None
    emit(2, None, None)
    report = matched_spend(log, rows)
    assert report["before_known_rub"] == Decimal("3.33")
    assert report["after_estimated_rub"] == Decimal("2.33")
    assert report["unknown"] == 1


def link(key, subject, *labels):
    return {"keys": [key], "subject": subject, "concepts": [subject, *labels]}


def classify(prompt, system, *, response_schema):
    data = json.loads(prompt)
    assert set(data) == {"known", "excerpts"}
    return json.dumps(
        {
            k: [{"owner": "Nova", "labels": [text.split()[-1]]}]
            if "Nova" in text
            else []
            for k, text in data["excerpts"].items()
        }
    )


def commit(index, sources, links, call=classify, aliases=()):
    delta, counts = index.prepare(sources, links, aliases, call)
    index.apply(sources, delta)
    return counts


def test_new_source_only_and_repeated_empty_results():
    idx = MembershipIndex()
    spy = Mock(side_effect=classify)
    commit(idx, {"a": ("one", "Nova is Clean"), "b": ("one", "undetermined")}, {}, spy)
    links = {"r": link("b", "Project", "clean")}
    other = idx.owners["Clean"]["Nova [one]"]
    assert commit(idx, {}, links, spy)["relinked"] == 1
    assert commit(idx, {}, links, spy)["relinked"] == 0
    assert spy.call_count == 1 and idx.owners["Clean"]["Nova [one]"] is other
    commit(idx, {"c": ("two", "Nova is Clean")}, links, spy)
    assert list(json.loads(spy.call_args.args[0])["excerpts"]) == ["c"]
    assert idx.resolve("Nova") is None
    assert idx.owners["Nova [one]"]["Nova [one]"] == {"a"}
    assert idx.owners["Nova [two]"]["Nova [two]"] == {"c"}
    with pytest.raises(ValueError, match="new"):
        commit(idx, {"a": ("one", "changed")}, links, spy)


def test_late_binding_replacement_and_withdrawal_are_local():
    idx = MembershipIndex()
    commit(idx, {"a": ("one", "Nova is ready"), "b": ("one", "Nova is green")}, {})
    before = idx.owners["green"]["Nova [one]"]
    never = Mock(side_effect=AssertionError("reindexed old passage"))
    r1 = link("a", "Vehicle", "ready")
    r2 = link("a", "Device", "ready")
    commit(idx, {}, {"one": r1, "two": r2}, never)
    assert set(idx.owners["ready"]) == {"Vehicle", "Device"}
    assert idx.records["a"] == {"one", "two"}
    commit(idx, {}, {"two": r2}, never)
    assert set(idx.owners["ready"]) == {"Device"}
    assert idx.resolve("Vehicle") is None
    commit(idx, {}, {}, never)
    assert "ready" not in idx.owners and "ready" not in idx.spaces
    assert "a" not in idx.records and idx.text["a"] == "Nova is ready"
    assert idx.owners["green"]["Nova [one]"] is before


def test_old_mentions_are_unowned_and_alias_removal_keeps_independent_edges():
    idx = MembershipIndex()
    commit(idx, {"a": ("1", "Maple is green"), "b": ("2", "Nova is green")}, {})
    links = {"r": link("b", "Plant", "green")}
    commit(idx, {}, links, aliases=[("Plant", "Maple")])
    assert idx.spaces["Plant"] == {"a", "b"}
    assert idx.owners["Plant"]["Plant"] == {"b"}
    assert idx.resolve("Maple") == "Plant"
    commit(idx, {}, {})
    assert "Plant" not in idx.spaces and idx.resolve("Maple") is None
    assert idx.text["a"] == "Maple is green"


def test_new_labels_resolve_using_the_task_local_catalog():
    idx = MembershipIndex()
    commit(idx, {"a": ("one", "Nova is Clean")}, {})
    commit(idx, {"b": ("two", "Nova is clean")}, {})
    assert idx.spaces["Clean"] == {"a", "b"} and "clean" not in idx.spaces


def prepare_session(folder, turn, docs):
    atomic_json(
        folder / f"step-{turn}.json",
        {
            "answer": "candidate",
            "docs": docs,
            "pending": None,
            "citations": [],
            "history": [],
        },
    )
    return Evidence(
        f"session-{turn + 1}",
        "tool",
        "Question: status?\nPrior response (unverified): candidate",
    )


def memory(folder, router, memory_type=OnlineMemory):
    return memory_type(
        folder / "pcms_memory.jsonl",
        Mock(return_value={"records": []}),
        len,
        LabTrace(folder),
        router=router,
        judge=Mock(),
    )


def test_efficient_indexing_covers_every_source_and_resumes(tmp_path):
    (tmp_path / "actions.jsonl").touch()
    router = Mock()
    router.run.side_effect = classify
    active = memory(tmp_path, router, EfficientMemory)
    docs = {"one": "Nova is ready. " * 182, "two": "Nova is green. " * 87}
    event = prepare_session(tmp_path, 0, docs)
    active.observe(event)
    batches = [json.loads(c.args[0])["excerpts"] for c in router.run.call_args_list]
    assert max(map(len, batches)) == 3
    assert all(len({k.split(":")[0] for k in batch}) == 1 for batch in batches)
    assert [k for batch in batches for k in batch] == list(active.index.text)
    assert active.committed()["coverage"]["examined"] == len(active.index.text)
    assert not active.independent
    assert active.writer_batch_size == 3 and OnlineMemory.writer_batch_size == 12
    router.run.side_effect = AssertionError("Replayed committed labels")
    resumed = memory(tmp_path, router, EfficientMemory)
    resumed.observe(event)
    assert resumed.index.export() == active.index.export()
    with pytest.raises(ValueError, match="checkpoint"):
        memory(tmp_path, router)


def test_efficient_indexing_retries_only_the_invalid_batch():
    sources = {str(i): ("source", "Nova is green") for i in range(7)}
    seen = []

    def label(prompt, system, *, response_schema):
        ids = list(json.loads(prompt)["excerpts"])
        seen.append(ids)
        if ids == ["3", "4", "5"]:
            return '{"3":'
        return classify(prompt, system, response_schema=response_schema)

    idx = MembershipIndex()
    delta, counts = idx.prepare(sources, {}, (), label, batch_size=3)
    idx.apply(sources, delta)
    assert seen == [["0", "1", "2"], ["3", "4", "5"], ["3"], ["4", "5"], ["6"]]
    assert counts["examined"] == counts["assigned"] == 7
    assert idx.owners["green"]["Nova [source]"] == set(sources)


def test_retry_restart_and_zero_split_for_repeat(tmp_path):
    (tmp_path / "actions.jsonl").touch()
    docs = {"A": "Nova is ready", "B": "No attribute"}
    router = Mock()
    log = tmp_path / "memory-router" / "author_calls.jsonl"
    log.parent.mkdir()

    def model(prompt, system, *, response_schema):
        if "B:0" in prompt:
            raise TimeoutError
        response = classify(prompt, system, response_schema=response_schema)
        log.write_text(
            json.dumps(
                {
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                    "response": response,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return response

    router.run.side_effect = model
    m = memory(tmp_path, router)
    first = prepare_session(tmp_path, 0, docs)
    with pytest.raises(TimeoutError):
        m.observe(first)
    assert not m.index.text and not (m.directory / "commit.json").exists()
    router.reset_mock()
    router.run.side_effect = classify
    m = memory(tmp_path, router)
    with pytest.raises(ValueError, match="interrupted"):
        m.observe(prepare_session(tmp_path, 1, {}))
    m.observe(first)
    assert router.run.call_count == 1 and "B:0" in router.run.call_args.args[0]
    router.run.side_effect = AssertionError("unexpected extra call")
    original = m.index.export()
    second = prepare_session(tmp_path, 1, docs)
    with patch(
        "experiments.concept_subspaces.websearch_history.passages",
        side_effect=AssertionError("resplit old document"),
    ):
        m.observe(second)
        m = memory(tmp_path, router)
        m.observe(second)
    assert m.index.export() == original and m.archive["entries"]["B:0"]["turns"] == [
        0,
        1,
    ]
    delta = read_json(m.directory / "delta.json")
    assert not delta["session"]["docs"] and not delta["memberships"]["inferred"]
    assert not (tmp_path / "online-1" / "archive.json").exists()
    assert m.committed()["coverage"]["examined"] == 0
    old = tmp_path / "online-1" / "delta.json"
    changed = read_json(old)
    changed["session"]["docs"]["A"] = "different"
    atomic_json(old, changed)
    with pytest.raises(ValueError, match="checkpoint"):
        memory(tmp_path, router)


def test_reopen_with_different_text_is_refused(tmp_path):
    (tmp_path / "actions.jsonl").touch()
    router = Mock()
    router.run.side_effect = classify
    mem = memory(tmp_path, router)
    mem.observe(prepare_session(tmp_path, 0, {"1": "Nova is clean"}))
    with pytest.raises(ValueError, match="source changed"):
        mem.observe(prepare_session(tmp_path, 1, {"1": "New text"}))
    assert router.run.call_count == 1


def test_confirming_one_of_two_owners_leaves_the_other_untouched():
    index = MembershipIndex()
    call = Mock(
        return_value=json.dumps(
            {
                "p": [
                    {"owner": "Iris", "labels": ["red"]},
                    {"owner": "Nova", "labels": ["blue"]},
                ]
            }
        )
    )
    commit(index, {"p": ("one", "Iris is red. Nova is blue.")}, {}, call)
    witness = index.owners["blue"]["Nova [one]"]
    with patch(
        "experiments.concept_subspaces.incremental_index.index_sources",
        side_effect=AssertionError("empty source batch"),
    ):
        commit(index, {}, {"r": link("p", "Iris", "red")})
        assert set(index.owners["red"]) == {"Iris"}
        assert index.owners["blue"]["Nova [one]"] is witness
        commit(index, {}, {"v2": link("p", "Iris", "scarlet")})
        assert set(index.owners["scarlet"]) == {"Iris"}
        assert index.owners["blue"]["Nova [one]"] is witness
        commit(index, {}, {})
        assert "red" not in index.owners
        assert index.owners["blue"]["Nova [one]"] is witness


def test_repeated_payments_cannot_be_hidden_by_changed_batch_boundaries():
    idx = MembershipIndex()
    # Test batches straddle the original writer's limit. One owner is added
    # later. Only the single new passage belongs in the second call sequence.
    spy = Mock(side_effect=classify)
    commit(idx, {str(k): ("A", f"Nova is green{k}") for k in range(25)}, {}, spy)
    assert spy.call_count == 3
    spy.reset_mock()
    commit(
        idx, {"extra": ("B", "A new passage")}, {"r": link("4", "Nova", "green4")}, spy
    )
    assert spy.call_count == 1
    assert list(json.loads(spy.call_args.args[0])["excerpts"]) == ["extra"]
