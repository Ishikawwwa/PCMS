import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from . import websearch_rival as rival
from .run_search_rival import RivalTrial, branch_actions
from .websearch_challenge import next_move


def scenario():
    entries = {
        f"p{i}": {
            "kind": "lead",
            "turn": 0,
            "step": 1,
            "docid": str(i),
            "text": f"title: {title}\n{title}",
        }
        for i, title in enumerate(["Atlas Guide", "Coral Guide", "Pearl Guide"])
    }
    entries["0:0"] = {"kind": "source", "docid": "0", "text": "Atlas"}
    entries["0:1"] = {"kind": "source", "docid": "0", "text": "Atlas version"}
    reader = object.__new__(rival.RivalReader)
    reader.index = SimpleNamespace(entries=entries)
    reader.docs = {"0": True}
    reader.event = Mock()
    scores = {"0:0": 0.9, "0:1": 0.7, "p1": 0.3, "p2": 0.2}
    state = {
        "queries": [],
        "seen": {},
        "docs": {},
        "restored_candidates": rival.restored_candidates(entries, scores),
        "competition": {
            "subjects": {"c": {"origin": "0:0", "name": "Atlas"}},
            "checks": {"rows": {"c": {"conflicts": 0}}},
        },
        "challenge": {
            "first_step": 24,
            "original": {"citations": [{"docid": "old"}]},
            "subject": "Original",
            "done": False,
            "probes": [
                {"query": "Other", "origin": "3", "hits": None},
                {"query": "Last", "origin": "4", "hits": None},
            ],
        },
    }
    return reader, state, scores


def test_restore_best_source_preserves_explicit_previews_and_scores():
    reader, state, scores = scenario()
    (winner,) = state["restored_candidates"]
    assert winner["restored_from"] == "0:0" and winner["score"] == 0.9
    assert winner["wins"] == [(0, 1, 0.6)]
    assert "p0" not in scores
    original = rival.restored_candidates(reader.index.entries, {**scores, "p0": 0.4})
    assert original[0]["score"] == 0.4 and "restored_from" not in original[0]


def test_replan_once_keeping_final_search_and_submission():
    reader, state, _ = scenario()
    review = state["challenge"]
    last = review["probes"][-1]
    move = reader.reroute(state, next_move(state, 24), 24)
    assert move == {
        "action": "search",
        "argument": "Atlas Guide",
        "choice": "test_lead",
        "branch": 0,
    }
    assert reader.reroute(state, move, 24) == move
    reader.event.assert_called_once()
    reader.execute(
        None, state, move, 24, lambda *_: [{"docid": x} for x in ["d", "d", "e", "f"]]
    )
    assert review["probes"][0]["hits"] == ["d", "e"]
    assert review["probes"][-1] == last
    assert next_move(state, 25)["argument"] == "d"
    assert "review_stage" in next_move(state, 30)


def test_use_only_search_hits_seen_by_same_actor():
    reader, state, _ = scenario()
    review = state.pop("challenge")
    action = {"action": "search", "argument": "Atlas release date"}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            rival.StabilityReader,
            "execute",
            lambda *_: [{"docid": x} for x in ["b", "c", "d"]],
        )
        reader.execute(None, state, action, 7, None)
    state["challenge"] = review
    state["seen"] = {"b": "one", "c": "two"}
    move = reader.reroute(state, next_move(state, 24), 24)
    assert move["action"] == "get_document" and move["argument"] == "b"
    assert review["rival_check"]["reuse"]["step"] == 7
    state["docs"]["b"] = True
    assert next_move(state, 25)["argument"] == "c"


@pytest.mark.parametrize(
    "reason",
    [
        "confirmed",
        "conflict",
        "same",
        "unknown",
        "seen",
        "unavailable",
        "budget",
        "duplicate",
        "queried",
        "opened",
    ],
)
def test_ordinary_plan_unchanged(reason):
    reader, state, _ = scenario()
    review = state["challenge"]
    if reason == "confirmed":
        review["original"]["citations"].append({"docid": "another"})
    elif reason == "conflict":
        state["competition"]["checks"]["rows"]["c"]["conflicts"] = 1
    elif reason == "same":
        review["subject"] = "atlas"
    elif reason == "unknown":
        state["competition"]["subjects"]["c"]["origin"] = "missing"
    elif reason in {"seen", "unavailable"}:
        state["discovery_searches"] = [{"query": "Atlas version", "hits": ["x"]}]
        if reason == "seen":
            state["seen"]["x"] = "seen"
            reader.docs["x"] = True
    elif reason == "budget":
        review["probes"].pop(0)
    elif reason == "duplicate":
        review["probes"][0]["origin"] = "0"
    elif reason == "queried":
        state["queries"] = ["atlas guide"]
    elif reason == "opened":
        state["docs"]["0"] = True
    assert rival.reserve(state, reader.index.entries, reader.docs, 24) is None


def pilot():
    trial = object.__new__(RivalTrial)
    trial.released = False
    trial.ids = list(range(11))
    trial.rows = [{"questions": [None, None]}]
    trial.rest = [{"questions": [None, None]} for _ in trial.ids[1:]]
    trial.qualified = Mock()
    return trial


def test_failed_pilot_and_unresolved_or_disputed_scores_never_release():
    trial = pilot()
    trial.qualified.return_value = False
    summary = {"blocked": [], "tasks": 1, "success": 0}
    assert trial.followup(None, {}, None, summary) == []
    for change in [{"tasks": 0}, {"blocked": [1]}, {"success": 1}]:
        with pytest.raises(ValueError):
            trial.followup(None, {}, None, {**summary, **change})
    assert not trial.released and len(trial.rows) == 1


def test_passing_pilot_releases_exactly_once():
    trial = pilot()
    trial.qualified.return_value = True
    manifest = {}
    summary = {"blocked": [], "tasks": 1, "success": 1}
    assert len(trial.followup(None, manifest, None, summary)) == 10
    assert manifest["followup_unlocked"] and manifest["total_tasks"] == 11
    assert manifest["total_questions"] == 22
    assert trial.followup(None, manifest, None, summary) == []


def cited_scenario():
    base, state, _ = scenario()
    reader = object.__new__(rival.CitedRivalReader)
    reader.index = base.index
    reader.event = Mock()
    passage = "Atlas was the earlier project."
    reader.docs = {"0": passage + " It was renamed."}
    reader.index.entries["0:0"]["text"] = passage
    reader.index.entries["d0"] = {
        "kind": "decision",
        "text": "Question: What was its name?\nPrior response (unverified): Atlas",
        "references": [{"docid": "0", "quote": passage}],
    }
    state["competition"]["subjects"] = {}
    return reader, state


def test_missing_subject_can_only_nominate_a_lookup():
    reader, state = cited_scenario()
    board = json.dumps(state["competition"])
    original = json.dumps(state["challenge"]["original"])
    assert rival.reserve(state, reader.index.entries, reader.docs, 24) is None
    move = reader.reroute(state, next_move(state, 24), 24)
    assert move["action"] == "search" and move["argument"] == "Atlas Guide"
    choice = state["challenge"]["rival_check"]
    assert choice["source_link"] == {"decision": "d0", "citation": 0, "docid": "0"}
    assert choice["subject"] == "Atlas" and choice["subject_origin"] == "0:0"
    assert json.dumps(state["competition"]) == board
    assert json.dumps(state["challenge"]["original"]) == original
    assert state["challenge"]["probes"][-1]["query"] == "Last"
    # Recovery uses the same reserved slot without a second nomination.
    saved = json.loads(json.dumps(state))
    assert reader.reroute(saved, move, 24) == move
    reader.event.assert_called_once()


@pytest.mark.parametrize(
    "reason",
    [
        "no_docs",
        "wrong_doc",
        "fake_quote",
        "uncited",
        "snippet",
        "unsupported",
        "substring",
        "conflict",
        "same_subject",
        "different_passage",
        "not_a_decision",
        "missing_marker",
    ],
)
def test_never_promote_an_unverified_or_ineligible_lead(reason):
    reader, state = cited_scenario()
    entries = reader.index.entries
    row = entries["d0"]
    cite = row["references"][0]
    if reason == "no_docs":
        reader.docs.clear()
    elif reason == "wrong_doc":
        reader.docs["1"] = reader.docs["0"]
        cite["docid"] = "1"
    elif reason == "fake_quote":
        cite["quote"] = "Atlas was the later project."
    elif reason == "uncited":
        row["references"] = []
    elif reason == "snippet":
        entries["0:0"]["kind"] = "lead"
    elif reason == "unsupported":
        cite["quote"] = "It was renamed."
    elif reason == "substring":
        row["text"] = row["text"].replace("Atlas", "Atla")
    elif reason == "conflict":
        state["competition"]["subjects"]["c"] = {"name": "ATLAS", "origin": "0:0"}
        state["competition"]["checks"]["rows"]["c"]["conflicts"] = 1
    elif reason == "same_subject":
        state["challenge"]["subject"] = "Atlas"
    elif reason == "different_passage":
        entries["0:0"]["text"] = "It was renamed."
    elif reason == "not_a_decision":
        row["kind"] = "note"
    elif reason == "missing_marker":
        row["text"] = "Atlas"
    move = next_move(state, 24)
    assert reader.reroute(state, move, 24) == move
    assert state["challenge"]["rival_check"] is None


def test_existing_nomination_takes_precedence():
    reader, state = cited_scenario()
    state["competition"]["subjects"]["c"] = {"name": "Atlas", "origin": "0:0"}
    reader.reroute(state, next_move(state, 24), 24)
    assert "source_link" not in state["challenge"]["rival_check"]


def test_eligibility_before_slot_limit_preserves_ranking_and_last_probe():
    reader, state = cited_scenario()
    pool = state["restored_candidates"]
    pool[:0] = [
        {"query": "Preview", "origin": "a"},
        {"query": "Read", "origin": "b", "restored_from": "b:0"},
        {"query": "Earlier", "origin": "c", "restored_from": "c:0"},
        {"query": "Last", "origin": "d", "restored_from": "d:0"},
        {"query": "Unlinked", "origin": "e", "restored_from": "e:0"},
    ]
    pool.append({**pool[-1], "query": "Another valid title"})
    state["docs"]["b"] = "Already read"
    state["queries"] = ["earlier"]
    review = state["challenge"]
    last = review["probes"][-1]
    original = json.dumps(pool)
    assert rival.reserve(state, reader.index.entries, reader.docs, 24, include_cited=True) is None
    reader.eligible_rival = True
    move = reader.reroute(state, next_move(state, 24), 24)
    assert move["argument"] == "Atlas Guide" and move["branch"] == 0
    assert [r["reason"] for r in review["rival_scan"]] == [
        "no restored passage", "already opened", "empty or previous query",
        "already planned", "no eligible nomination", "selected",
    ]
    assert review["rival_check"]["source_link"]["decision"] == "d0"
    assert len(review["probes"]) == 2 and review["probes"][-1] == last
    assert json.dumps(pool) == original
    saved = json.loads(json.dumps(state))
    assert reader.reroute(saved, move, 24) == move
    assert json.dumps(saved) == json.dumps(state)
    assert reader.event.call_count == 2


@pytest.mark.parametrize("reason", ["conflict", "same", "reuse", "two_sources", "too_late"])
def test_scan_cannot_bypass_existing_evidence_or_budget_checks(reason):
    reader, state = cited_scenario()
    reader.eligible_rival = True
    review = state["challenge"]
    state["restored_candidates"].insert(0, {"origin": "a", "query": "Preview"})
    if reason == "conflict":
        state["competition"]["subjects"]["c"] = {"name": "Atlas", "origin": "0:0"}
        state["competition"]["checks"]["rows"]["c"]["conflicts"] = 1
    elif reason == "same":
        review["subject"] = "Atlas"
    elif reason == "reuse":
        state["discovery_searches"] = [{"query": "Atlas release date", "hits": ["0"]}]
    elif reason == "two_sources":
        review["original"]["citations"].append({"docid": "second"})
    else:
        review["first_step"] = 25
    before = json.dumps(review["probes"])
    step = review["first_step"]
    move = next_move(state, step)
    assert reader.reroute(state, move, step) == move
    assert review["rival_check"] is None
    assert json.dumps(review["probes"]) == before


def test_audit_identifies_only_reserved_steps(tmp_path):
    rows = []
    history = []
    for step, slot in enumerate([1, 0, 1], 1):
        action = {"action": "get_document", "argument": str(step)}
        history.append(dict(action, step=step, error="rejected" if step == 3 else None))
        rows.append(
            {
                "data": {
                    "turn": 4,
                    "step": step,
                    "decision": dict(action, branch=slot, choice="test_source"),
                }
            }
        )
    rows.append(rows[0])
    (tmp_path / "actions.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    assert branch_actions(tmp_path, 4, {"history": history}, {"slot": 1}) == [
        {"step": 1, "action": "get_document", "argument": "1"}
    ]
