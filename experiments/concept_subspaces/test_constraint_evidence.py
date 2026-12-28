from copy import deepcopy
from unittest.mock import Mock

import pytest

from . import constraint_evidence as ce
from . import independent_answers as ia
from .lab_trace import atomic_json
from .run_search_rival import CITED_PROTOCOL, EVIDENCE_PROTOCOL, RivalTrial
from .websearch_actor import act, passages
from .websearch_constraint_evidence import ConstraintEvidenceReader, retained_sources
from .websearch_replay import snapshot_hash


def test_source_links_require_real_observations_and_stay_local():
    rows = {
        "p:0": {"docid": "p", "quote": "Aster was released."},
        "p:1": {"docid": "p", "quote": "It was withdrawn later."},
        "q:0": {"docid": "q", "quote": "Atlas is a different project."},
    }
    refs = [rows["p:1"], {"docid": "q", "quote": rows["p:0"]["quote"]}]
    archive = {
        "d": {"kind": "decision", "text": "guess", "references": refs},
        "l": {"kind": "lead", "references": [rows["q:0"]]},
    }
    reads = {"search": {"hits": {
        "q:0": {"kind": "lead", "text": "not opened"},
        "p:0": {"kind": "source", "text": "modified", "docid": "p"},
    }}}
    links = retained_sources({"prior": rows["p:0"]["quote"]}, archive, reads, rows)
    assert links == {"p:0": ["packed"], "p:1": ["d"]}
    spaces = [{"passages": {k: rows[k]}} for k in ("p:0", "q:0")]
    assert ce.preserve(spaces, rows, links) == [{"space": 0, "added": ["p:1"]}]
    assert ce.preserve(spaces, rows, links) == []
    assert list(spaces[1]["passages"]) == ["q:0"]
    pool = ce.windows("Aster", spaces[0]["passages"], rows, [*links, "q:0"])
    assert list(pool.values()) == [
        (("p:0", "p:1"), "Aster was released. It was withdrawn later.")
    ]


def test_independent_signs_stay_attached_to_the_correct_condition():
    def judge(clue, subject, items, *, question):
        assert subject == "Iris" and clue in {"quiet", "small"}
        if question == ce.SUPPORT:
            return {"w0": 0.95, "w1": 0.12}
        assert question == ce.CONFLICT
        return {"w0": 0.03, "w1": 0.76 if clue == "small" else 0.06}

    pool = {"w0": (("a",), "Excerpt A"), "w1": (("b",), "Excerpt B")}
    matches = ce.retrieve("Iris", {"c1": "quiet", "c2": "small"}, pool, judge)
    assert matches["c2"]["conflict"]["passages"] == ["b"]
    grade = {
        "grounded": True,
        "support": {"value": 0.52, "c1": 0.95, "c2": 0.11},
        "conflict": {"value": 0.05, "c1": 0.02, "c2": 0.03},
    }
    new, ids = ce.integrate(grade, matches)
    assert new["supported_conditions"] == ["c1"]
    assert new["conflicts"] == ["c2"]
    assert new["support"]["value"] == 0.52 and new["grade"] == -1
    assert ids == ["a", "b"]
    with pytest.raises(ValueError, match="Incomplete"):
        ce.retrieve("Iris", {"c1": "quiet"}, pool, Mock(return_value={"w0": 0.95}))


def test_original_value_check_and_counterevidence_cannot_be_overwritten():
    match = {"c": {
        "support": {"score": 0.92, "passages": ["z"]},
        "conflict": {"score": 0.01, "passages": ["z"]},
    }}
    for grounded, field, conflict in [(False, 1, 0), (True, 0.5, 0), (True, 1, 0.8)]:
        grade, _ = ce.integrate({
            "grounded": grounded,
            "support": {"value": field, "c": 0.10},
            "conflict": {"value": 0.02, "c": conflict},
        }, match)
        assert grade["grade"] == -1
        assert grade["conflict"]["c"] >= conflict


def test_recover_split_fact_without_an_extra_action_and_resume(tmp_path):
    # A prior source contains separate events. The independent extractor cites
    # just the attribute. The generic constraint comparison can still see both.
    doc = "Iris has code Indigo. " + "x " * 158 + "Iris shipped in 2013. "
    doc += "The license was renewed in 2014."
    records = passages("a", doc)
    assert len(records) == 2
    archive = {
        "docs": {"a": doc}, "turns": 1,
        "entries": {
            **{pid: {"kind": "source", "docid": "a", "text": row["quote"], "turn": 0}
               for pid, row in records.items()},
            "d0": {"kind": "decision", "text": "UNTRUSTED", "turn": 0,
                   "references": [records["a:1"]]},
        },
    }
    atomic_json(tmp_path / "archive.json", archive)
    request = {"field": "code", "conditions": {"c1": "shipped", "c2": "renewed a year later"}}
    old = {"docid": "b", "quote": "Maple has code Amber and was shipped."}
    state = {
        "docs": {"b": old["quote"]},
        "challenge": {"first_step": 30, "subject": "Maple", "original": {
            "action": "finish", "argument": "Amber", "citations": [old]}},
    }
    original = deepcopy(state)
    proposal = {"subject": "Iris", "answer": "Indigo", "value_ids": ["a:0"],
                "refs": {"a:0": records["a:0"]}}

    def judge(q, subject, items, *, question):
        assert "UNTRUSTED" not in str((q, subject, items))
        if question == ia.SUPPORT:
            return {"value": 0.52 if "Iris" in subject else 0.9, "c1": 0.9, "c2": 0.1}
        if question == ce.SUPPORT and subject == "Iris" and q == "renewed a year later":
            assert any("2013" in text and "2014" in text for text in items.values())
            return dict.fromkeys(items, 0.91)
        return dict.fromkeys(items, 0.01)

    for provider in (judge, Mock(side_effect=AssertionError("checkpoint miss"))):
        state = deepcopy(original)
        reader = ConstraintEvidenceReader(
            tmp_path, "Which code?", provider, Mock(), snapshot_hash(archive), Mock(), 1
        )
        action = {}
        reader.rank_answers(state, action, 30, request, [deepcopy(proposal)], [0], {"b:0": old})
        reader.compare_submission(state, action, 30)
        assert action["argument"] == "Indigo"
        assert records["a:1"] in action["citations"]
        assert reader.execute(Mock(), state, action, 30, act) == {"submitted": True}
        assert state["historical_citations"] == ["a"]
        assert state["challenge"]["ranking"][0]["constraint_evidence"]["preserved"] == ["a:1"]


def test_provisional_winner_also_cites_new_verified_passages(tmp_path):
    archive = {"docs": {}, "turns": 0, "entries": {}}
    atomic_json(tmp_path / "archive.json", archive)
    text = "Vega uses tag Coral. " + "x " * 168 + "Vega is watertight."
    rows = passages("e", text)
    original = {"action": "finish", "argument": "Coral", "citations": [rows["e:0"]]}
    state = {"docs": {"e": text}, "challenge": {
        "first_step": 30, "subject": "Vega", "original": deepcopy(original)}}

    def judge(q, subject, items, *, question):
        if question == ia.SUPPORT:
            return {"value": 0.9, "c1": 0.04}
        return dict.fromkeys(items, 0.9 if question == ce.SUPPORT else 0.01)

    reader = ConstraintEvidenceReader(
        tmp_path, "Which tag?", judge, Mock(), snapshot_hash(archive), Mock(), 1
    )
    request = {"field": "tag", "conditions": {"c1": "watertight"}}
    action = {}
    reader.rank_answers(state, action, 30, request, [], [], {"e:0": rows["e:0"]})
    assert action["argument"] == original["argument"]
    assert action["citations"] == list(rows.values())
    assert state["challenge"]["original"] == original
    assert state["challenge"]["ranking"][0]["values"] == ["e:0"]


def test_control_is_metadata_only_and_rejects_replay(tmp_path):
    from .run_linked_fresh import FLAGS
    from .run_matrix import V2

    cfg = {
        **dict.fromkeys(FLAGS, True),
        "actor_protocol": CITED_PROTOCOL, "online_protocol": V2,
        "rival_followup": True, "cited_candidates": True, "fresh_linked": True,
        "planned_ids": list(range(11)), "retain_passes": [1, 2],
        "first_wave": [0], "task_ids": [0], "total_tasks": 1,
        "followup_unlocked": False, "status": "complete",
    }
    atomic_json(tmp_path / "manifest.json", cfg)
    trial = RivalTrial(tmp_path, 0)
    assert trial.evidence and trial.cited and not trial.released
    assert trial.ids == cfg["planned_ids"] and EVIDENCE_PROTOCOL != CITED_PROTOCOL
    atomic_json(tmp_path / "manifest.json", {**cfg, "replay_from": "old"})
    with pytest.raises(ValueError):
        RivalTrial(tmp_path, 0)
