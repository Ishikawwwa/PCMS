import json
from unittest.mock import Mock, patch

import pytest

from . import adaptive_intersections as ai
from . import entity_discovery as ed
from . import independent_answers as ia
from .lab_server import Runs
from .lab_trace import atomic_json
from .run_matrix import Trial, check_replay_cost, gate
from .test_websearch_independent import (
    FACT,
    QUERY,
    ROLE,
    first_action,
    make_state,
    setup_reader,
)
from .websearch_actor import act
from .websearch_adaptive import AdaptiveReader
from .websearch_replay import snapshot_hash

REQ = {
    "role": "device",
    "field": ROLE,
    "conditions": {"c1": "sealed", "c2": "weighs ten grams"},
    "owners": ["device"],
}
A = {"pid": "a:0", "name": "Vega"}
B = {"pid": "b:0", "name": "Lyra"}
C = {"pid": "c:0", "name": "Sirius"}
SOURCES = {
    "a:0": {"docid": "a", "quote": FACT},
    "b:0": {"docid": "b", "quote": "Lyra includes the Vega device."},
    "c:0": {"docid": "c", "quote": "Sirius operates the Lyra assembly."},
}


def test_literal_plan_no_domain_assumptions():
    raw = {
        "subject": "invented category",
        "owners": ["device", "device", "imaginary", "the device"],
    }
    plan = ai.plan(QUERY, REQ, lambda *args: raw)
    assert plan["role"] == "unknown subject" and plan["owners"] == [
        "device",
        "the device",
    ]
    assert ai.criteria(plan)["owner0"] == "device"


def test_path_needs_each_verified_link_and_matching_owner():
    request = {**REQ, "owners": ["device", "assembly", "operator"]}
    layers = {"owner0": [A], "owner1": [B], "owner2": [C]}
    judge = Mock(side_effect=[{"edge0": 0.85}, {"edge0": 0.94}])
    paths, links = ai.backward_paths("Which label?", request, layers, SOURCES, judge)
    assert paths == [[A, B, C]] and len(links) == 2
    rows = [{"name": "unrelated", "supported": ["c1", "c1"]}]
    g = ai.gap_report(request, rows, paths, None)
    assert g["weak"] and g["depth"] == 0 and "c2" in g["gaps"]
    rows = [{"name": "Sirius", "supported": ["c1", "c2"]}]
    g = ai.gap_report(request, rows, paths, None)
    assert not g["weak"] and g["depth"] == 3 and not g["gaps"]
    paths, _ = ai.backward_paths(
        "Which label?", request, layers, SOURCES, Mock(return_value={"edge0": 0.05})
    )
    assert paths == [[A]]
    paths, _ = ai.backward_paths(
        "Which label?",
        request,
        {"owner0": [A], "owner2": [C]},
        SOURCES,
        Mock(side_effect=AssertionError),
    )
    assert paths == [[A]]


def test_a_lower_ranked_unexplored_lead_may_be_chosen():
    leads = [
        {"origin": str(i), "query": f"item {i}", "preview": f"Lead {i}"}
        for i in range(8)
    ]

    def plan(policy, data, schema):
        assert "lead0" not in data["leads"] and len(data["leads"]) == 7
        return {"choice": "lead6", "target": "c2", "query": "fabricated lead"}

    probe = ai.next_probe(
        QUERY, REQ, {"gaps": {"c2": "weight"}}, [], [], leads, ["ITEM 0"], plan
    )
    assert probe["query"] == "item 6" and probe["origin"] == "6"
    repeat = Mock(return_value={"choice": "new", "target": "c2", "query": "ITEM  0"})
    assert not ai.next_probe(
        QUERY, REQ, {"gaps": {"c2": "weight"}}, [], [], leads, ["item 0"], repeat
    )


def test_singleton_and_ownership_do_not_require_a_rejected_rival():
    records = {
        **SOURCES,
        "a:0": {"docid": "a", "quote": "Vega has label Orchid. Iris has label Sand."},
    }
    parent = {
        "answer": "Orchid",
        "subject": "Vega",
        "value_ids": ["a:0"],
        "refs": records,
    }
    opts = [
        {"owner": "Iris", "role": "label", "value": "Sand"},
        {"owner": "Invented", "role": "label", "value": "Orchid"},
        {"owner": "Iris", "role": "label", "value": "ghost"},
    ]
    ask = Mock(return_value={"values": opts})
    choices = list(ai.alternatives(records, [parent], [[A, B]], ROLE, ask, Mock()))
    assert len(choices) == 1 and choices[0]["subject"] == "Iris"
    assert list(choices[0]["refs"]) == ["a:0"]
    ask.return_value = {
        "values": [{"owner": "Vega", "role": "label", "value": "Orchid"}]
    }
    fresh = list(ai.alternatives(records, [], [[A, B]], ROLE, ask, Mock()))
    assert len(fresh) == 1 and set(fresh[0]["refs"]) == {"a:0", "b:0"}


def test_unknown_does_not_demote_a_verified_first_answer():
    reader = AdaptiveReader.__new__(AdaptiveReader)
    reader.records = SOURCES
    reader.query = QUERY
    reader.paths = [[A]]
    reader.checked = Mock()
    reader.trace = Mock()
    reader.turn = 0
    reader.ask = Mock(
        return_value={"values": [{"owner": "Vega", "role": "label", "value": "Orchid"}]}
    )
    initial = {
        "subject": "Vega",
        "answer": "other",
        "value_ids": ["a:0"],
        "refs": {"a:0": SOURCES["a:0"]},
    }
    grade = {
        "grade": 1,
        "conflicts": [],
        "supported_conditions": ["c1"],
        "value_check": {"verdict": "supported"},
    }
    with patch.object(ed, "verify", return_value={**grade, "grade": -1}) as verify:
        assert reader.refine(
            REQ, [initial], [grade], ["provisional"], 0, "retained"
        ) == (0, "retained")
        assert verify.call_count == 1
    reader.ask.side_effect = ValueError("provider unavailable")
    with pytest.raises(ValueError, match="provider unavailable"):
        reader.optional(ai.NEXT, {}, {})


def test_observe_then_replan_under_normal_step_limit_and_resume(tmp_path):
    setup_reader(tmp_path, [], Mock())
    archive = json.loads((tmp_path / "archive.json").read_bytes())
    scans = []

    def judge(q, concept, items, *, question):
        if question == ed.CLUE:
            scans.extend(json.loads(concept))
        if question == ed.CONFLICT:
            return dict.fromkeys(items, 0.01)
        if question == ed.IDENTITY:
            return dict.fromkeys(items, 0.95 if "Vega" in concept else 0.02)
        return dict.fromkeys(items, 0.95)

    def model(prompt, policy, **kwargs):
        data = json.loads(prompt)
        assert "SECRET_LEAD" not in prompt and "SECRET_DECISION" not in prompt
        if policy == ia.ATTRIBUTE:
            raw = {"field": ROLE, "constraints": list(REQ["conditions"].values())}
        elif policy == ai.ROUTE:
            raw = {"subject": "device", "owners": ["device"]}
        elif policy == ed.EXTRACT:
            have = "c:0" in data["passages"]
            found = have or data["condition"] == "sealed"
            raw = {
                "entities": [{"name": "Vega", "source": "c:0" if have else "a:0"}]
                if found
                else []
            }
        elif policy == ai.NEXT:
            assert "condition2" in data["gaps"]
            raw = {"choice": "new", "target": "condition2", "query": "device weight"}
        elif policy == ia.READ:
            raw = {"subject": "", "answer": "", "value_ids": [], "identity_ids": []}
        elif policy == ai.INTERPRET:
            raw = {
                "values": [{"owner": "Vega", "role": "device label", "value": "Orchid"}]
            }
        elif policy == ed.VALUE:
            raw = {
                "verdict": "supported" if data["subject"] == "Vega" else "contradicted",
                "sources": list(data["passages"]),
            }
        else:
            raise AssertionError(policy)
        return json.dumps(raw)

    def make_reader(j, m):
        analyst = Mock()
        analyst.run.side_effect = m
        reader = AdaptiveReader(
            tmp_path, QUERY, j, Mock(), snapshot_hash(archive), analyst, 0
        )
        reader.seed({"a:0": 0.001})
        return reader

    r = make_reader(judge, model)
    state = make_state()
    op = first_action()
    r.review(state, op, 27)
    assert op["action"] == "search" and op["argument"] == "device weight"
    env = Mock()
    env.search.return_value = json.dumps(
        [{"docid": doc, "snippet": "preview"} for doc in ["a", "c"]]
    )
    env.get_document.return_value = json.dumps({"docid": "c", "text": FACT})
    r.execute(env, state, op, 27, act)
    move = r.continuation(state, 28)
    assert move["action"] == "get_document" and move["argument"] == "c"
    r.execute(env, state, move, 28, act)
    checkpoint = json.dumps(state)
    move = r.continuation(state, 29)
    r.review(state, move, 29)
    assert move["argument"] == "Orchid" and move["action"] == "finish"
    assert [s["weak"] for s in state["challenge"]["rounds"]] == [True, False]
    assert scans == ["a:0", "b:0", "c:0"]
    assert r.execute(env, state, move, 29, act) == {"submitted": True}
    state = json.loads(checkpoint)
    restored = make_reader(Mock(side_effect=AssertionError), AssertionError)
    again = restored.continuation(state, 29)
    restored.review(state, again, 29)
    assert again == move
    assert json.loads((tmp_path / "archive.json").read_bytes()) == archive


def test_reserve_and_rejected_action_budget():
    r = AdaptiveReader.__new__(AdaptiveReader)
    s = make_state()
    assert r.continuation(s, 20) is None
    assert "review_input" in r.continuation(s, 21)
    s["history"] = [{"error": "rejected"}] * 3
    assert "review_input" in r.continuation(s, 4)
    assert r.investigate(s, {"probes": []}, {}, 29) is None


@pytest.mark.parametrize(
    "price,extra,expected",
    [(199.99, 0, True), (200, 0, False), (250, 0, False), (120, None, False)],
)
def test_cost_gate_and_follow(tmp_path, price, extra, expected):
    trial = Trial(tmp_path, adaptive=True)
    assert trial.discovery and trial.independent and not trial.roles
    lab = Runs(tmp_path)
    name = "concept-subspaces-lab-websearch-synthetic"
    folder = tmp_path / name
    (folder / "preflight").mkdir(parents=True)
    (folder / "preflight/usage.jsonl").write_text(
        json.dumps({"cost_rub": price}) + "\n" + json.dumps({"cost_rub": extra}) + "\n"
    )
    atomic_json(
        folder / "search-summary.json",
        {"known_rub": price, "requests": 2, "unpriced": int(extra is None)},
    )
    report = gate(range(4), range(7), range(11))
    check_replay_cost(folder, report)
    assert report["qualified"] is expected
    assert report["unpriced"] == int(extra is None)
    lab.children[name] = Mock()
    lab.children[name].wait.return_value = 0
    atomic_json(lab.control_path(name), {"mode": "run"})
    atomic_json(
        folder / "manifest.json",
        {
            "status": "complete",
            "adaptive_intersections": True,
            "entity_discovery": True,
        },
    )
    atomic_json(folder / "gate.json", report)
    with patch.object(lab, "launch_search") as start:
        lab.follow_matrix(name, "baseline", "fresh")
        if expected:
            start.assert_called_once_with(
                "fresh",
                matrix_from="baseline",
                matrix_gate=name,
                adaptive_intersections=True,
            )
        else:
            start.assert_not_called()
    atomic_json(
        folder / "search-summary.json", {"known_rub": 0, "requests": 2, "unpriced": 1}
    )
    with pytest.raises(ValueError, match="inconsistent"):
        check_replay_cost(folder, report)
