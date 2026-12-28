import json
from unittest.mock import Mock

import pytest

from .indexed_memory import IndexedMemory
from .indexed_recall import VERIFY, pack, retrieve, route
from .live_memory import Evidence
from .memory import Memory, Snapshot
from .subspace_index import SubspaceIndex
from .subspace_writer import index_sources

QUERY = "Which unit is sealed and portable?"
PLAN = {
    "target": "unit",
    "owner": None,
    "conditions": {"sealed": ["sealed"], "portable": ["portable"]},
}
ROUTED = {
    "groups": [
        {
            "target": "unit",
            "owner": "",
            "conditions": [
                {"text": k, "labels": v} for k, v in PLAN["conditions"].items()
            ],
        }
    ]
}


def yes(q, scope, items, *, question):
    return dict.fromkeys(items, 0.9)


def fixture_index():
    idx = SubspaceIndex()
    idx.write("A", "Iris is sealed.", ["Iris", "sealed"], subject="Iris")
    idx.write("B", "Iris is portable.", ["Iris", "portable"], subject="Iris")
    idx.write("C", "Vega is portable.", ["Vega", "portable"], subject="Vega")
    return idx


def test_source_indexing_is_question_blind_grounded_and_scoped():
    idx = SubspaceIndex()
    idx.write("A", "Lin joined Atlas.")
    idx.write("B", "She built a reactor.")
    idx.write("C", "Lin built a reactor.")
    idx.write("D", "Nova holds a license.", ["Nova", "license"], subject="Nova")
    prompts = []

    def writer(prompt, system, *, response_schema):
        body = json.loads(prompt)
        assert set(body) == {"known", "excerpts"}
        assert "D" not in body["excerpts"]
        prompts.append(body)
        return json.dumps(
            {
                key: [
                    {
                        "owner": "Lin",
                        "labels": ["Atlas" if key == "A" else "reactor", "made up"],
                    }
                ]
                for key in body["excerpts"]
            }
        )

    stats = index_sources(idx, {"A": "one", "B": "one", "C": "two", "D": "two"}, writer)
    assert len(prompts) == 2 and stats == {
        "previous": 1,
        "examined": 3,
        "assigned": 3,
        "rejected": 3,
    }
    assert "made up" not in idx.spaces
    assert idx.resolve("Lin") is None
    assert idx.lookup({"x": ["Atlas"], "y": ["reactor"]})["entities"][
        "intersection"
    ] == ["Lin [one]"]
    assert idx.owners["reactor"]["Lin [one]"] == {"B"}
    assert idx.owners["reactor"]["Lin [two]"] == {"C"}


def test_index_rejects_an_invented_owner_without_discarding_grounded_mentions():
    idx = SubspaceIndex()
    idx.write("A", "Reactor commissioned.")
    writer = Mock(
        return_value=json.dumps({"A": [{"owner": "Invented", "labels": ["Reactor"]}]})
    )
    stats = index_sources(idx, {"A": "group"}, writer)
    assert stats["assigned"] == 0 and stats["rejected"] == 1
    assert idx.spaces["Reactor"] == {"A"} and not idx.owners


def test_separate_proofs_are_joined_by_one_owner_and_packed_together(tmp_path):
    idx = fixture_index()
    for i in range(80):
        idx.write(str(i), "Some other observation")
    file = tmp_path / "index.json"
    h = idx.save(file)
    restored = SubspaceIndex.load(file, h)
    result = retrieve(restored, QUERY, [PLAN], yes)
    group = result["groups"][0]
    assert result["checked"] == 3 and not result["expanded"]
    assert group["verified"]["intersection"] == ["Iris"]
    assert group["verified"]["difference"]["sealed"] == ["Vega"]
    assert group["passage_intersection"] == []
    assert result["order"][0] == ["A", "B"]
    assert not pack(result, str, len, 1)["delivered"]
    assert pack(result, str, len, 3)["delivered"] == [
        {"group": 0, "owner": "Iris", "ids": ["A", "B"]}
    ]
    assert restored.export() == idx.export()
    file.write_text(file.read_text().replace("Vega", "X"))
    with pytest.raises(ValueError, match="persistent"):
        SubspaceIndex.load(file, h)


def test_same_passage_can_contain_different_subjects():
    idx = SubspaceIndex()
    text = "Iris is sealed. Vega is portable."
    idx.write("X", text, ["sealed", "Iris"], subject="Iris")
    idx.write("X", text, ["portable", "Vega"], subject="Vega")

    def judge(q, c, items, *, question):
        scope = json.loads(c)
        return {
            k: float(
                scope["owner"]
                == {"portable": "Vega", "sealed": "Iris"}[scope["requirement"]]
            )
            for k in items
        }

    group = retrieve(idx, QUERY, [PLAN], judge)["groups"][0]
    assert group["passage_intersection"] == ["X"]
    assert group["verified"]["intersection"] == []
    assert group["bundles"] == []
    with pytest.raises(ValueError, match="conflicting"):
        idx.write("X", "replaced", [])


def test_unowned_mentions_and_semantic_expansion_cannot_invent_bindings():
    idx = SubspaceIndex()
    idx.write("X", "Iris is sealed", ["Iris", "sealed"], subject="Iris")
    idx.write("Y", "Iris is compact")
    idx.assign_mentions()
    idx.write("Z", "This can travel in a pocket.")

    def judge(q, c, items, *, question):
        if question != VERIFY:
            return dict.fromkeys(items, 0.9)
        condition = json.loads(c)["requirement"]
        return {
            k: float((k, condition) in {("X", "sealed"), ("Z", "portable")})
            for k in items
        }

    assert "Y" in idx.spaces["Iris"] and "Y" not in idx.owners["Iris"]["Iris"]
    result = retrieve(idx, QUERY, [PLAN], judge)
    assert result["expanded"] and len(result["discovery"]) == 3
    assert result["groups"][0]["verified"]["intersection"] == []
    assert result["groups"][0]["passage_scores"]["portable"] == {"Z": 1.0}


def test_jev_can_veto_a_false_owner_join_and_failure_cannot_be_a_score():
    idx = fixture_index()

    def no(q, c, items, *, question):
        return {
            k: float(k != "B" and json.loads(c)["requirement"] in v)
            for k, v in items.items()
        }

    group = retrieve(idx, QUERY, [PLAN], no)["groups"][0]
    assert group["candidates"]["entities"]["intersection"] == ["Iris"]
    assert group["verified"]["intersection"] == []
    with pytest.raises(ValueError, match="Incomplete"):
        retrieve(idx, QUERY, [PLAN], Mock(return_value={}))
    with pytest.raises(TimeoutError):
        retrieve(idx, QUERY, [PLAN], Mock(side_effect=TimeoutError))


def test_unlabeled_owned_field_is_checked_before_expansion():
    idx = SubspaceIndex()
    idx.write("a", "Iris is sealed", ["Iris", "sealed"], subject="Iris")
    idx.write("b", "It fits in one hand.", ["Iris", "weight"], subject="Iris")

    def judge(q, c, items, *, question):
        assert question == VERIFY
        return {
            k: float((k == "a") == (json.loads(c)["requirement"] == "sealed"))
            for k in items
        }

    out = retrieve(idx, QUERY, [PLAN], judge)
    assert out["groups"][0]["verified"]["intersection"] == ["Iris"]
    assert not out["expanded"]


def test_route_copies_clues_preserves_aliases_and_does_not_guess_an_owner():
    idx = fixture_index()
    idx.label("Iris", ["I."])
    idx.label("Vega", ["I."])
    assert idx.resolve("I.") is None
    guessed = {"groups": [{**ROUTED["groups"][0], "owner": "Iris"}]}
    call = Mock(side_effect=[json.dumps(guessed), json.dumps(ROUTED)])
    assert route(QUERY, idx, call) == [PLAN]
    assert call.call_count == 2
    assert "Iris is sealed" not in call.call_args.args[0]
    with pytest.raises(ValueError, match="Invalid indexed"):
        route("Who is red?", idx, Mock(return_value=json.dumps(ROUTED)))


def test_current_rows_and_cutoff():
    rows = tuple(
        Memory(
            str(i),
            i,
            "report",
            ("Iris", clue),
            clue,
            status,
            "Iris",
            "color",
            subject="Iris",
        )
        for i, (clue, status) in enumerate(
            [
                ("red", "confirmed"),
                ("amber", "confirmed"),
                ("blue", "proposed"),
                ("green", "withdrawn"),
            ],
            1,
        )
    )
    first = SubspaceIndex.from_snapshot(Snapshot(rows, through=1))
    assert set(first.text) == {"1"}
    mid = SubspaceIndex.from_snapshot(Snapshot(rows, through=3))
    assert set(mid.text) == {"2"} and "red" not in mid.spaces
    assert not SubspaceIndex.from_snapshot(Snapshot(rows, through=4)).text


def test_online_write_reload_and_historical_query(tmp_path):
    def complete(op, system, data, schema):
        if op == "index-route":
            result = json.loads(json.dumps(ROUTED))
            for clue in result["groups"][0]["conditions"]:
                clue["labels"] = [x for x in clue["labels"] if x in data["catalog"]]
            return result
        assert op == "write"
        name = data["spans"][0]["text"].split()[-1].strip(".")
        return {
            "records": [
                {
                    "span": 0,
                    "concepts": [name],
                    "status": "confirmed",
                    "subject": "wrong",
                    "table": "traits",
                    "row": name,
                }
            ]
        }

    file = tmp_path / "memory.jsonl"
    mem = IndexedMemory(file, complete, len, judge=yes)
    for k in ("sealed", "portable"):
        mem.observe(Evidence(k, "tool", f"Iris is {k}.", subject="Iris"))
    assert mem.index_file.exists()
    assert mem.index.owners["sealed"]["Iris"] == {"sealed:0"}
    assert "wrong" not in mem.index.owners
    before = mem.recall(QUERY, token_limit=500)
    restored = IndexedMemory(file, complete, len, judge=yes)
    assert restored.recall(QUERY, token_limit=500) == before
    assert set(before["delivered_ids"]) == {"sealed:0", "portable:0"}
    assert restored.recall(QUERY, token_limit=500, through=1)["delivered_ids"] == [
        "sealed:0"
    ]


def test_repeated_stem_requires_an_exact_coordinated_continuation():
    q = "Which unit works indoors in winter and in summer?"
    first = "works indoors in winter"
    second = "works indoors in summer"
    model = Mock(
        return_value=json.dumps(
            {
                "groups": [
                    {
                        "target": "unit",
                        "owner": "",
                        "conditions": [
                            {"text": first, "labels": []},
                            {"text": second, "labels": []},
                        ],
                    }
                ]
            }
        )
    )
    groups = route(q, fixture_index(), model)
    model.assert_called_once()
    assert groups[0]["conditions"] == {first: [], second: []}
    assert groups[0]["condition_spans"] == {second: ["works indoors", "in summer"]}
    view = retrieve(fixture_index(), q, groups, yes)
    assert view["groups"][0]["condition_spans"] == groups[0]["condition_spans"]


@pytest.mark.parametrize(
    "join", ["or in", "and not in", "but never in", "and only outside in"]
)
def test_shared_stem_may_not_skip_unmatched_words_or_alternatives(join):
    from .indexed_recall import condition_spans

    with pytest.raises(ValueError, match="Unmatched quote"):
        condition_spans(
            "works indoors in summer",
            f"It works indoors in winter {join} summer.",
            "works indoors in winter",
        )


def test_unresolved_request_is_checked_without_invented_owners():
    idx = fixture_index()
    model = Mock(return_value=json.dumps(ROUTED))
    q = "Who is red?"
    groups = route(q, idx, model, allow_unbound=True)
    assert model.call_count == 4
    assert groups[0]["conditions"] == {q: []} and groups[0]["owner"] is None
    assert len(groups[0]["unresolved_route"]) == 4
    judge = Mock(side_effect=yes)
    view = retrieve(idx, q, groups, judge)
    assert view["expanded"] and judge.call_count > 0
    assert all(c.args[0] == q for c in judge.call_args_list)
    assert not view["groups"][0]["bundles"]
    assert view["groups"][0]["unresolved_route"] == groups[0]["unresolved_route"]
    # Provider and recovery failures must not be recast as model guesses.
    with pytest.raises(ValueError, match="checkpoint"):
        route(q, idx, Mock(side_effect=ValueError("checkpoint")), allow_unbound=True)
