import json
from unittest.mock import Mock

import pytest

from .lab_trace import LabTrace, atomic_json, read_json
from .run_search_rival import RivalTrial, audit_openings
from .run_websearch import blocked_search
from .websearch_actor import question, score
from .websearch_env import load_source
from .websearch_question_first import POLICY, opening, prompt


@pytest.mark.parametrize("raw", [
    "not-json", "[]", '{"query":null}', '{"query":"Atlas Mars"}',
    '{"query":"Atlas Atlas"}', '{"query":"Atlas"}',
])
def test_unsupported_opening_uses_question_itself(raw):
    q = "When did Atlas launch?"
    assert opening(q, raw) == {
        "action": "search", "choice": "question_first", "argument": q,
        "source": "verbatim",
    }


@pytest.mark.parametrize("final", [False, True])
def test_opening_isolated_and_recovered_before_step_two(tmp_path, final):
    folder = tmp_path / "task-1"
    folder.mkdir()
    trace = LabTrace(folder)
    trace.timeline = folder / "actions.jsonl"
    memory = Mock()
    memory.recall.return_value = {"context": "Prior candidate"}
    q = "Which Atlas launch was in 2009?"
    raw = '{"query":"atlas launch 2009"}'
    actor = Mock()
    actor.run.side_effect = [
        raw,
        json.dumps(dict(choice="open:9", value="", note="", next_query="", passages=[])),
        json.dumps(dict(choice="finish:9:0", value="Lunar", note="", next_query="", passages=[])),
    ]
    env = Mock()
    env.search.side_effect = [ConnectionError(), '[{"docid":"9","snippet":"Lunar"}]']
    env.get_document.return_value = '{"docid":"9","text":"Lunar launched in 2009."}'
    reader = Mock(spec=["prepare", "policy", "execute"]) if final else None
    if reader:
        reader.policy = ""
        def execute(env, state, move, step, act):
            if step == 1:
                move["recall_progress"] = {"new": []}
            return act(env, state, move)
        reader.execute.side_effect = execute
    def run():
        return question(env, actor, memory, trace, folder, "Other context", q,
                        0, final, Mock(), question_first=True, history_reader=reader)
    with pytest.raises(ConnectionError):
        run()
    assert read_json(folder / "step-0.json")["pending"]["argument"] == "Atlas launch 2009"
    state = run()
    assert len(state["history"]) == 3 and state["history"][0]["action"] == "search"
    assert actor.run.call_count == 3 and memory.recall.call_count == 1
    assert actor.run.call_args_list[0].args == (prompt(q), POLICY)
    assert json.loads(prompt(q)) == {"current_question": q}
    second = json.loads(actor.run.call_args_list[1].args[0])
    assert second["remaining_steps"] == 29 and second["PCMS"] == "Prior candidate"
    assert second["main_question"] == "Other context" and "open:9" in second["choices"]
    call = {"turn": 0, "messages": [{"role":"system","content":POLICY},
            {"role":"user","content":prompt(q)}], "response":raw}
    (folder / "author_calls.jsonl").write_text(json.dumps(call) + "\n")
    row = {"id": 1, "questions": [q]}
    assert audit_openings(tmp_path, row)[0]["cited"] == ["9"]
    call["messages"][-1]["content"] = "Other context"
    (folder / "author_calls.jsonl").write_text(json.dumps(call) + "\n")
    with pytest.raises(ValueError, match="Unverified"):
        audit_openings(tmp_path, row)


def test_pending_review_holds_without_scoring_or_losing_the_action(tmp_path):
    row = {"id": 5, "questions": ["A", "B"]}
    state = {"answer": "", "history": [{}] * 29,
             "pending": {"review_input": {}, "review_stage": "Checking"}}
    path = tmp_path / "step-1.json"
    atomic_json(path, state)
    hold = blocked_search(tmp_path, row, 1, chat=True)
    assert hold["step"] == 30 and hold["remaining"] == 1
    assert read_json(path) == state
    atomic_json(path, {**state, "pending":{"action":"search"}})
    with pytest.raises(ValueError, match="Unexpected pending"):
        blocked_search(tmp_path, row, 1, chat=True)


@pytest.mark.parametrize("passes", [False, True])
def test_one_verified_final_required_for_release(passes):
    trial = object.__new__(RivalTrial)
    trial.ids = list(range(11))
    trial.rows = [{"questions": ["first", "last"]}]
    trial.rest = [{"questions": ["next", "last"]} for _ in range(10)]
    trial.released = False
    trial.qualified = Mock(return_value=passes)
    cfg = {"question_first": True, "followup_unlocked": False}
    summary = {"blocked": [], "tasks": 1, "success": int(passes)}
    assert len(trial.followup(None, cfg, None, summary)) == (10 if passes else 0)
    assert cfg["followup_unlocked"] is passes
    if passes:
        assert trial.followup(None, cfg, None, summary) == []
        assert cfg["task_ids"] == trial.ids and cfg["total_tasks"] == 11


@pytest.mark.parametrize("passes", [False, True])
def test_scorer_checks_the_saved_final_even_when_intermediate_scores_differ(tmp_path, passes):
    scorer = load_source()
    trial = object.__new__(RivalTrial)
    trial.ids = list(range(11))
    trial.first = [0]
    trial.question_first = True
    trial.identity = "test-version"
    trial.released = False
    row = {
        "id": 0, "questions": ["Select a river", "Name a city"],
        "answers": ["Exact Answer: River Cam", "Exact Answer: Oxford"],
    }
    trial.rows = [row]
    trial.rest = [dict(row, id=i) for i in trial.ids[1:]]
    folder = tmp_path / "task-0"
    folder.mkdir()
    results, calls, actions = [], [], []
    for turn, q in enumerate(row["questions"]):
        answer = (["Thames", "Oxford"] if passes else ["River Cam", "London"])[turn]
        raw = json.dumps({"query": q})
        calls.append({"turn": turn, "response": raw, "messages": [
            {"role": "system", "content": POLICY}, {"role": "user", "content": prompt(q)},
        ]})
        decision = opening(q, raw)
        actions.append({"title": "Search action", "data": {
            "turn": turn, "step": 1, "decision": decision, "observation": [{"docid":"9"}],
        }})
        state = {
            "history": [
                {**decision, "step":1, "error":None},
                {"step":2, "action":"get_document", "argument":"9"},
                {"step":3, "action":"finish", "argument":answer},
            ],
            "prior":"", "pending":None, "answer":answer, "queries":[q],
            "docs":{"9":answer}, "citations":[{"docid":"9", "quote":answer}],
        }
        atomic_json(folder / f"step-{turn}.json", state)
        results.append({"turn":turn, **score(scorer, state, row["answers"][turn])})
    for name, records in [("author_calls", calls), ("actions", actions), ("usage", [])]:
        (folder / f"{name}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
    assert [r["passed"] for r in results] == [not passes, passes]
    summary = {"blocked": [], "tasks": 1, "success": int(passes)}
    manifest = {"question_first": True, "followup_unlocked": False}
    atomic_json(folder / "results.json", [results[0], {**results[1], "passed":not passes}])
    with pytest.raises(ValueError, match="Score mismatch"):
        trial.followup(tmp_path, manifest, scorer, summary)
    assert not trial.released and not (tmp_path / "first-wave.json").exists()
    atomic_json(folder / "results.json", results)
    released = trial.followup(tmp_path, manifest, scorer, summary)
    assert [r["id"] for r in released] == (trial.ids[1:] if passes else [])
    assert read_json(tmp_path / "first-wave.json")["scores"][0]["passed"] is passes
    assert manifest["followup_unlocked"] is passes
