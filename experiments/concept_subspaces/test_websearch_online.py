"""Exercise fresh sessions, restart, source attribution and task boundaries."""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from . import run_websearch as runner
from .indexed_recall import VERIFY
from .lab_trace import atomic_json, read_json
from .websearch_replay import records


@pytest.mark.parametrize(
    "legacy, independent, efficient, matrix",
    [(False, False, False, False), (True, False, False, False), (False, True, False, False), (False, False, True, False), (False, False, False, True)],
)
def test_new_task_index_and_restart(tmp_path, legacy, independent, efficient, matrix):
    control = tmp_path / "ctrl"
    atomic_json(control, {"mode": "run", "revision": 1})
    mon = runner.Monitor(tmp_path, control)
    mod = SimpleNamespace(
        extract_exact_answer=str,
        normalize_answer=str,
        _split_gold_alternatives=lambda s: [s],
        answer_matches=lambda x, y: x == y,
    )
    tokenizer = Mock()
    tokenizer.encode.side_effect = lambda text, **kw: SimpleNamespace(ids=text.split())
    question = "Which unit is sealed and portable?"
    for i, name in enumerate(("Iris", "Vega"), 1):
        # Both tasks intentionally reuse the same passage IDs and question.
        row = {
            "id": i,
            "questions": ["Find a unit.", question],
            "answers": ["SCORER_ONLY"] * 2,
        }
        folder = tmp_path / f"task-{i}"
        env = Mock()
        env.search.return_value = json.dumps([{"docid": "7", "snippet": "lead only"}])
        env.get_document.return_value = json.dumps(
            {
                "docid": "7",
                "text": f"{name} is sealed. " + "x " * 165 + f"{name} is portable.",
            }
        )
        prompts = []
        actor = iter(
            [
                "first_search",
                "open:7",
                "finish:7:0",
                "first_search",
                "open:7",
                "finish:7:1",
            ]
        )

        def reply(messages, *, i=i, name=name, actor=actor, prompts=prompts, **kwargs):
            assert "SCORER_ONLY" not in str(messages)
            assert ("Iris" if i == 2 else "Vega") not in str(messages)
            data = json.loads(messages[-1]["content"])
            prompts.append(data)
            if "inventory" in data:
                answer = {"requirements":["sealed","portable"],
                          "candidates":[{"name":name,"origin":"7:0","probe":"check"}]}
            elif "subjects" in data:
                answer = {"marks":[{"candidate":"p","requirement":r,"status":"support","passage":"7:0"}
                                    for r in ("r1","r2","F")], "probe":"", "issue":""}
            elif "excerpts" in data:
                assert set(data) == {"known", "excerpts"} and question not in str(data)
                answer = {
                    k: [
                        {
                            "owner": name,
                            "labels": [
                                label
                                for label in ("sealed", "portable")
                                if label in text
                            ],
                        }
                    ]
                    for k, text in data["excerpts"].items()
                }
            elif "request" in data:
                answer = {
                    "groups": [
                        {
                            "owner": "",
                            "target": "unit",
                            "conditions": [
                                {"text": c, "labels": [c]}
                                for c in ("sealed", "portable")
                            ],
                        }
                    ]
                }
            elif "spans" in data:
                answer = {"records": []}
            else:
                if data["final"]:
                    assert ("competition" in data) == matrix
                    assert "portable." in data["PCMS"] and "sealed." in data["PCMS"]
                    assert "recall" in data["choices"]
                else:
                    assert data["PCMS"] == ""
                answer = {
                    "choice": next(actor),
                    "value": name,
                    "passages": [],
                    "note": "",
                    "next_query": "",
                }
            return {
                "choices": [
                    {
                        "message": {"content": json.dumps(answer)},
                        "finish_reason": "stop",
                    }
                ]
            }

        def judge(q, c, items, **kwargs):
            if kwargs.get("question") == VERIFY:
                requirement = json.loads(c)["requirement"]
                return {
                    k: 0.95 if requirement in text else 0.05 for k, text in items.items()
                }
            return dict.fromkeys(items, 0.95)

        client = Mock()
        client.complete.side_effect = reply
        with (
            patch.object(runner, "client_for", return_value=nullcontext(client)),
            patch.object(runner, "JevRelevance", return_value=judge),
        ):
            runner.run_task(
                row,
                mon,
                {},
                mod,
                env,
                tokenizer,
                persistent_subspaces=True,
                legacy_online=legacy,
                constraint_retrieval=independent,
                efficient_indexing=efficient,
                matrix=matrix,
            )
            assert mon.tasks[i]["scores"] == [0, 0]
            assert len([p for p in prompts if "excerpts" in p]) == 1
            index = folder / "online-1"
            saved = read_json(index / "indexed-recall.json")
            if independent:
                assert saved["discovery"] == {}
                rankings = saved["groups"][0]["constraint_rankings"]
                assert set(rankings) == {"sealed", "portable"}
                assert all(r["scanned"] == 2 for r in rankings.values())
            assert saved["delivered"] == [
                {"group": 0, "owner": f"{name} [7]", "ids": ["7:0", "7:1"]}
            ]
            assert read_json(index / "archive.json")["turns"] == 1
            assert len(list(records(folder / "pcms_memory.jsonl"))) == 1
            # Re-enter the last commit and repeat the projection with provider access disabled.
            trace = runner.SearchTrace(mon, i, folder)
            mon.active[i] = {"turn": 1}
            from .live_memory import Evidence

            if independent:
                from .websearch_incremental import ConstraintMemory as OnlineMemory
            elif efficient:
                from .websearch_incremental import EfficientMemory as OnlineMemory

                assert "constraint_rankings" not in saved["groups"][0]
            elif legacy:
                from .websearch_online import OnlineMemory
            else:
                from .websearch_incremental import OnlineMemory

            mem = OnlineMemory(
                folder / "pcms_memory.jsonl",
                None,
                lambda t: len(t.split()),
                trace,
                router=Mock(),
                judge=Mock(),
            )
            event = Evidence(**next(records(mem.path))["event"])
            mem.observe(event)
            mem.final_reader(question)
            assert mem.recall(question, token_limit=1024) == saved
            mem.judge.assert_not_called()
            mem.router.run.assert_not_called()
            atomic_json(index / "archive.json", {"turns": 2})
            with pytest.raises(ValueError, match="history changed"):
                mem.recall(question, token_limit=1024)


def test_online_rejects_old_files(tmp_path):
    (tmp_path / "task-1").mkdir()
    with pytest.raises(ValueError, match="empty run folder"):
        runner.run(tmp_path, tmp_path / "control.json", 4, persistent_subspaces=True)


def test_efficient_indexing_cannot_mix_independent_rankings(tmp_path):
    with pytest.raises(ValueError, match="v2 reader"):
        runner.run(
            tmp_path, tmp_path / "control.json", 4,
            persistent_subspaces=True, constraint_retrieval=True, efficient_indexing=True,
        )
