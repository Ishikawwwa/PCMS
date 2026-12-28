import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from . import clues
from .lab_trace import atomic_json, read_json
from .websearch_actor import question
from .websearch_clues import ClueReader, audit
from .websearch_replay import FrozenMemory, snapshot_hash


class ClueTests(unittest.TestCase):
    def test_request_only(self):
        question_text = "Which yellow machine runs overnight and has two blue wheels?"
        raw = json.dumps(
            {
                "first": "yellow machine",
                "second": "silver bulldozer",
                "third": "machine yellow",
            }
        )
        result = clues.plan(question_text, raw)
        self.assertEqual(result["model_queries"], 1)
        self.assertEqual(len(result["queries"]), 3)
        for q in result["queries"]:
            self.assertTrue(set(q.split()) <= set(clues.tokens(question_text)))
        self.assertEqual(len(clues.plan(question_text, "{")["queries"]), 3)

    def test_overlap(self):
        a = {"id": "a", "text": "Oak Bridge", "score": 0.9}
        b = {**a, "id": "b"}
        self.assertFalse(clues.fuse([[a], [a]], "")["overlap"])
        self.assertFalse(clues.fuse([[a, b]], "")["overlap"])
        self.assertEqual(
            clues.fuse([[a], [b]], "")["overlap"][0]["phrase"], "Oak Bridge"
        )

    def test_budget_and_resume(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            directory = root / "planner"
            directory.mkdir()
            request = "Find yellow machine with blue wheels running overnight"
            raw = json.dumps(
                {
                    "first": "yellow machine",
                    "second": "blue wheels",
                    "third": "running overnight",
                }
            )
            archive = {
                "entries": {
                    "7:0": {
                        "kind": "source",
                        "text": "blue wheels",
                        "docid": "7",
                        "turn": 0,
                    }
                },
                "docs": {"7": "blue wheels"},
            }
            atomic_json(root / "archive.json", archive)
            planner = Mock(directory=directory)
            planner.run.return_value = raw
            trace = Mock()
            env = Mock()
            env.search.side_effect = lambda q: json.dumps(
                [{"docid": q.split()[0], "snippet": "Oak Bridge"}]
            )
            actor = Mock()
            actor.run.side_effect = InterruptedError
            judge = lambda q, c, p: dict.fromkeys(p, 0.5)

            def execute():
                reader = ClueReader(root, request, judge, trace, snapshot_hash(archive))
                reader.planner = planner
                question(
                    env,
                    actor,
                    FrozenMemory(request, "previous guess"),
                    trace,
                    root,
                    request,
                    request,
                    0,
                    True,
                    Mock(),
                    candidate_check=True,
                    history_reader=reader,
                )

            for _ in range(2):
                with self.assertRaises(InterruptedError):
                    execute()
            planner.run.assert_called_once_with(
                request, clues.POLICY, response_schema=clues.SCHEMA
            )
            self.assertEqual(env.search.call_count, 3)
            menu = json.loads(actor.run.call_args.args[0])
            self.assertEqual(menu["remaining_steps"], 27)
            self.assertEqual(menu["PCMS"], "previous guess")
            self.assertIn("7:0", menu["passages"])
            self.assertEqual(len(menu["independent_clues"]["queries"]), 3)
            log = directory / "author_calls.jsonl"
            messages = [
                {"role": "system", "content": clues.POLICY},
                {"role": "user", "content": request},
            ]
            log.write_text(
                json.dumps({"messages": messages, "response": raw}) + "\n",
                encoding="utf-8",
            )
            history = read_json(root / "step-0.json")["history"]
            self.assertEqual(audit(root, request, history), 3)
            with self.assertRaises(ValueError):
                audit(root, "different request", history)
