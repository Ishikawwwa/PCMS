import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

from .lab_trace import atomic_json, read_json
from .websearch_actor import question
from .websearch_history import HistoryReader, build_history
from .websearch_progress import ProgressReader, record_novelty
from .websearch_replay import FrozenMemory, snapshot_hash


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        (self.path / "pcms_memory.jsonl").write_text(
            json.dumps(
                {
                    "event": {
                        "id": "session-1",
                        "text": "Question: What is the width?\nPrior response (unverified): 7 cm",
                    }
                }
            )
            + "\n"
        )
        atomic_json(
            self.path / "step-0.json",
            {
                "pending": None,
                "answer": "7 cm",
                "citations": [],
                "docs": {"42": "Orchid width is 9 cm."},
                "history": [
                    {"action": "search", "argument": "Orchid", "step": 1, "error": None}
                ],
            },
        )
        atomic_json(self.path / "step-1.json", {"answer": "do not read"})
        self.raw = build_history(
            self.path,
            1,
            {
                (0, 1): {
                    "decision": {"action": "search", "argument": "Orchid"},
                    "observation": [{"docid": "43", "snippet": "Orchid 11 cm"}],
                },
                (1, 1): {"observation": "do not read"},
            },
        )
        self.folder = self.path / "trial"
        self.folder.mkdir()
        atomic_json(self.folder / "archive.json", self.raw)
        self.goal = "Orchid width?"
        self.judge = Mock(side_effect=lambda q, c, p: dict.fromkeys(p, 0.8))
        self.trace = Mock()

    def reader(self):
        return HistoryReader(
            self.folder, self.goal, self.judge, self.trace, snapshot_hash(self.raw)
        )

    def test_isolation(self):
        self.assertNotIn("do not read", json.dumps(self.raw))
        self.assertEqual(self.raw["entries"]["d0"]["kind"], "decision")
        self.assertEqual(self.raw["entries"]["l0_1_0"]["kind"], "lead")
        atomic_json(self.folder / "archive.json", {})
        with self.assertRaises(ValueError):
            self.reader()

    def test_inspection_excludes_recall(self):
        reader = ProgressReader(
            self.folder, self.goal, self.judge, self.trace, snapshot_hash(self.raw)
        )
        menu = {"check_stage": "inspect", "choices": ["open:7"], "remaining_steps": 20}
        schema = {"properties": {"choice": {}}}
        reader.prepare({}, menu, schema, {})
        self.assertEqual(menu["choices"], ["open:7"])
        self.assertEqual(schema["properties"]["choice"]["enum"], ["open:7"])
        with self.assertRaises(ValueError):
            reader.resolve({"value": "width", "passages": []}, menu, {})

    def test_recall_resumes_only_after_progress(self):
        reader = ProgressReader(
            self.folder, self.goal, self.judge, self.trace, snapshot_hash(self.raw)
        )
        state = {}
        for i, focus in enumerate(("width", "Orchid width", "width"), 1):
            if i == 3:
                # A non-recall action can unlock the same archive after a stall.
                self.assertTrue(state["recall_stalled"])
                reader.execute(
                    None,
                    state,
                    {"action": "get_document"},
                    i,
                    lambda *a: {"text": "new"},
                )
            reader.execute(
                None, state, {"action": "recall", "argument": focus}, i, None
            )
            self.assertEqual(state["recall_stalled"], i > 1)
        self.assertEqual(self.judge.call_count, 2)
        reader.execute(
            None,
            state,
            {"action": "get_document"},
            4,
            lambda *a: {"error": "unavailable"},
        )
        atomic_json(self.folder / "step-0.json", state)
        restored = read_json(self.folder / "step-0.json")
        resume = ProgressReader(
            self.folder, self.goal, self.judge, self.trace, snapshot_hash(self.raw)
        )

        def choices():
            menu = {"choices": ["open:7"], "remaining_steps": 20, "passages": {}}
            resume.prepare(
                restored,
                menu,
                {"properties": {"choice": {}, "passages": {"items": {}}}},
                {},
            )
            self.assertIn("42:0", menu["passages"])
            return menu["choices"]

        self.assertNotIn("recall", choices())
        resume.execute(
            None, restored, {"action": "get_document"}, 5, lambda *a: {"text": "new"}
        )
        self.assertIn("recall", choices())

    def test_duplicate_content_with_different_keys(self):
        state = {}
        self.assertEqual(
            record_novelty(state, {"x": {"kind": "source", "text": "Abc Z"}}), ["x"]
        )
        self.assertEqual(
            record_novelty(state, {"y": {"kind": "source", "text": "abc   z"}}), []
        )
        self.assertEqual(
            record_novelty(state, {"z": {"kind": "source", "text": "abc 9"}}), ["z"]
        )

    def test_recover_and_cite(self):
        calls = []

        def actor(prompt, policy, response_schema):
            data = json.loads(prompt)
            calls.append(data)
            choice = [
                "recall",
                "search:0",
                "open:7",
                "check_candidate",
                "open:8",
                "finish:42:0",
            ][len(calls) - 1]
            self.assertIn(choice, data["choices"])
            self.assertEqual(
                data["choices"], response_schema["properties"]["choice"]["enum"]
            )
            return json.dumps(
                {
                    "choice": choice,
                    "value": "9 cm" if choice.startswith("finish") else "width",
                    "passages": [],
                    "note": "",
                    "next_query": "Orchid" if len(calls) == 1 else "Orchid width",
                    "candidate": "Orchid",
                    "fit": "supported",
                    "test": "width",
                }
            )

        responses = iter([TimeoutError(), 7, 8])

        def search(query):
            val = next(responses)
            if isinstance(val, Exception):
                raise val
            return json.dumps([{"docid": str(val), "snippet": "Orchid"}])

        env = SimpleNamespace(
            search=search,
            get_document=lambda k: json.dumps({"docid": k, "text": "Orchid"}),
        )

        def run():
            return question(
                env,
                SimpleNamespace(run=actor),
                FrozenMemory(self.goal, "prior"),
                self.trace,
                self.folder,
                self.goal,
                self.goal,
                0,
                True,
                Mock(),
                candidate_check=True,
                history_reader=self.reader(),
            )

        with self.assertRaises(TimeoutError):
            run()
        self.assertEqual(
            read_json(self.folder / "step-0.json")["pending"]["argument"], "Orchid"
        )
        result = run()
        self.assertEqual(len(calls), 6)
        self.assertEqual(self.judge.call_count, 3)
        self.assertNotIn("history", calls[0])
        self.assertEqual(calls[1]["passages"], {"42:0": "Orchid width is 9 cm."})
        self.assertEqual(result["historical_citations"], ["42"])
        self.assertEqual(result["answer"], "9 cm")
        self.assertEqual(result["citations"][0]["quote"], self.raw["docs"]["42"])
