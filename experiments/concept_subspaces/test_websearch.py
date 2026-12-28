"""Offline regression tests for evidence, recovery and scoring isolation."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from .lab_trace import LabStopped, LabTrace, atomic_json
from .run_websearch import Monitor, enqueue, metrics, run_task, summarize
from .websearch_actor import decision, question, resolve, score, validate
from .websearch_env import load_source


class Actor:
    def __init__(self):
        self.calls = []
        self.moves = [
            ("first_search", "sample river"),
            ("open:17", ""),
            ("finish:17:0", "River Cam"),
        ]

    def run(self, prompt, *args, **kwargs):
        self.calls.append(prompt)
        choice, value = self.moves.pop(0)
        if choice not in kwargs["response_schema"]["properties"]["choice"]["enum"]:
            raise AssertionError("Move unavailable")
        return json.dumps(
            {
                "choice": choice,
                "value": value,
                "passages": [],
                "next_query": "other stream",
                "note": "",
            }
        )


class TestSearch(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.trace = LabTrace(self.folder)
        self.memory = SimpleNamespace(
            recall=lambda *a, **kw: {"context": "prior"},
            observe=lambda e: self.writes.append(e),
        )
        self.writes = []
        self.actor = Actor()
        self.env = SimpleNamespace(
            search=lambda q: '[{"docid":"17","snippet":"River Cam"}]',
            get_document=lambda i: '{"docid":"17","text":"River Cam flows here."}',
        )

    def run_question(self):
        return question(
            self.env,
            self.actor,
            self.memory,
            self.trace,
            self.folder,
            "What river?",
            "River name?",
            0,
            False,
            lambda *a: None,
        )

    def test_interruption_after_model_before_tool(self):
        read = self.env.get_document
        self.env.get_document = lambda i: (_ for _ in ()).throw(ConnectionError())
        with self.assertRaises(ConnectionError):
            self.run_question()
        self.assertEqual(len(self.actor.calls), 2)
        self.env.get_document = read
        self.memory.recall = lambda *a, **kw: self.fail("duplicate recall")
        result = self.run_question()
        self.assertEqual(len(self.actor.calls), 3)
        self.assertEqual(len(result["history"]), 3)
        self.assertIn("Document 17: River Cam flows", self.writes[0].text)
        self.assertNotIn("passed", self.writes[0].text)
        self.assertEqual(result, self.run_question())

    def test_mask_repetition_and_force_unread_sources(self):
        state = {
            "prior": "",
            "seen": {"1": "hit", "2": "new"},
            "docs": {"1": "source."},
            "queries": ["alpha", "beta"],
            "history": [
                {"action": "search", "next_query": q} for q in ["ALPHA", " beta "]
            ],
        }
        menu, schema, spans = decision(state, "query", "main", False)
        self.assertEqual(menu["choices"], ["open:2", "finish:1:0"])
        self.assertEqual(schema["properties"]["choice"]["enum"], menu["choices"])
        self.assertNotIn("open:1", menu["unread"])
        self.assertEqual(menu["searches"], {})
        with self.assertRaises(ValueError):
            resolve({"choice": "search:0"}, menu, spans)
        state["history"].append({"action": "get_document", "next_query": "gamma"})
        menu, _, _ = decision(state, "query", "main", False)
        self.assertEqual(list(menu["searches"].values()), ["gamma"])
        state["history"].append({"action": "get_document", "next_query": "Delta"})
        menu, _, _ = decision(state, "query", "main", False)
        self.assertFalse(menu["unread"])
        self.assertTrue(menu["searches"])

    def test_preserve_quotes_and_bound_history(self):
        state = {
            "prior": "context",
            "seen": {"2": "other"},
            "docs": {"1": "validated source"},
            "queries": ["prior"],
            "history": [
                {"action": "search", "note": "abc" * 140, "next_query": "prior"}
            ]
            * 28,
        }
        menu, _, spans = decision(state, "query", "main", False)
        self.assertEqual(menu["recent_runs"], [["search", 28]])
        self.assertEqual(len(menu["recent_notes"]), 1)
        self.assertLessEqual(len(menu["recent_notes"][0]), 160)
        raw = {
            "choice": "open:2",
            "value": "",
            "passages": ["1:0"],
            "next_query": "",
            "note": "",
        }
        state["pinned"] = resolve(raw, menu, spans)["keep"]
        state["docs"]["2"] = "unrelated passage"
        state["history"].append({"action": "get_document"})
        menu, _, spans = decision(state, "query", "main", False)
        self.assertTrue(all(i.startswith("finish:") for i in menu["choices"]))
        move = resolve(dict(raw, choice="finish:1:0", value="supported"), menu, spans)
        self.assertEqual(
            move["citations"], [{"docid": "1", "quote": "validated source"}]
        )
        self.assertIsNone(validate(move, state))
        with self.assertRaises(ValueError):
            resolve(dict(raw, choice="finish:1:0", passages=["999:1"]), menu, spans)

    def test_score_is_post_action(self):
        mod = load_source()
        state = self.run_question()
        partial = score(mod, state, "Exact Answer: River Cam tributary")
        self.assertTrue(partial["passed"])
        self.assertFalse(partial["exact"])
        self.assertFalse(score(mod, state, "Exact Answer: River Dee")["passed"])
        self.assertFalse(
            any("tributary" in s or "River Dee" in s for s in self.actor.calls)
        )
        self.assertTrue(
            validate(
                {
                    "action": "finish",
                    "argument": "guess",
                    "citations": [{"docid": "17", "quote": "not in the document"}],
                },
                state,
            )
        )

    def test_progress_does_not_count_partial_tasks(self):
        row = {"id": 5, "questions": ["a", "b"]}
        r = {"passed": True, "exact": True, "answer": "a"}
        partial = summarize(row, [r])
        complete = summarize(row, [dict(r, passed=False), r])
        counts = metrics([partial, complete])
        self.assertEqual(
            (
                counts["success"],
                counts["tasks"],
                counts["correct"],
                counts["questions"],
            ),
            (1, 1, 2, 3),
        )

    def test_stop_does_not_score(self):
        path = self.folder / "control.json"
        atomic_json(path, {"mode": "stop", "revision": 2})
        m = Monitor(self.folder, path)
        with self.assertRaises(LabStopped):
            m.before(3, "score")
        self.assertEqual(m.publish()["questions"], 0)

    def test_chat_refusal_holds_only_this_task_and_checks_saved_state(self):
        from unittest.mock import MagicMock, patch

        from constraint_memory.polza import ChatRefused

        from . import run_websearch as runner
        path = self.folder / "control.json"
        atomic_json(path, {"mode": "run", "revision": 0})
        m = Monitor(self.folder, path)
        row = {"id": 21, "questions": ["a", "b", "c"]}
        folder = self.folder / "task-21"
        folder.mkdir()
        prev = [{"passed": True, "exact": True, "answer": "A"}]
        atomic_json(folder / "results.json", prev)
        m.tasks[21] = summarize(row, prev)
        saved = {"pending": None, "history": [{}, {}, {}], "answer": ""}
        atomic_json(folder / "step-1.json", saved)
        with patch.object(runner, "client_for", return_value=MagicMock()), \
                patch.object(runner, "question", side_effect=ChatRefused("/chat/completions", b"moderation")):
            run_task(row, m, {}, None, None, None)
        self.assertFalse(m.cancel.is_set())
        self.assertFalse(m.active)
        recovered = Monitor(self.folder, path)
        queue = []
        enqueue(row, folder, prev, recovered, queue)
        enqueue({"id": 22, "questions": ["next"]}, self.folder / "task-22", [], recovered, queue)
        self.assertEqual([r["id"] for r in queue], [22])
        report = recovered.publish()
        self.assertEqual((report["questions"], report["correct"]), (1, 1))
        marker, = report["blocked"]
        self.assertEqual((marker["turn"], marker["step"], marker["remaining"]), (1, 4, 2))
        self.assertEqual(json.loads((folder / "results.json").read_bytes()), prev)
        atomic_json(folder / "step-1.json", dict(saved, history=[]))
        with self.assertRaises(ValueError):
            enqueue(row, folder, prev, recovered, queue)

    def test_chat_refusal_during_memory_read_and_write(self):
        from .run_websearch import blocked_search
        row = {"id": 21, "questions": ["a", "b"]}
        self.assertEqual(blocked_search(self.folder, row, 0, chat=True)["step"], 1)
        atomic_json(self.folder / "step-0.json", {"history": [{}], "answer": "A"})
        marker = blocked_search(self.folder, row, 0, chat=True)
        self.assertEqual(marker["step"], 1)
        atomic_json(self.folder / "blocked.json", marker)
        (self.folder / "pcms_memory.jsonl").write_text("changed")
        with self.assertRaises(ValueError):
            enqueue(row, self.folder, [], None, [])

    def test_access_denial_does_not_skip_tasks(self):
        from unittest.mock import MagicMock, patch

        from constraint_memory.polza import ChatRefused

        from . import run_websearch as runner
        path = self.folder / "control.json"
        atomic_json(path, {"mode": "run", "revision": 0})
        m = Monitor(self.folder, path)
        with (
            patch.object(runner, "client_for", return_value=MagicMock()),
            patch.object(runner, "question", side_effect=ChatRefused("/chat/completions", b"access denied")),
            self.assertRaises(ChatRefused),
        ):
            run_task({"id": 21, "questions": ["q"]}, m, {}, None, None, None)
        self.assertTrue(m.cancel.is_set())
        self.assertFalse(m.blocked)

    def test_content_refusal_preserves_prefix_and_releases_worker(self):
        from unittest.mock import MagicMock, patch

        from constraint_memory.polza import EmbeddingRefused

        from . import run_websearch as runner
        path = self.folder / "control.json"
        atomic_json(path, {"mode": "run", "revision": 0})
        m = Monitor(self.folder, path)
        row = {"id": 19, "questions": ["a", "b", "c"]}
        folder = self.folder / "task-19"
        folder.mkdir()
        prev = [{"passed": True, "exact": True, "answer": "A"}]
        atomic_json(folder / "results.json", prev)
        m.tasks[19] = summarize(row, prev)
        saved = {"pending": {"action": "search", "argument": "unmodified"}, "history": []}
        atomic_json(folder / "step-1.json", saved)
        refused = EmbeddingRefused("/embeddings", b"content_filter")
        with patch.object(runner, "client_for", return_value=MagicMock()), \
                patch.object(runner, "question", side_effect=refused):
            run_task(row, m, {}, None, None, None)
        self.assertFalse(m.cancel.is_set())
        self.assertFalse(m.active)
        recovered = Monitor(self.folder, path)
        queue = []
        enqueue(row, folder, prev, recovered, queue)
        enqueue({"id": 20, "questions": ["another"]}, self.folder / "task-20", [], recovered, queue)
        self.assertEqual([item["id"] for item in queue], [20])
        report = recovered.publish()
        self.assertEqual(report["blocked"][0]["remaining"], 2)
        self.assertEqual((report["tasks"], report["questions"], report["correct"]), (0, 1, 1))
        atomic_json(folder / "step-1.json", dict(saved, history=[{}]))
        with self.assertRaises(ValueError):
            enqueue(row, folder, prev, recovered, queue)
