import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from .lab_trace import atomic_json
from .linked_recall import SUPPLEMENT, render, routing_input
from .websearch_linked import LinkedReader
from .websearch_replay import snapshot_hash


class LinkedRecallTest(unittest.TestCase):
    def setUp(self):
        self.q = "Where should the vehicle go?"
        self.src = {"kind": "source", "text": "Engine fault", "docid": "p", "turn": 0}
        self.lead = dict(self.src, kind="lead", text="Mechanic at Elm Street")
        self.entries = {
            "p:0": self.src,
            "l": self.lead,
            "d": dict(self.src, kind="decision", text="Unverified guess"),
            "x": dict(self.lead, docid="different", text="Unrelated"),
        }
        self.selected = dict(
            primary="l",
            second="p:0",
            relation="Possible location",
            connection="Repair",
            lookup="diagnostics",
        )

    def test_preview_binding_and_incomplete_scans(self):
        def judge(q, focus, items, *, question):
            self.assertEqual(question, SUPPLEMENT)
            self.assertEqual(items, {"l": self.lead["text"]})
            return {"l": 0.9}

        args = (self.q, {"p:0": self.src}, self.entries)
        candidates = routing_input(*args, {"p:0": 0.7}, judge)
        self.assertEqual(list(candidates), ["p:0", "l"])
        with self.assertRaises(ValueError):
            routing_input(*args, {}, judge)
        with self.assertRaises(ValueError):
            routing_input(*args, {"p:0": 0.7}, Mock(return_value={}))
        with self.assertRaises(ValueError):
            render("", candidates, dict(self.selected, primary="d"), len, 1024)
        self.assertLessEqual(
            len(render("a" * 999, candidates, self.selected, len, 160)), 160
        )

    def test_checkpoint_and_no_lead_citations(self):
        raw = {"entries": self.entries, "docs": {"p": self.src["text"]}}
        judge = Mock(side_effect=[{"p:0": 0.9}, {"l": 0.8}])
        router = Mock()
        router.run.return_value = json.dumps(self.selected)
        with TemporaryDirectory() as d:
            path = Path(d)
            atomic_json(path / "archive.json", raw)

            def reader():
                return LinkedReader(path, self.q, judge, Mock(), snapshot_hash(raw))

            one = reader()
            text = one.project("Previous", router, len)
            self.assertIn("[preview, unverified l", text)
            self.assertIn("Mechanic at Elm Street", text)
            self.assertNotIn("Unverified guess", text)
            self.assertEqual(reader().project("Previous", router, len), text)
            self.assertEqual(judge.call_count, 2)
            self.assertEqual(router.run.call_count, 1)
            with self.assertRaises(ValueError):
                reader().project("Other", router, len)
            menu = {"choices": ["first_search"], "remaining_steps": 30, "passages": {}}
            one.prepare({}, menu, {"properties": {"choice": {}}}, {})
            self.assertEqual(menu["passages"], {})
            self.assertNotIn("finish:l", menu["choices"])
