import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from .compare_websearch import audit_discovery, visible_paths
from .evidence_archive import terms
from .jev import JevRelevance
from .lab_trace import atomic_json, read_json
from .semantic_discovery import DISCOVER, RELATE, propose
from .websearch_progress import register
from .websearch_replay import snapshot_hash
from .websearch_semantic import SemanticReader


class SemanticTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.goal = "Where should our broken automobile go?"
        texts = ["Engine trouble."] + [f"Unrelated {i}" for i in range(12)]
        texts.append("Mechanic works downtown.")
        entries = {
            f"{i}:0": {"kind": "source", "text": v, "turn": 0, "docid": str(i)}
            for i, v in enumerate(texts)
        }
        entries["n"] = {"kind": "note", "text": "Hypothesis only", "turn": 0}
        self.raw = {"entries": entries, "docs": {}}
        atomic_json(self.folder / "archive.json", self.raw)
        self.batches = []
        self.score = 0.9
        self.fail = False

    def judge(self, goal, focus, items, *, question=None):
        self.assertEqual(self.goal, goal)
        if question == DISCOVER:
            if self.fail and self.batches:
                raise TimeoutError
            self.batches.append(list(items))
            return {k: {"0:0": 0.95, "13:0": 0.9}.get(k, 0.01) for k in items}
        if question == RELATE:
            self.assertLessEqual(len(items), 12)
            self.assertIn("Mechanic works downtown.", items["path0"])
            return {k: self.score if k == "path0" else 0 for k in items}
        return dict.fromkeys(items, 0.8)

    def reader(self):
        return SemanticReader(
            self.folder, self.goal, self.judge, Mock(), snapshot_hash(self.raw)
        )

    def test_disjoint_sources_without_direct_hits(self):
        reader = self.reader()
        focus = "repairs"
        key = reader.read(focus, 1)
        result = reader.cache[key]
        self.assertEqual([len(x) for x in self.batches], [12, 2])
        self.assertEqual(result["multihop"]["direct"], [])
        self.assertEqual(list(result["hits"]), ["0:0", "13:0"])
        a, b = [terms(v["text"]) for v in result["hits"].values()]
        self.assertFalse(a & b or (a | b) & terms(self.goal + " " + focus))
        menu = {"choices": ["open:7"], "remaining_steps": 8, "passages": {}}
        schema = {"properties": {"choice": {}, "passages": {"items": {}}}}
        reader.prepare({"history_focus": key}, menu, schema, {})
        self.assertEqual(menu["passages"]["13:0"], "Mechanic works downtown.")
        call = {"messages": [{"content": json.dumps(menu)}]}
        self.assertEqual(visible_paths(self.folder, [call], semantic=True), 1)
        self.assertEqual(audit_discovery(self.folder, self.raw, self.goal), 14)
        reader = self.reader()
        self.assertEqual(reader.read(focus, 2), key)
        reader.read("transport", 3)
        self.assertEqual(len(self.batches), 2)

    def test_restart_after_partial_scan(self):
        self.fail = True
        with self.assertRaises(TimeoutError):
            self.reader().read("repairs", 1)
        self.fail = False
        self.reader().read("repairs", 1)
        self.assertEqual([len(x) for x in self.batches], [12, 2])
        self.assertFalse(set(self.batches[0]) & set(self.batches[1]))
        self.goal += " Changed."
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            self.reader()

    def test_low_score_preserves_ordinary_read(self):
        self.score = 0.01
        reader = self.reader()
        result = reader.cache[reader.read("Engine", 1)]
        self.assertEqual(list(result["hits"]), ["0:0"])
        self.assertIsNone(result["multihop"]["selected"])
        index = self.folder / "semantic-index.json"
        saved = read_json(index)
        del saved["scores"]["0:0"]
        atomic_json(index, saved)
        with self.assertRaisesRegex(ValueError, "scan"):
            audit_discovery(self.folder, self.raw, self.goal)

    def test_different_sources_and_fixed_slots(self):
        reader = self.reader()
        result = reader.cache[reader.read("Unrelated", 1)]
        self.assertEqual(len(result["hits"]), 3)
        self.assertIn(result["multihop"]["direct"][0], result["hits"])
        self.assertIn("13:0", result["hits"])
        rows = {k: {**v, "docid": "same"} for k, v in reader.index.rows.items()}
        self.assertFalse(propose(rows, reader.index.scores, []))
        with self.assertRaisesRegex(ValueError, "one treatment"):
            register(self.folder, {"semantic": True, "multihop": True})

    def test_jev_request_is_relational(self):
        client = Mock()
        client.system_one.return_value = {
            "model": "typesafe/jev",
            "answers": {"path0": {"type": "noul", "noul": 0.8}},
        }
        judge = JevRelevance(client, Mock(), cache=True)
        for purpose in (DISCOVER, RELATE, None):
            judge("q", "concept", {"path0": "facts"}, question=purpose)
        self.assertEqual(client.system_one.call_count, 3)
        payload = client.system_one.call_args_list[1].args[0]
        self.assertEqual(
            payload["questions"]["path0"]["instructions"], RELATE.format(id="path0")
        )
