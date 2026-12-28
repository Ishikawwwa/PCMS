import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from .compare_websearch import visible_paths
from .lab_trace import atomic_json
from .websearch_multihop import MultiHopReader
from .websearch_progress import register
from .websearch_replay import snapshot_hash


class HopTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.entries = {
            "1:0": "Orchid uses Zeta44.",
            "2:0": "Zeta44 tolerates 9 volts.",
            "3:0": "Orchid dimensions.",
            "4:0": "Orchid material.",
        }
        self.score = 0.9
        self.judge = Mock(side_effect=self.rank)

    def rank(self, goal, focus, items):
        if "path0" in items:
            self.assertEqual(goal, "Orchid supply?")
            self.assertIn("Zeta44 tolerates", items["path0"])
            return dict.fromkeys(items, self.score)
        return {k: 1 if k == "1:0" else 0.5 for k in items}

    def reader(self):
        raw = {
            "entries": {
                k: {"kind": "source", "docid": k.split(":")[0], "text": v, "turn": 0}
                for k, v in self.entries.items()
            },
            "docs": {},
        }
        raw["entries"]["n"] = {"kind": "note", "text": "Zeta44 guess", "turn": 0}
        atomic_json(self.folder / "archive.json", raw)
        return MultiHopReader(
            self.folder, "Orchid supply?", self.judge, Mock(), snapshot_hash(raw)
        )

    def test_expansion_prompt_and_resume(self):
        reader = self.reader()
        key = reader.read("Orchid", 1)
        self.assertEqual(self.judge.call_count, 2)
        self.assertNotIn("2:0", reader.cache[key]["scores"])
        restored = self.reader()
        self.assertEqual(restored.read("Orchid", 2), key)
        self.assertEqual(self.judge.call_count, 2)
        menu = {"choices": ["open:7"], "remaining_steps": 8, "passages": {}}
        schema = {"properties": {"choice": {}, "passages": {"items": {}}}}
        restored.prepare({"history_focus": key}, menu, schema, {})
        self.assertEqual(len(menu["passages"]), 3)
        for pid in ("1:0", "2:0"):
            self.assertEqual(menu["passages"][pid], self.entries[pid])
        call = {"messages": [{"content": json.dumps(menu)}]}
        self.assertEqual(visible_paths(self.folder, [call, call]), 1)
        del menu["passages"]["2:0"]
        with self.assertRaises(ValueError):
            visible_paths(self.folder, [{"messages": [{"content": json.dumps(menu)}]}])

    def test_weak_path_keeps_direct_hits(self):
        self.score = 0.01
        reader = self.reader()
        data = reader.cache[reader.read("Orchid", 1)]
        self.assertIsNone(data["multihop"]["selected"])
        self.assertEqual(list(data["hits"]), data["multihop"]["direct"])

    def test_no_self_link_or_note_as_evidence(self):
        self.entries["1:1"] = self.entries.pop("2:0")
        reader = self.reader()
        data = reader.cache[reader.read("Orchid", 1)]
        self.assertEqual(data["multihop"]["paths"], {})
        self.assertEqual(self.judge.call_count, 1)

    def test_only_one_treatment(self):
        with self.assertRaisesRegex(ValueError, "one treatment"):
            register(self.folder, {"multihop": True, "candidate_memory": True})
