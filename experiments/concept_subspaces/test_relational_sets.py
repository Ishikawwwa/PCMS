import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from .lab_trace import atomic_json, read_json
from .relational_sets import EDGE, FACT, invalid, pack, path_input, project, propose
from .set_recall import render, resolve
from .websearch_relations import RelationalReader
from .websearch_replay import snapshot_hash


class RelationTest(unittest.TestCase):
    def setUp(self):
        self.q = "Which portable device has a controller certified in 2024?"
        self.records = {
            "a": {
                "origin": "spec",
                "kind": "source",
                "text": "Iris is a portable device. Its controller is Orion.",
            },
            "b": {
                "origin": "report",
                "kind": "source",
                "text": "Orion was certified in 2024.",
            },
            "c": {
                "origin": "spec",
                "kind": "source",
                "text": "It was certified in 2024.",
            },
            "d": {
                "origin": "web",
                "kind": "lead",
                "text": "Orion was certified in 2024.",
            },
        }
        self.raw = {
            "clues": ["portable", "controller certified in 2024"],
            "entities": [
                {
                    "name": "Iris",
                    "facts": [
                        {
                            "clue": 1,
                            "relation": "support",
                            "record": "a",
                            "quote": "portable",
                        },
                        {
                            "clue": 2,
                            "relation": "support",
                            "record": "b",
                            "quote": "certified in 2024",
                        },
                    ],
                }
            ],
        }
        self.direct = resolve(self.q, self.records, self.raw, self.judge)
        self.data = self.pool()
        self.path = {
            "subject": "e1",
            "condition": "2",
            "edge": "a",
            "owner": "Orion",
            "role": "uses controller",
            "fact": "b",
            "quote": "certified in 2024",
        }

    def pool(self):
        return path_input(
            self.q,
            self.raw,
            self.direct,
            self.records,
            self.records,
            dict.fromkeys(self.records, 0.6),
        )

    @staticmethod
    def judge(q, concept, rows, *, question):
        return dict.fromkeys(rows, 0.95)

    def joined(self, judge=None, paths=None):
        return project(
            self.direct,
            self.data,
            {"limit": 6, "paths": [self.path] if paths is None else paths},
            judge or self.judge,
        )

    def test_strict_join_with_provenance(self):
        view = self.joined(paths=[self.path, self.path])
        self.assertEqual(self.direct["intersection"], [])
        self.assertEqual(view["intersection"], ["e1"])
        self.assertEqual(len(view["rows"]), 2)
        self.assertEqual(view["rows"][-1]["via"]["owner"], "Orion")
        self.assertNotIn("Orion", view["names"].values())
        text = pack("prior", self.records, self.data, view, len, 1024)
        self.assertIn("uses controller Orion [a]", text)
        self.assertIn("source b", text)
        self.assertLessEqual(len(text), 1024)

    def test_identity_and_source_guards(self):
        for change in (
            {"fact": "d"},
            {"owner": "Nova"},
            {"quote": "never certified"},
            {"condition": "1"},
            {"edge": "b"},
            {"subject": "e2"},
            {"owner": "Iris"},
            {"owner": "Iris", "role": "same subject"},
        ):
            with self.subTest(change=change):
                self.assertTrue(invalid({**self.path, **change}, self.data))
        self.assertIsNone(invalid({**self.path, "fact": "c"}, self.data))
        self.data["sources"]["c"]["origin"] = "unrelated"
        self.assertTrue(invalid({**self.path, "fact": "c"}, self.data))
        self.raw["entities"] *= 2
        self.assertFalse(self.pool()["subjects"])

    def test_both_checks_required_and_empty_projection_is_identical(self):
        for failure in (EDGE, FACT):

            def reject(q, concept, rows, *, question, failure=failure):
                return dict.fromkeys(rows, 0.5 if question == failure else 0.99)

            view = self.joined(reject)
            self.assertFalse(view["intersection"])
            self.assertEqual(view["states"], self.direct["states"])
            self.assertEqual(
                pack("old", self.records, self.data, view, len, 1024),
                render("old", self.records, self.direct, len, 1024),
            )
        with self.assertRaises(ValueError):
            self.joined(Mock(return_value={}))

    def test_reversed_role_and_property_transfer(self):
        def verify(q, concept, rows, *, question):
            output = {}
            for idx, raw in rows.items():
                obj = json.loads(raw)
                ok = (
                    obj["role"] == "uses controller"
                    if question == EDGE
                    else obj["condition"] == "controller certified in 2024"
                )
                output[idx] = float(ok)
            return output

        self.assertFalse(
            self.joined(verify, [{**self.path, "role": "controls"}])["intersection"]
        )
        self.data["conditions"]["2"] = "device certified in 2024"
        self.assertFalse(self.joined(verify)["intersection"])

    def test_repair_uses_the_same_sources(self):
        router = Mock()
        router.run.side_effect = ['{"paths":[', json.dumps({"paths": [self.path]})]
        self.assertEqual(propose(self.data, router)["limit"], 3)
        self.assertEqual(*[call.args[0] for call in router.run.call_args_list])

    def test_recover_after_second_check(self):
        entries = {
            k: {"text": r["text"], "kind": "source", "docid": r["origin"], "turn": 0}
            for k, r in self.records.items()
            if k in ("a", "b")
        }
        archive = {"entries": entries, "docs": {}}
        base, relation = Mock(), Mock()
        base.run.return_value = json.dumps(self.raw)
        relation.run.return_value = json.dumps({"paths": [self.path]})

        def fail(q, concept, rows, *, question):
            if question == FACT:
                raise TimeoutError
            return self.judge(q, concept, rows, question=question)

        with TemporaryDirectory() as d:
            path = Path(d)
            atomic_json(path / "archive.json", archive)

            def run(judge):
                reader = RelationalReader(
                    path, self.q, judge, Mock(), snapshot_hash(archive)
                )
                return reader.project("prior", base, len, relation_router=relation)

            with self.assertRaises(TimeoutError):
                run(fail)
            self.assertTrue((path / "relation-input.json").exists())
            text = run(self.judge)
            self.assertIn("uses controller Orion", text)
            self.assertEqual(run(fail), text)
            self.assertEqual((base.run.call_count, relation.run.call_count), (1, 1))
            saved = read_json(path / "relational-sets.json")
            saved["sets"]["intersection"] = []
            atomic_json(path / "relational-sets.json", saved)
            with self.assertRaises(ValueError):
                run(self.judge)
