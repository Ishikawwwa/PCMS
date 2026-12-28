import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from .concept_sets import ConceptSets, Membership
from .lab_trace import atomic_json, read_json
from .memory import Memory, Snapshot
from .set_recall import REPAIRS, VERIFY, extract, plan, render, resolve
from .websearch_replay import snapshot_hash, verify_prior
from .websearch_sets import SetReader


class SetTest(unittest.TestCase):
    def test_intersection_uses_identity_across_records(self):
        x = Membership("portable", "x", "a")
        y = Membership("portable", "y", "b")
        z = Membership("red", "x", "c")
        view = ConceptSets([x, x, y, z])
        self.assertEqual(view.union("red", "portable"), {"x", "y"})
        self.assertEqual(view.intersection("portable", "red"), {"x"})
        self.assertEqual(view.difference("portable", "red"), {"y"})
        self.assertEqual(view.status("red", "y"), "unknown")
        self.assertEqual(view.intersection("portable", "absent"), set())
        self.assertEqual(view.intersection(), set())
        self.assertEqual(view.index["portable"]["x"]["support"], ["a"])

    def test_dispute_is_neither_a_match_nor_an_exclusion(self):
        view = ConceptSets(
            [
                Membership("blue", "g", "a"),
                Membership("blue", "g", "b", "contradiction"),
                Membership("blue", "h", "c", "contradiction"),
                Membership("sealed", "h", "d"),
            ]
        )
        result = view.evaluate(["blue", "sealed"])
        self.assertEqual(view.status("blue", "g"), "disputed")
        self.assertEqual(result["intersection"], [])
        self.assertEqual(result["excluded"], ["h"])
        self.assertEqual(result["remaining"], ["g"])
        self.assertEqual(result["difference"]["blue"], ["g"])

    def test_snapshot_obeys_cutoff_supersession_and_withdrawals(self):
        def fact(i, clue, field, status="confirmed"):
            return Memory(
                str(i),
                i,
                "report",
                ("unit", clue),
                clue,
                status,
                "batch",
                field,
                subject="unit",
            )

        rows = (
            fact(1, "small", "size"),
            fact(2, "green", "color"),
            fact(3, "large", "size"),
            fact(4, "green", "color", "withdrawn"),
            fact(5, "fragile", "handling", "proposed"),
        )
        self.assertEqual(
            Snapshot(rows, through=2).concept_sets().intersection("green", "small"),
            {"unit"},
        )
        later = Snapshot(rows, through=5).concept_sets()
        self.assertFalse(later.members("small") | later.members("green"))
        self.assertEqual(later.members("large"), {"unit"})
        self.assertEqual(later.status("fragile", "unit"), "lead")


class ProjectionTest(unittest.TestCase):
    def setUp(self):
        self.query = "Find a cold resistant device with a quiet fan"
        self.data = {
            "a": {"text": "Orchid is cold resistant", "kind": "source", "origin": "a"},
            "b": {"text": "Violet has a quiet fan", "kind": "source", "origin": "b"},
            "c": {"text": "Orchid has a quiet fan", "kind": "lead", "origin": "c"},
        }
        self.links = {
            "clues": ["cold resistant", "quiet fan"],
            "entities": [
                {
                    "name": "Orchid",
                    "facts": [
                        {
                            "clue": 1,
                            "relation": "support",
                            "record": "a",
                            "quote": "cold resistant",
                        },
                        {
                            "clue": 2,
                            "relation": "support",
                            "record": "c",
                            "quote": "quiet fan",
                        },
                    ],
                },
                {
                    "name": "Violet",
                    "facts": [
                        {
                            "clue": 2,
                            "relation": "support",
                            "record": "b",
                            "quote": "quiet fan",
                        }
                    ],
                },
            ],
        }

    def judge(self, q, focus, items, *, question):
        return dict.fromkeys(items, 0.96)

    def view(self):
        return resolve(self.query, self.data, self.links, self.judge)

    def test_truncation_repairs_bound_both_arrays(self):
        router = Mock()
        router.run.side_effect = ['{"clues": [', json.dumps(self.links)]
        selected, route = extract(self.query, self.data, router)
        self.assertEqual((selected, route), (self.links, REPAIRS[0]))
        first, retry = router.run.call_args_list
        self.assertEqual(first.args[0], retry.args[0])
        entities = retry.kwargs["response_schema"]["properties"]["entities"]
        self.assertEqual(entities["maxItems"], 2)
        self.assertEqual(entities["items"]["properties"]["facts"]["maxItems"], 2)

    def test_excess_links_do_not_get_silently_truncated(self):
        router = Mock()
        self.links["entities"][0]["facts"] *= 5
        router.run.return_value = json.dumps(self.links)
        with self.assertRaisesRegex(ValueError, "evidence limits"):
            extract(self.query, self.data, router)
        self.assertEqual(router.run.call_count, 3)

    def test_checkpoint_compares_against_reconstructed_prior(self):
        with TemporaryDirectory() as d:
            path = Path(d)
            snapshot = {"context": "original"}
            atomic_json(path / "step-0.json", {"prior": "projected"})
            atomic_json(path / "archive.json", {"entries": {}})
            rebuild = Mock(return_value="projected")
            verify_prior(path, snapshot, rebuild)
            rebuild.assert_called_once_with(path, snapshot, {"entries": {}})
            with self.assertRaisesRegex(ValueError, "different context"):
                verify_prior(path, snapshot)
            rebuild.return_value = "other"
            with self.assertRaisesRegex(ValueError, "different context"):
                verify_prior(path, snapshot, rebuild)

    def test_previews_and_gap_queries(self):
        view = self.view()
        self.assertEqual(view["intersection"], [])
        self.assertEqual(view["states"]["e1"]["2"], "lead")
        self.assertEqual(
            {r["query"] for r in plan(view)["targets"]},
            {"Orchid quiet fan", "Violet cold resistant"},
        )
        self.assertLessEqual(len(render("p" * 1024, self.data, view, len, 350)), 350)
        self.data["c"]["kind"] = "source"
        self.assertEqual(self.view()["intersection"], ["e1"])

    def test_explicit_contradiction_only(self):
        self.data["c"].update(kind="source", text="Orchid lacks a quiet fan")
        self.links["entities"][0]["facts"][1].update(
            quote="lacks a quiet fan", relation="contradiction"
        )
        self.assertEqual(self.view()["excluded"], ["e1"])
        weaker = resolve(
            self.query,
            self.data,
            self.links,
            lambda q, f, items, **kw: dict.fromkeys(items, 0.78),
        )
        self.assertFalse(weaker["excluded"])
        self.data["c"]["kind"] = "lead"
        self.assertFalse(self.view()["excluded"])

    def test_unbound_quoted_facts_and_namesakes(self):
        self.links["entities"][1]["name"] = "Orchid"
        self.data["b"]["text"] = "Orchid has a quiet fan"
        self.assertEqual(self.view()["intersection"], [])
        self.links["entities"][1]["facts"][0]["quote"] = "fabricated"
        self.links["entities"][0]["name"] = "Unobserved"
        self.assertEqual(self.view()["union"], [])
        self.assertEqual(len(self.view()["rejected"]), 3)

    def test_incomplete_jev_is_not_scored(self):
        with self.assertRaises(ValueError):
            resolve(self.query, self.data, self.links, Mock(return_value={}))

    def test_restart_after_failed_verification(self):
        entries = {
            k: {"text": r["text"], "kind": r["kind"], "docid": r["origin"], "turn": 0}
            for k, r in self.data.items()
            if k != "c"
        }
        raw = {"entries": entries, "docs": {}}
        router = Mock()
        router.run.return_value = json.dumps(self.links)

        def fail(q, focus, items, *, question):
            if question == VERIFY:
                raise TimeoutError
            return dict.fromkeys(items, 0.8)

        with TemporaryDirectory() as d:
            path = Path(d)
            atomic_json(path / "archive.json", raw)

            def reader(judge):
                return SetReader(path, self.query, judge, Mock(), snapshot_hash(raw))

            with self.assertRaises(TimeoutError):
                reader(fail).project("prior", router, len)
            self.assertTrue((path / "set-input.json").exists())
            text = reader(self.judge).project("prior", router, len)
            self.assertIn("Violet cold resistant", text)
            self.assertEqual(reader(fail).project("prior", router, len), text)
            self.assertEqual(router.run.call_count, 1)
            saved = read_json(path / "concept-sets.json")
            saved["sets"]["intersection"] = ["e1"]
            atomic_json(path / "concept-sets.json", saved)
            with self.assertRaises(ValueError):
                reader(self.judge).project("prior", router, len)
