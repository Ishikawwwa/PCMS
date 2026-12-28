import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from . import candidate_memory as bank
from .lab_trace import atomic_json
from .websearch_actor import question
from .websearch_replay import FrozenMemory, snapshot_hash
from .websearch_working import WorkingReader


def source(subject, pid):
    return {"docid": pid.split(":")[0], "quote": f"{subject} uses solar power."}


def link(subject, pid):
    return {"subject": subject, "passage": pid, "clue": "power", "relation": "support"}


class WorkingTests(unittest.TestCase):
    def test_no_eviction_by_single_candidate(self):
        book = {}
        for i in range(10):
            name = "Violet" if i else "Orange"
            pid = f"X:{i}"
            evidence = {pid: source(name, pid)}
            pins = bank.commit(
                book, evidence, bank.links([link(name, pid)], evidence, book), i
            )
            self.assertLessEqual(len(pins), 5)
        self.assertIn("X:0", pins)
        self.assertIn("X:9", pins)
        self.assertEqual(len(bank.view(book, pins)), 2)

    def test_unlinked_source_survives(self):
        book = {}
        bank.commit(book, {"A:1": source("One", "A:1")}, [], 1)
        pins = bank.commit(
            book, {f"B:{i}": source("Two", f"B:{i}") for i in range(5)}, [], 2
        )
        self.assertIn("A:1", pins)
        self.assertEqual(len(pins), 5)

    def test_bad_links(self):
        evidence = {"a": source("Orchid", "a")}
        self.assertFalse(
            bank.links(
                [link("Orchid", "b"), link("Orch", "a"), link("Iris", "a"), None],
                evidence,
                {},
            )
        )

    def test_shared_source_and_restore(self):
        book = {}
        for i in range(7):
            pid = f"{i}:1"
            name = f"Plant {i}"
            evidence = {pid: source(name, pid)}
            bank.commit(
                book, evidence, bank.links([link(name, pid)], evidence, book), i
            )
        book = json.loads(json.dumps(book))
        pins = bank.pack(book)
        self.assertNotIn("0:1", pins)
        self.assertEqual(len(bank.view(book, pins)), 7)
        self.assertIn("0:1", bank.commit(book, {}, [], 8, "C1"))
        entry = {"a": {"docid": "a", "quote": "Iris and Rose"}}
        pins = bank.commit(
            book,
            entry,
            bank.links([link("Iris", "a"), link("Rose", "a")], entry, book),
            9,
        )
        self.assertEqual(len(pins), 5)
        self.assertEqual(
            [x["evidence"][0]["passage"] for x in bank.view(book, pins)[-2:]],
            ["a", "a"],
        )

    def test_reader_recovery_and_citation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = {
                "entries": {
                    "7:0": {
                        "kind": "source",
                        "text": "Oak tree",
                        "docid": "7",
                        "turn": 0,
                    }
                },
                "docs": {"7": "Oak tree"},
            }
            atomic_json(root / "archive.json", archive)
            trace = Mock()
            actor = Mock()
            env = Mock()
            env.search.return_value = json.dumps([{"docid": "42", "snippet": "Blue"}])
            actor.run.side_effect = [
                json.dumps(
                    {
                        "choice": "recall",
                        "value": "tree",
                        "passages": [],
                        "note": "",
                        "next_query": "Oak",
                    }
                ),
                json.dumps(
                    {
                        "choice": "search:0",
                        "value": "",
                        "passages": [],
                        "links": [link("Oak", "7:0")],
                        "note": "",
                        "next_query": "",
                    }
                ),
                InterruptedError,
            ]

            def execute():
                reader = WorkingReader(
                    root,
                    "tree",
                    lambda q, c, p: dict.fromkeys(p, 0.9),
                    trace,
                    snapshot_hash(archive),
                )
                return question(
                    env,
                    actor,
                    FrozenMemory("tree", ""),
                    trace,
                    root,
                    "tree",
                    "tree",
                    0,
                    True,
                    Mock(),
                    history_reader=reader,
                )

            with self.assertRaises(InterruptedError):
                execute()
            actor.run.side_effect = None
            actor.run.return_value = json.dumps(
                {
                    "choice": "finish:7:0",
                    "value": "Oak",
                    "passages": [],
                    "note": "",
                    "next_query": "",
                    "links": [],
                }
            )
            state = execute()
            self.assertEqual(state["answer"], "Oak")
            self.assertEqual(len(state["history"]), 3)
            self.assertEqual(
                json.loads(actor.run.call_args.args[0])["candidate_memory"][0][
                    "subject"
                ],
                "Oak",
            )
            self.assertEqual(env.search.call_count, 1)
