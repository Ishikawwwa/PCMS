import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from .lab_trace import LabTrace
from .run_websearch import cohort
from .websearch_actor import decision, question, resolve
from .websearch_verification import prepare, probe


class CandidateTests(unittest.TestCase):
    def test_isolated_cohort(self):
        rows = [{"id": 0}, {"id": 1}]
        self.assertEqual(cohort(rows, [1, 0]), rows[::-1])
        for ids in ([], [0, 0], [1, 2], [False]):
            with self.assertRaises(ValueError):
                cohort(rows, ids)

    def test_unrelated_open_and_conflicting_finish(self):
        state = {
            "docs": {"a": "Page A", "b": "Page B"},
            "seen": {"c": "Page C"},
            "prior": "[confirmed] a",
            "queries": ["z"],
            "history": [
                {"action": "search", "probe": {"results": ["c"]}},
                {"action": "get_document", "argument": "b"},
            ],
        }

        def menu():
            payload, schema, evidence = decision(state, "q", "q", True)
            prepare(state, payload, schema)
            self.assertEqual(payload["choices"], schema["properties"]["choice"]["enum"])
            return payload, evidence

        payload, _ = menu()
        self.assertEqual(payload["choices"], ["open:c"])
        state["history"].append({"action": "get_document", "argument": "c"})
        state["docs"]["c"] = "page C"
        payload, evidence = menu()
        move = {
            "choice": "finish:c:0",
            "value": "X",
            "passages": [],
            "note": "",
            "candidate": "X",
            "fit": "conflict",
            "test": "age",
            "next_query": "birth date",
        }
        action = resolve(move, payload, evidence, probe=probe(move, payload))
        self.assertEqual(
            (action["action"], action["argument"]), ("search", "birth date")
        )
        state["history"] += [{"action": "invalid"}] * 26
        payload, _ = menu()
        self.assertEqual(payload["choices"], ["finish:c:0"])
        self.assertIsNone(probe(move, payload))

    def test_check_persists_across_interruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            trace = LabTrace(path)
            searches = []

            def search(q):
                searches.append(q)
                return json.dumps([{"docid": str(len(searches)), "snippet": "hit"}])

            def open_doc(i):
                if i == "2":
                    raise ConnectionError
                return json.dumps({"docid": i, "text": "First source"})

            env = SimpleNamespace(search=search, get_document=open_doc)
            memory = SimpleNamespace(
                recall=lambda *a, **k: {"context": "[confirmed] first"}
            )
            moves = iter(
                ["first_search", "open:1", "check_candidate", "open:2", "finish:2:0"]
            )

            def respond(prompt, system, response_schema):
                payload = json.loads(prompt)
                self.assertEqual(payload["PCMS"], "[source] first")
                move = next(moves)
                self.assertIn(move, payload["choices"])
                if move == "check_candidate":
                    self.assertFalse(
                        any(c.startswith("finish:") for c in payload["choices"])
                    )
                return json.dumps(
                    {
                        "choice": move,
                        "value": "Blue",
                        "passages": [],
                        "candidate": "Blue",
                        "fit": "supported",
                        "test": "shape",
                        "note": "",
                        "next_query": "triangle",
                    }
                )

            actor = SimpleNamespace(run=respond)

            def play():
                return question(
                    env,
                    actor,
                    memory,
                    trace,
                    path,
                    "q",
                    "q",
                    0,
                    True,
                    lambda *a: None,
                    candidate_check=True,
                )

            with self.assertRaises(ConnectionError):
                play()
            env.get_document = lambda i: json.dumps(
                {"docid": i, "text": "Blue triangle"}
            )
            result = play()
            self.assertEqual(searches, ["Blue", "triangle"])
            self.assertEqual(result["answer"], "Blue")
            self.assertEqual(result["history"][-1]["verification"]["stage"], "compare")
            self.assertEqual(result["history"][2]["probe"]["results"], ["2"])
            self.assertEqual(len(result["history"]), 5)
