import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from .lab_trace import LabTrace
from .websearch_actor import question
from .websearch_constraints import update
from .websearch_replay import FrozenMemory


class ConstraintTests(unittest.TestCase):
    def test_scoped_fresh_evidence(self):
        state = {"history": [], "ledger": []}
        raw = {
            "candidate": "A",
            "test": "shape",
            "fit": "gap",
            "choice": "check_candidate",
        }
        state["ledger"], _ = update(state, raw, {})
        state["history"].append({"action": "search"})
        ev = {"1:0": {"quote": "A is round", "docid": "1"}}
        link = {"id": "C1", "passage": "1:0", "quote": "round"}
        raw.update(
            choice="finish:1:0", fit="supported", test="color", resolutions=[link]
        )
        self.assertNotIn("proof", update(state, raw, ev)[0][0])
        state["history"].append({"action": "get_document", "argument": "1"})
        self.assertNotIn("proof", update(state, dict(raw, candidate="B"), ev)[0][0])
        link["quote"] = "blue"
        self.assertNotIn("proof", update(state, raw, ev)[0][0])
        link["quote"] = "round"
        issue = update(state, raw, ev)[0][0]
        self.assertEqual((issue["test"], issue["proof"]["quote"]), ("shape", "round"))

    def test_frozen_search_with_duplicate_and_rejected_early_finish(self):
        queries = []

        def search(q):
            queries.append(q)
            return json.dumps(
                [{"docid": str(i), "snippet": "result"} for i in range(1, 5)]
            )

        def get_doc(i):
            return json.dumps({"docid": i, "text": "A is round"})

        env = SimpleNamespace(search=search, get_document=get_doc)
        moves = iter(
            [
                "first_search",
                "open:1",
                "check_candidate",
                "check_candidate",
                "open:3",
                "finish:3:0",
                "finish:4:0",
            ]
        )

        def respond(prompt, system, response_schema):
            menu = json.loads(prompt)
            self.assertEqual(menu["PCMS"], "[source] A")
            choice = next(moves)
            self.assertIn(choice, menu["choices"])
            last = choice == "finish:4:0"
            return json.dumps(
                {
                    "choice": choice,
                    "value": "q" if choice == "first_search" else "A",
                    "next_query": {
                        "check_candidate": " Q "
                        if not menu.get("ledger")
                        else "geometry"
                    }.get(choice, ""),
                    "passages": [],
                    "note": "",
                    "candidate": "A",
                    "fit": "supported",
                    "test": "shape",
                    "resolutions": [
                        {"id": k["id"], "passage": "4:0", "quote": "round"}
                        for k in menu.get("ledger", [])
                        if last
                    ],
                }
            )

        with TemporaryDirectory() as d:
            path = Path(d)
            result = question(
                env,
                SimpleNamespace(run=respond),
                FrozenMemory("q", "[confirmed] A"),
                LabTrace(path),
                path,
                "q",
                "q",
                0,
                True,
                lambda *a: None,
                candidate_check=True,
                constraint_ledger=True,
            )
        self.assertEqual(queries, ["q", "geometry"])
        self.assertEqual(result["answer"], "A")
        self.assertEqual(
            [x["redirect"]["reason"] for x in result["history"] if x.get("redirect")],
            ["duplicate query", "unresolved candidate evidence"],
        )

    def test_frozen_memory_rejects_other_queries(self):
        with self.assertRaises(ValueError):
            FrozenMemory("a", "ctx").recall("b", token_limit=1)

    def test_last_step_reports_unresolved_fallback(self):
        from .websearch_constraints import enforce

        action = {"action": "finish", "argument": "B"}
        raw = {
            "candidate": "B",
            "choice": "finish:2:0",
            "fit": "conflict",
            "test": "size",
        }
        enforce(
            {"history": []},
            raw,
            action,
            {"check_stage": "last step", "remaining_steps": 1},
            {},
        )
        self.assertTrue(action["fallback"])
        self.assertEqual(action["ledger"][0]["kind"], "conflict")
