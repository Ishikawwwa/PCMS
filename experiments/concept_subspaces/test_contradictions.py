import json
import unittest
from unittest.mock import Mock

from .contradictions import adjudicate, prepare_review
from .websearch_review import ReviewReader, redirect


class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.request = "Choose a ceramic vessel under 4 kg."
        self.move = {
            "candidate": "Cedar",
            "value": "Cedar",
            "note": "It is steel, but the weight fits.",
        }
        self.sources = {"A": "Cedar is made of steel."}
        self.disputes = []
        self.raw = {
            "status": "conflict",
            "source": "A",
            "quote": "made of steel",
            "requirement": "ceramic",
            "reason": "different material",
            "search": "ceramic vessel",
            "backup": "clay pot",
        }

    def judge(self, **changes):
        data = prepare_review(self.request, self.move, self.sources, self.disputes)
        return adjudicate(data, json.dumps({**self.raw, **changes}), self.disputes)[1]

    def test_links_and_admissions(self):
        for field in ("quote", "requirement", "source"):
            with self.assertRaises(ValueError):
                self.judge(**{field: "absent"})
        self.assertIsNone(self.judge(status="unknown"))
        self.assertIsNotNone(self.judge(source="proposal", quote="It is steel"))
        self.assertIsNotNone(self.judge(status="clear"))

    def test_new_source_or_reconsider(self):
        self.judge()
        self.sources["B"] = self.sources["A"]
        with self.assertRaises(ValueError):
            self.judge(status="resolved", source="B")
        self.sources["C"] = "Only the lid is steel. Cedar body is ceramic."
        self.assertIsNone(
            self.judge(
                status="resolved",
                source="C",
                quote="body is ceramic",
                reason="lid only",
            )
        )
        self.assertEqual(self.disputes, [])
        self.judge()
        self.move.update(candidate="Amber", value="Amber")
        self.assertIsNone(self.judge(status="unknown"))
        self.assertEqual(len(self.disputes), 1)

    def test_budget_and_fallback(self):
        state = {"queries": ["ceramic vessel"], "docs": {}, "seen": {"17": "lead"}}
        block = self.judge()
        for step, expected in [
            (10, "search"),
            (11, "get_document"),
            (30, "blocked_finish"),
        ]:
            action = {"argument": "Cedar"}
            redirect(state, action, self.raw, block, step)
            self.assertEqual(action["action"], expected)
            if step == 10:
                self.assertEqual(action["argument"], "clay pot")
                state["queries"].append("clay pot")

    def test_review_redirects_and_survives_invalid_verdict(self):
        state = {"queries": []}
        reader = Mock()
        reader.reviewer.run.side_effect = [json.dumps(self.raw), "{}", "{}"]
        for _ in range(2):
            data = prepare_review(
                self.request, self.move, self.sources, state.get("disputes", [])
            )
            action = {"action": "finish", "argument": "Cedar", "review_input": data}
            ReviewReader.review(reader, state, action, 4)
            self.assertTrue(action["review"]["blocked"])
            self.assertNotEqual(action["action"], "finish")
            self.assertNotIn("review_input", action)
            state["seen"] = {}
        self.assertEqual(len(state["disputes"]), 1)
