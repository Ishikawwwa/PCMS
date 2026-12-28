import unittest

from .compare_websearch import prior_searches
from .epistemic import Attestation, assessments, classify
from .websearch_epistemic import annotate, project


class EvidenceTests(unittest.TestCase):
    def test_require_independent_support(self):
        x = Attestation("sensor-a", "17 C")
        for y in [
            x,
            Attestation("sensor-a", "17 Celsius"),
            Attestation("mirror", "17 C"),
        ]:
            self.assertEqual(classify("decision", [x, y]), "hypothetical")
        pair = [x, Attestation("sensor-b", "Temperature is 17 degrees")]
        self.assertEqual(classify("decision", pair), "verified")
        self.assertEqual(
            classify("decision", pair + [Attestation("sensor-c", "21 C", True)]),
            "disputed",
        )

    def test_projection(self):
        text = "[confirmed] Reactor: Document x: 17 C (evidence: z)"
        self.assertEqual(
            project(text, {"x": "reading 17 C"}),
            "[inferred] Reactor: [observed] Document x: 17 C (evidence: z)",
        )
        self.assertTrue(project(text, {"x": "21 C"}).startswith("[hypothetical]"))
        raw = "[confirmed] Prior response (unverified): Document x: 17 C"
        self.assertTrue(project(raw, {"x": "17 C"}).startswith("[hypothetical]"))

    def test_recovery(self):
        def check(fit):
            return {"verification": {"candidate": "A", "fit": fit, "test": "size"}}

        history = [
            check("gap"),
            check("supported"),
            check("conflict"),
            check("supported"),
        ]
        self.assertEqual(
            [assessments(history[:n])[0]["state"] for n in range(1, 5)],
            ["hypothetical", "inferred", "disputed", "disputed"],
        )
        self.assertEqual(
            assessments([{**check("conflict"), "error": "bad action"}]), []
        )

    def test_annotation(self):
        state = {"prior": "", "history": []}
        hits = {k: {"kind": k} for k in ("decision", "lead", "source", "note")}
        menu = {"history": {"hits": hits}}
        view = annotate(state, menu, {})
        self.assertEqual(
            view["states"],
            {
                "decision": "hypothetical",
                "lead": "hypothetical",
                "source": "observed",
                "note": "inferred",
            },
        )
        self.assertEqual(annotate(state, menu, {}), view)

    def test_reuse(self):
        archive = {
            "entries": {
                "d0": {
                    "kind": "decision",
                    "text": "Prior response (unverified): Alpha Beta",
                }
            }
        }
        queries = [
            {"action": "search", "argument": q}
            for q in ["alpha-beta facts", "alpha betamax"]
        ]
        self.assertEqual(
            prior_searches(queries, archive, "What?"), {"searches": 2, "prior_reuse": 1}
        )
        self.assertEqual(
            prior_searches(queries, archive, "Alpha beta?")["prior_reuse"], 0
        )
