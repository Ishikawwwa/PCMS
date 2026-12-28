import json

from .webshop_coverage import CoverageEvidence, checkout_menu, coverage_rows, verified_rows


def test_unseen_sources_and_duplicate_claims_do_not_close_rows():
    options = ["long cable", "short cable", "flat cable", "curved cable"]
    claims = [{"option": 1, "status": "inspected", "source": "a", "reason": "observed variant"},
              {"option": 2, "status": "inspected", "source": "invented", "reason": "guess"},
              {"option": 3, "status": "unsuccessful search", "source": "flat cable", "reason": "no results"}]
    rows = verified_rows(options, {"a": "long cable"}, {"flat cable": {"1": {}}}, claims + [claims[0]])
    assert [r["status"] for r in rows] == ["unresolved", "unresolved", "unsuccessful search", "unresolved"]
    allowed = ["click[Buy Now]", "click[Back to Search]"]
    assert checkout_menu(allowed, rows, 50) == allowed[1:]
    assert checkout_menu(allowed, [], 50) == allowed
    assert checkout_menu(allowed, rows, 4) == allowed


def test_visible_titles_and_saved_assessments_are_reusable():
    evidence = CoverageEvidence()
    evidence.observe({"page_type": "search", "page_num": 1, "query_string": "coil", "asins": ["X"]},
                     "[Back to Search]\n[X]\nCoil cable\n$7")
    evidence.observe({"page_type": "item", "asin": "X"}, "Coil cable\nPrice: $7\nRating: 4")
    class Actor:
        def run(self, payload, **kwargs):
            assert json.loads(payload)["observed_search_pages"] == {"coil": {"1": {"X": "Coil cable"}}}
            return '{"rows":[{"option":1,"status":"inspected","source":"X","reason":"Coil cable"}]}'
    class Trace:
        def emit(self, kind, title, **d):
            saved[d["evidence_hash"]] = d["rows"]
    saved = {}
    rows = coverage_rows(Actor(), ["coil cable"], evidence, {}, Trace(), 0, 3)
    assert rows[0]["status"] == "inspected"
    assert checkout_menu(["click[Buy Now]"], rows, 40) == ["click[Buy Now]"]
    assert coverage_rows(None, ["coil cable"], evidence, saved, None, 0, 4) == rows
