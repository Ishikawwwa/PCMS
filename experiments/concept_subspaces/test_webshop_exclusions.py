import json

from .webshop_exclusions import cited_comparison, could_compete, request_clauses, resolve_rows


REQUEST = "Choose the lowest price. For this device exclude steel shells. Copper shells are allowed."
ITEMS = {k: {"title": title, "price": f"Price: ${price}", "rating": "Rating: 4"} for k, title, price in
         [("a", "copper shell", 6), ("b", "plastic shell", 8), ("c", "steel shell", 3)]}


def claim(k, status, rule="", trigger="", quote=""):
    return {"id": k, "status": status, "reason": "source assessment", "rule_id": rule,
            "rule_trigger": trigger, "listing_quote": quote}


def test_invalid_exclusion_is_local():
    rows = resolve_rows([claim("b", "eligible"), claim("c", "ineligible", "R2", "steel", "steel"),
                         claim("a", "ineligible", "R2", "copper", "copper")], ITEMS, request_clauses(REQUEST))
    assert [r["status"] for r in rows] == ["unknown", "eligible", "ineligible"]
    assert resolve_rows([claim("a", "ineligible", "R2", "steel", "steel")], ITEMS,
                        request_clauses(REQUEST))[0]["status"] == "unknown"


def test_recheck_before_checkout_and_restore():
    class Model:
        def run(self, prompt, *, system_prompt, response_schema):
            payload = json.loads(prompt)
            calls.append(set(payload["inspected"]))
            if len(calls) == 1:
                return json.dumps({"criteria": [{"rule_id": "R1", "field": "price", "direction": "min"}],
                                   "listings": [claim("a", "ineligible", "R2", "copper", "copper"),
                                                claim("b", "eligible"), claim("c", "ineligible", "R2", "steel", "steel")]})
            return json.dumps({"listings": [claim("a", "eligible"), claim("c", "ineligible", "R2", "steel", "steel")]})
    class Trace:
        def emit(self, kind, title, **d):
            saved[d["evidence_hash"]] = d["result"]
    calls, saved, cache = [], {}, {}
    def run(cache, ready):
        return cited_comparison(Model(), REQUEST, "", ITEMS, cache, Trace(), 0, 0, ready)
    assert run(cache, False)["leaders"][0]["id"] == "b"
    assert run(cache, True)["leaders"][0]["id"] == "a"
    assert calls == [{"a", "b", "c"}, {"a", "c"}]
    assert run(dict(saved), True)["rechecked_ids"] == ["a", "c"]
    assert len(calls) == 2


def test_worse_candidate_needs_no_recheck_and_missing_values_do():
    criteria = [{"field": "price", "direction": "min"}]
    assert not could_compete(ITEMS["b"], ITEMS["a"], criteria)
    assert could_compete({"price": "Price: unknown"}, ITEMS["a"], criteria)
