import json

from .webshop_comparison import compare_observations, rank_observations


REQUEST = "Choose the least expensive compatible cable. Break ties with the best rating."


def listing(price, rating):
    return {"price": f"Price: {price}", "rating": f"Rating: {rating}", "title": "cable"}


def assessment(items):
    return {"criteria": [{"quote": "least expensive", "field": "price", "direction": "min"},
                         {"quote": "best rating", "field": "rating", "direction": "max"}],
            "eligibility_conditions": ["compatible cable"],
            "listings": [{"id": k, "status": "eligible", "reason": "Matching connector"} for k in items]}


def leaders(items, claims):
    result = rank_observations(REQUEST, items, claims)
    return [row["id"] for row in result["leaders"]]


def test_units_priority_eligibility_and_indifference_to_ids_and_order():
    items = {"z": listing("$1,010.00", "5"), "m": listing("$9.99", "2"),
             "a": listing("$9.99", "4"), "p": listing("$1", "5")}
    claims = assessment(items)
    claims["listings"][-1]["status"] = "ineligible"
    assert leaders(items, claims) == ["a"]
    items["m"]["rating"] = "Rating: 4"
    assert leaders(dict(reversed(list(items.items()))), claims) == ["a", "m"]
    claims["criteria"].reverse()
    assert leaders(items, claims) == ["z"]


def test_uncertainty_and_unquoted_objective():
    items = {"x": listing("$7 to $9", "2"), "y": listing("$8", "4")}
    claims = assessment(items)
    assert leaders(items, claims) == []
    claims["listings"][0]["status"] = "unknown"
    assert leaders(items, claims) == ["y"]
    claims["criteria"][0]["quote"] = "prefer red"
    assert leaders(items, claims) == []


def test_cache_survives_navigation_and_is_invalidated_by_new_evidence():
    items = {"x": listing("$3", "2"), "y": listing("$8", "4")}
    class Actor:
        def run(self, prompt, **kwargs):
            assert set(json.loads(prompt)) == {"request", "prior_evidence", "inspected"}
            return json.dumps(assessment(items))
    class Trace:
        def emit(self, kind, title, **event):
            events.append(event)
    events = []
    def compare(cache):
        return compare_observations(Actor(), REQUEST, "", items, cache, Trace(), 0, 1)
    first = compare({})
    restored = {e["evidence_hash"]: e["result"] for e in events}
    items["x"]["search"] = "another route to the same cable"
    assert compare(restored) == first
    assert len(events) == 1
    items["x"]["price"] = "Price: $9"
    assert compare(restored)["leaders"][0]["id"] == "y"
    assert len(events) == 2
