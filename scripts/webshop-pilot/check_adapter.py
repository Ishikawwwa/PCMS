import json
from pathlib import Path
from types import SimpleNamespace

from experiments.concept_subspaces.run_webshop_pilot import simulate_bundle


class FixtureEnv:
    def __init__(self):
        self.sessions = {}

    def step(self, session, action):
        if action == "reset[]":
            self.sessions[session] = {"page_type": "init"}
            return "Goal and Search", 0, False, 0, True
        if action == "click[Buy Now]":
            self.sessions[session] = {"page_type": "end", "asin": "product123", "reward": 1.0}
            return "Result: [Success]", 1, True, 1, True
        return "Item page and Buy Now", 0, False, 0, True


class FixtureActor:
    def run(self, prompt, system_prompt):
        context = json.loads(prompt)["prior_memory"]
        if self.turn:
            assert "product123" in context
        else:
            assert not context
        return "click[Buy Now]"


class FixtureMemory:
    def __init__(self):
        self.events = []

    def recall(self, query, token_limit):
        assert token_limit == 1024
        return {"context": "\n".join(event.text for event in self.events)}

    def observe(self, event):
        self.events.append(event)


trace = SimpleNamespace(emit=lambda *args, **kwargs: 1, before=lambda *args, **kwargs: None)
storefront = SimpleNamespace(product_item_dict={"product123": {"Title": "Sample item", "Price": "$10.00"}})
directory = Path(__file__).parent / "adapter-check"
directory.mkdir(exist_ok=True)
memory = FixtureMemory()
result = simulate_bundle(0, ["Buy sample", "Find a match for the prior sample"], FixtureEnv(),
                         storefront, FixtureActor(), memory, trace, lambda dataset, scores: all(scores), directory)
assert result["passed"] and result["products_passed"] == 2
assert memory.events[1].subject == "Product 1"
assert "Result: [Success]" not in memory.events[1].text
print("WebShopping adapter checks passed")
