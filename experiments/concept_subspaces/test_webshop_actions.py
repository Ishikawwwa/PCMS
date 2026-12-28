import json

from .webshop_actions import select_action


class Actor:
    def __init__(self, selection):
        self.selection = selection

    def run(self, prompt, *, system_prompt, response_schema):
        self.task = json.loads(prompt)
        self.fields = response_schema["properties"]
        return json.dumps(self.selection)


def test_current_page_choices_round_trip_exact_storefront_labels():
    actor = Actor({"choice": "C2"})
    allowed = ["click[Back to Search]", "click[< Prev]", "click[Some Variant]"]
    _, action, error, menu = select_action(actor, {}, "role", allowed, {"page_type": "search", "page_num": 1})
    assert menu == actor.task["available_actions"] == {"C1": allowed[0], "C2": allowed[2]}
    assert actor.fields["choice"]["enum"] == list(menu)
    assert (action, error) == (allowed[2], "")


def test_search_text_and_click_ids_only_work_on_their_own_page():
    def choose(selection, allowed, page):
        return select_action(Actor(selection), {}, "role", allowed, {"page_type": page})[1:3]

    assert choose({"query": "blue wool"}, ["search[]"], "init") == ("search[blue wool]", "")
    for selection in ({"choice": "C1"}, {"query": ""}, {"query": "x]click[Buy Now"}):
        action, feedback = choose(selection, ["search[]"], "init")
        assert action is None and feedback
    for selection in ({"choice": "C99"}, {"query": "blue wool"}, {"choice": "C1", "query": "x"}):
        action, feedback = choose(selection, ["click[Buy Now]"], "item")
        assert action is None and feedback
