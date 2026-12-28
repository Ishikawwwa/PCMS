"""Ground a single actor response in the official storefront's current action space."""

import json


def action_menu(allowed, state):
    clicks = dict.fromkeys(action for action in allowed if action.startswith("click["))
    if state["page_type"] == "search" and state["page_num"] == 1:
        clicks.pop("click[< Prev]", None)
    if "search[]" in allowed and not clicks:
        return {}, {"query": {"type": "string"}}
    if "search[]" in allowed or not clicks:
        raise ValueError("Unexpected WebShop page action space")
    menu = {f"C{i}": action for i, action in enumerate(clicks, 1)}
    return menu, {"choice": {"type": "string", "enum": list(menu)}}


def select_action(llm, task, role, allowed, state):
    menu, fields = action_menu(allowed, state)
    schema = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
    task = {**task, "available_actions": menu or {"query": "Enter search text"}}
    raw = llm.run(json.dumps(task, ensure_ascii=False), system_prompt=role, response_schema=schema)
    action, feedback = resolve_selection(raw, menu)
    return raw, action, feedback, menu


def resolve_selection(raw, menu):
    try:
        selection = json.loads(raw)
    except ValueError:
        selection = None
    if isinstance(selection, dict):
        if menu and set(selection) == {"choice"} and isinstance(selection["choice"], str):
            action = menu.get(selection["choice"])
            if action is not None:
                return action, ""
        if not menu and set(selection) == {"query"} and isinstance(selection["query"], str):
            query = selection["query"].strip()
            if query and not any(char in query for char in "[]\r\n"):
                return f"search[{query}]", ""
    return None, ("Select one choice ID from the current page." if menu
                  else "Enter a nonempty single-line search query without brackets.")
