"""Candidate-scoped outstanding evidence requirements for a single decision."""

import re
from copy import deepcopy

from .websearch_actor import normalize, query_key

POLICY = """
Treat every explicit requirement as binding. Never relax a contradiction or
assume the question is wrong to save a candidate. Keep the candidate name stable.
On check_candidate record ONE precise missing fact or discrepancy in test. Use
a short new query for that fact. Seek alternatives if the lead conflicts.
The ledger preserves tests by candidate. For each test you can settle, put
its id, a fresh passage ID and the decisive short verbatim quote in resolutions.
Use [] unless that exact fact is established for this candidate. Evidence about
a different attribute does not count. A conflict stays open until reconciled.
To report another unresolved requirement use fit gap or conflict and test.
To switch, name the new candidate and check it. An early answer requires all
its tests resolved, fit supported, and citations. Resolve and finish on the
same move when possible. Keep notes brief. Never repeat a query.
"""


def prepare(state, menu, schema):
    if not menu.get("check_stage"):
        return
    menu["ledger"] = state.get("ledger", [])
    if state["history"] and state["history"][-1].get("redirect"):
        previous = state["history"][-1]
        menu["last_redirect"] = {
            "reason": previous["redirect"]["reason"],
            "executed": [previous["action"], previous["argument"]],
        }
    menu["previous_queries"] = state["queries"]
    props = schema["properties"]
    item = {
        "id": {"type": "string"},
        "passage": {"type": "string"},
        "quote": {"type": "string"},
    }
    props["resolutions"] = {
        "type": "array",
        "items": {
            "type": "object",
            "properties": item,
            "required": list(item),
            "additionalProperties": False,
        },
    }
    schema["required"] = list(props)


def key(text):
    return re.sub(r"[^\w]+", " ", text.casefold()).strip()


def update(state, raw, evidence):
    ledger = deepcopy(state.get("ledger", []))
    name = normalize(raw.get("candidate", ""))[:180]
    clue = normalize(raw.get("test", ""))[:360]
    step = len(state["history"]) + 1
    issues = [x for x in ledger if key(x["candidate"]) == key(name)]
    for link in raw.get("resolutions", []):
        if not isinstance(link, dict):
            continue
        issue = next((x for x in issues if x["id"] == link.get("id")), None)
        pid = link.get("passage")
        passage = evidence.get(pid) if isinstance(pid, str) else None
        if not issue or issue.get("proof") or not passage:
            continue
        quote = normalize(link.get("quote", ""))
        # Evidence must come from a source first opened after the issue arose.
        fresh = any(
            h["action"] == "get_document"
            and not h.get("error")
            and h["argument"] == passage["docid"]
            for h in state["history"][issue["step"] :]
        )
        if fresh and quote and quote in passage["quote"]:
            issue["proof"] = {"passage": pid, "quote": quote, "step": step}
    fit = raw.get("fit")
    # A probe always establishes an obligation. Keep additional reported gaps
    # and conflicts even when a later response changes the subject of the test.
    if (
        name
        and clue
        and (raw["choice"] == "check_candidate" or fit in ("gap", "conflict"))
    ):
        if not any(key(x["test"]) == key(clue) and not x.get("proof") for x in issues):
            issue = {
                "candidate": name,
                "id": f"C{step}",
                "step": step,
                "test": clue,
                "kind": "conflict" if fit == "conflict" else "gap",
            }
            issues.append(issue)
            ledger.append(issue)
    return ledger, issues


def redirect(action, state, menu, reason, *, probe=False):
    """Spend the same step on a productive alternative, without a model retry."""
    action["redirect"] = {
        "reason": reason,
        "original": action["choice"],
        "argument": action["argument"],
    }
    action["citations"] = []
    used = set(state["queries"])
    options = [action.get("next_query", ""), *menu["searches"].values()]
    fresh = next((q for q in options if q and query_key(q) not in used), None)
    if not fresh and menu["unread"]:
        # Prefer inspection over an arbitrary query. Preserve outstanding tests.
        choice = next(iter(menu["unread"]))
        action.pop("probe", None)
        action.update(
            action="get_document", choice=choice, argument=choice.split(":", 1)[1]
        )
        return
    if not fresh:
        words = normalize(menu["current_question"]).split()
        fresh = next(
            (
                " ".join(words[i : i + 12])
                for i in range(len(words))
                if query_key(" ".join(words[i : i + 12])) not in used
            ),
            None,
        )
    if not fresh:
        action.pop("probe", None)
        action.update(action="invalid", argument="")
        return
    action.update(
        action="search", argument=fresh, choice="redirect_search", next_query=""
    )
    if probe:
        action["probe"]["next_query"] = fresh


def enforce(state, raw, action, menu, evidence):
    if menu.get("check_stage"):
        ledger, issues = update(state, raw, evidence)
        action["ledger"] = ledger
        if action["action"] == "finish":
            probed = any(
                h.get("probe")
                and not h.get("error")
                and key(h["probe"]["candidate"]) == key(raw.get("candidate", ""))
                for h in state["history"]
            )
            ready = probed and bool(issues) and all(x.get("proof") for x in issues)
            if menu["remaining_steps"] <= 1:
                action["fallback"] = not ready or raw.get("fit") != "supported"
            elif not ready or raw.get("fit") != "supported":
                redirect(action, state, menu, "unresolved candidate evidence")
            else:
                for issue in issues:
                    proof = issue["proof"]
                    citation = {
                        "docid": proof["passage"].split(":")[0],
                        "quote": proof["quote"],
                    }
                    if citation not in action["citations"]:
                        action["citations"].append(citation)
    if (
        action["action"] == "search"
        and query_key(action["argument"]) in state["queries"]
    ):
        redirect(action, state, menu, "duplicate query", probe="probe" in action)
