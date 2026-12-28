"""Final-question evidence checks. No access to the dataset or the scorer."""

import re

POLICY = """
For final decisions, distinguish a sourced statement about a candidate from proof
that it is the requested subject. Earlier responses are hypotheses. Start from the
most discriminating clues, without assuming any previous candidate is correct.
When passages are available, report candidate (short identity), fit (gap, conflict,
or supported), and test (specific distinguishing clue or contradiction).
On check_candidate, name your best lead (or "unresolved" if none), put its
strongest passage ID first in passages, leave value empty. Put a fresh search on the least
supported clue in next_query, omitting the candidate name to find alternatives.
Pin useful evidence in passages. Inspect a new result and compare it with the
earlier evidence. Discard contradicted candidates. A finish requires support for
both identity and the precise requested attribute. Cite both using passage IDs.
For a gap or conflict investigate instead of finishing. On the last step give
the best evidenced answer even if uncertain and report fit honestly."""


def prepare(state, menu, schema):
    """Derive the next verification move from durable action history."""
    menu["PCMS"] = re.sub(r"(?m)^\[confirmed\]", "[source]", menu["PCMS"])
    menu["evidence_scope"] = "Source text only. Candidate identity is unverified."
    if not menu["passages"]:
        return
    props = schema["properties"]
    props.update(
        candidate={"type": "string"},
        fit={"type": "string", "enum": ["gap", "conflict", "supported"]},
        test={"type": "string"},
    )
    schema["required"] = list(props)
    history = state["history"]
    last = next(
        (
            i
            for i in reversed(range(len(history)))
            if history[i].get("probe") and not history[i].get("error")
        ),
        None,
    )
    moves = menu["choices"]
    if last is not None:
        menu["last_check"] = history[last]["probe"]
    if menu["remaining_steps"] <= 1:
        menu["check_stage"] = "last step"
        return

    # A probe requires a new query followed by a new document from that query.
    # A failed open, rejected query or unrelated document cannot satisfy it.
    inspected = last is not None and any(
        h["action"] == "get_document"
        and not h.get("error")
        and h["argument"] in history[last]["probe"]["results"]
        for h in history[last + 1 :]
    )
    if last is not None and not inspected:
        options = [
            f"open:{i}"
            for i in history[last]["probe"]["results"]
            if f"open:{i}" in menu["unread"]
        ]
        if options:
            moves = options
            menu["strategy"] = "Open a fresh source to test the candidate."
            menu["check_stage"] = "inspect"
        else:
            moves = ["check_candidate"]
            menu["strategy"] = "No fresh source. Try a different discriminating clue."
            menu["check_stage"] = "retry"
    elif not inspected:
        moves = ["check_candidate"]
        menu["strategy"] = (
            "Before answering, use check_candidate to test a specific clue."
        )
        menu["check_stage"] = "challenge"
    else:
        menu["check_stage"] = "compare"
        menu["strategy"] = "Compare evidence. If conflicted or incomplete, investigate."
        moves = [*moves, "check_candidate"]
    menu["choices"] = schema["properties"]["choice"]["enum"] = moves


def probe(raw, menu):
    """Translate a check into one budgeted search, including disputed finishes."""
    if raw.get("choice") not in menu["choices"]:
        raise ValueError("Choose a listed move.")
    if raw["choice"].startswith("finish:") and menu["remaining_steps"] > 1:
        if menu.get("check_stage") != "compare":
            raise ValueError("Inspect a fresh source before finishing.")
        if not all(
            isinstance(raw.get(k), str) and raw[k].strip()
            for k in ("candidate", "test")
        ):
            raise ValueError("Identify the candidate and the clue checked.")
    if raw["choice"] != "check_candidate" and not (
        raw["choice"].startswith("finish:")
        and menu["remaining_steps"] > 1
        and raw.get("fit") != "supported"
    ):
        return None
    result = {}
    for field in ("candidate", "test", "next_query"):
        value = raw.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Name the candidate, clue and fresh query to check.")
        result[field] = " ".join(value.split())[:240]
    result["fit"] = raw.get("fit")
    return result
