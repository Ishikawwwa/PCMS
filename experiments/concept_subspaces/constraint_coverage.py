"""Choose observations for inspection. A nomination never establishes a fact."""

import re


def boundary_text(text):
    """Match complete names at word boundaries, ignoring case and punctuation."""
    return " " + " ".join(re.findall(r"\w+", text.casefold())) + " "


def nominate(subjects, previews, scores, budget):
    """Compare local field winners, then cover each unresolved clue in request order.

    Inputs are only observed names, previews and per-question relevance judgments.
    One preview can be in multiple entity spaces. Deduplicate after nomination.
    The returned audit includes nominations that did not fit the action budget.
    """

    def winner(row, candidates):
        return min(candidates, key=lambda source: (-row[source], source))

    field = scores["field"]
    if any(row.keys() != previews.keys() for row in scores.values()):
        raise ValueError("Missing or unexpected observation for a clue")
    texts = {doc: boundary_text(text) for doc, text in previews.items()}
    local = {}
    for subject_id, name in subjects.items():
        key = boundary_text(name)
        if not key.strip():
            continue
        members = [doc for doc, text in texts.items() if key in text]
        if members:
            doc = winner(field, members)
            local[subject_id] = {
                "name": name,
                "winner": doc,
                "score": field[doc],
                "members": sorted(members),
            }

    votes = {}
    scoped = {m["winner"] for m in local.values()}
    if field:
        votes["field"] = winner(field, scoped or field)
    for clue, row in scores.items():
        if clue != "field" and row:
            votes[clue] = winner(row, row)

    chosen = {}
    for key, doc in votes.items():
        if doc in chosen or len(chosen) < budget:
            chosen.setdefault(doc, []).append({"clue": key, "score": scores[key][doc]})
    return chosen, {
        "field_by_entity": local,
        "field_scope": "entity" if local else "all",
        "nominees": votes,
        "deferred": [k for k, doc in votes.items() if doc not in chosen],
        "open_budget": budget,
    }
