"""Spend one existing investigation branch on unresolved evidence, before verification."""

from statistics import mean

FIELD = (
    "Does preview {id} explicitly give the requested value for a plausible subject "
    "of the request? The subject can be new. Require the specific attribute and "
    "some identifying evidence, without requiring every clue."
)
CLUE = (
    "Does preview {id} provide concrete evidence for this particular condition? "
    "Count semantic equivalents and retain qualifiers. Ignore unrelated details. "
    "The preview need not establish the other conditions."
)


def unread(entries, seen, opened):
    """Deduplicate by source. Repetition never counts as independent support."""
    pool = {}
    for item in entries.values():
        if item["kind"] == "lead" and item["docid"] not in opened:
            pool.setdefault(item["docid"], item["text"])
    for doc, text in seen.items():
        if doc not in opened:
            pool[doc] = text
    return {doc: " ".join(text.split()) for doc, text in pool.items() if text.strip()}


def normalized(text):
    return " ".join(text.casefold().split()).strip(" .?!")


def gaps(request, board, subject):
    """Only retire the same condition for the proposed subject with a positive mark."""
    supported = set()
    for row in board["checks"]["rows"].values():
        if normalized(subject) and normalized(row["name"]) == normalized(subject):
            for key, value in row["cells"].items():
                if value.startswith("+") and key in board["requirements"]:
                    supported.add(normalized(board["requirements"][key]))
    return {
        "field": request["field"],
        **{
            key: text
            for key, text in request["conditions"].items()
            if normalized(text) not in supported
        },
    }


def select(scores, limit):
    """One direct value check, then the most distinctive independent clues.

    Each condition votes for its strongest preview. Compare peaks above that
    condition's typical score so a broad criterion cannot dominate by volume.
    """
    picks = []
    for key, row in scores.items():
        if not row:
            continue
        top = max(row.values())
        if top <= 0.5:
            continue
        doc = min(doc for doc, value in row.items() if value == top)
        picks.append((key, doc, top, top - mean(row.values())))
    picks.sort(key=lambda pick: (pick[0] != "field", -pick[3], -pick[2], pick[0]))
    winners = {}
    for key, doc, score, margin in picks:
        winners.setdefault(doc, []).append(
            {"clue": key, "score": score, "margin": margin}
        )
    return dict(list(winners.items())[:limit])
