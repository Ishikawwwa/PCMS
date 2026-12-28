"""Final comparison over an existing ranking. No task, labels or model calls."""

from .corroborated_answers import normalize


def compare(rows, winner):
    """Match the offline selector. Repeated proposals for a value never add votes."""
    counts = []
    strongest = {}
    for i, row in enumerate(rows):
        clues = sorted(set(row["supported_conditions"]))
        eligible = bool(
            row["grounded"]
            and not row["conflicts"]
            and (row.get("value_check") or {}).get("verdict") != "contradicted"
        )
        counts.append(
            {
                "candidate": i,
                "answer": row["answer"],
                "clues": clues,
                "count": len(clues),
                "eligible": eligible,
                "passages": row["passages"],
                "origin": row["origin"],
            }
        )
        if eligible:
            key = normalize(row["answer"])
            if key not in strongest or len(clues) > strongest[key][0]:
                strongest[key] = (len(clues), i)
    peak = max((n for n, _ in strongest.values()), default=0)
    leaders = [i for n, i in strongest.values() if n == peak]
    chosen = winner
    if winner is None:
        reason = "No submission to compare"
    elif peak < 2:
        reason = "Fewer than two supported constraints"
    elif peak <= counts[winner]["count"]:
        reason = "No strict improvement"
    elif len(leaders) != 1:
        reason = "Distinct answers tied for the most support"
    elif normalize(rows[leaders[0]]["answer"]) == normalize(rows[winner]["answer"]):
        reason = "Same answer"
    else:
        chosen = leaders[0]
        reason = "Unique answer with more supported constraints"
    return {
        "initial": winner,
        "winner": chosen,
        "changed": chosen != winner,
        "reason": reason,
        "leaders": leaders,
        "candidates": counts,
    }
