"""Reconsider a proposed value when two documents also support its subject."""

import re


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def witnesses(candidate):
    """Keep distinct passages from distinct documents, with a value citation first."""
    subject = normalize(candidate["subject"])
    answer = normalize(candidate["answer"])
    if not subject or not answer:
        return []
    terms = set(subject.split()) | set(answer.split())
    refs = candidate["refs"]
    values = set(candidate["value_ids"])
    matches = []
    for pid, row in refs.items():
        quote = normalize(row["quote"])
        if row["docid"] and terms <= set(quote.split()):
            matches.append((pid, row["docid"], quote))
    for pid, doc, text in matches:
        if pid not in values:
            continue
        for other, source, quote in matches:
            if source != doc and quote != text:
                return [pid, other]
    return []


def compare(candidates, grades, winner):
    """One vote per clue. Preserve the prior decision on ties or ambiguity."""
    floor = (
        len(set(grades[winner]["supported_conditions"])) if winner is not None else 0
    )
    counts = []
    best = {}
    for index, (candidate, grade) in enumerate(zip(candidates, grades, strict=True)):
        clues = sorted(set(grade["supported_conditions"]))
        pair = witnesses(candidate)
        if (
            not grade["grounded"]
            or grade["conflicts"]
            or grade.get("value_check", {}).get("verdict") == "contradicted"
        ):
            status = "citation or conflict check failed"
        elif len(clues) < 2 or len(clues) <= floor:
            status = "insufficient identifying clues"
        elif not pair:
            status = "missing distinct source pair"
        else:
            status = "eligible"
            key = normalize(candidate["answer"])
            if key not in best or len(clues) > best[key][0]:
                best[key] = (len(clues), index)
        counts.append(
            {
                "candidate": index,
                "subject": candidate["subject"],
                "value": candidate["answer"],
                "clues": clues,
                "passages": pair,
                "documents": [candidate["refs"][k]["docid"] for k in pair],
                "decision": status,
            }
        )
    peak = max((n for n, _ in best.values()), default=0)
    alternatives = [i for n, i in best.values() if n == peak]
    chosen = alternatives[0] if len(alternatives) == 1 else winner
    return {
        "initial": winner,
        "minimum_clues": max(2, floor + 1),
        "candidates": counts,
        "leaders": alternatives,
        "winner": chosen,
        "changed": chosen != winner,
    }
