"""Claim-level memory states. Relevance and repeated retrieval never imply truth."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Attestation:
    """Explicit support for one specific claim. Origin is the original source."""

    origin: str
    quote: str
    opposes: bool = False


def classify(kind, attestations=(), *, disputed=False):
    origins, quotes = set(), set()
    for item in attestations:
        quote = " ".join(item.quote.casefold().split())
        if not item.origin.strip() or not quote:
            continue
        if item.opposes:
            return "disputed"
        origins.add(item.origin.strip().casefold())
        quotes.add(quote)
    if disputed:
        return "disputed"
    if len(origins) >= 2 and len(quotes) >= 2:
        return "verified"
    return {
        "source": "observed",
        "decision": "hypothetical",
        "lead": "hypothetical",
        "note": "inferred",
        "label": "inferred",
    }[kind]


def assessments(history):
    """Rebuild beliefs from committed checks. Reassertion cannot clear a dispute."""
    by_subject = {}
    for step in history:
        check = step.get("verification") or {}
        value = check.get("candidate")
        if step.get("error") or not isinstance(value, str) or not value.strip():
            continue
        subject = " ".join(value.split())
        key = subject.casefold()
        if by_subject.get(key, {}).get("state") == "disputed":
            continue
        fit = check.get("fit")
        status = classify(
            "note" if fit == "supported" else "decision", disputed=fit == "conflict"
        )
        by_subject.pop(key, None)
        by_subject[key] = {
            "subject": subject[:100],
            "state": status,
            "check": str(check.get("test") or "")[:130],
        }
    return list(by_subject.values())
