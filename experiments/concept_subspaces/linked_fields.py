"""Two local checks for a proposed answer. Only observed text enters these rules."""

import re
from collections import Counter

from .evidence_challenge import norm

STOP = {
    "name",
    "the",
    "they",
    "that",
    "these",
    "this",
    "which",
    "their",
    "what",
    "when",
    "who",
    "his",
    "her",
    "for",
    "from",
    "about",
    "with",
    "its",
    "certain",
    "and",
    "one",
    "first",
    "show",
    "any",
    "two",
    "them",
    "was",
    "were",
    "some",
    "between",
    "provide",
}


def terms(text):
    return [w for w in norm(text).split() if len(w) >= 3 and w not in STOP]


def source_names(refs):
    proper = re.compile(r"\b[A-Z][a-z]{3,}\b")
    freq = Counter(
        w for text in refs for w in proper.findall(text) if w.lower() not in STOP
    )
    headings = {
        w
        for text in refs
        for line in text.splitlines()
        if 1 <= len(line.split()) <= 8 and ":" not in line and not line.endswith(".")
        for w in proper.findall(line)
    }
    return sorted(
        [w for w, n in freq.items() if n >= 2],
        key=lambda w: (w in headings, freq[w], len(w)),
        reverse=True,
    )


def previous(entries, docs, field, current):
    """Choose one cited lead by field coverage, then recency."""
    requested = set(terms(field))
    options = []
    if not requested:
        return None
    for v in entries.values():
        if v["kind"] != "decision":
            continue
        question, sep, value = v["text"].partition("\nPrior response (unverified): ")
        if (
            not sep
            or not norm(value)
            or value == "unanswered"
            or norm(value) == norm(current)
            or len(value.split()) > 10
        ):
            continue
        overlap = len(requested.intersection(terms(question))) / len(requested)
        ids = list(dict.fromkeys(row["docid"] for row in v["references"]))
        if overlap < 0.7 or not ids:
            continue
        names = source_names([docs[doc] for doc in ids if doc in docs])
        options.append(
            {
                "value": value,
                "turn": v["turn"],
                "overlap": overlap,
                "cited": ids,
                "names": names[:10],
            }
        )
    return max(options, key=lambda item: (item["overlap"], item["turn"]), default=None)


def contains(text, name):
    return bool(norm(name)) and f" {norm(name)} " in f" {norm(text)} "


def witness(prior, query, evidence):
    """Return a literal source link, never a note written by the actor."""
    if not prior or not prior["names"]:
        return None
    anchor = prior["names"][0]
    if not set(norm(anchor).split()).isdisjoint(norm(query).split()):
        return None
    return next(
        (
            pid
            for pid, row in evidence.items()
            if row["docid"] in prior["cited"] and contains(row["quote"], anchor)
        ),
        None,
    )


def corroborate(prior, field, fresh):
    """Both names and a requested term must occur in the same newly opened span."""
    requested = set(terms(field))
    best = None
    for pid, row in fresh.items():
        text = row["quote"]
        if not contains(text, prior["value"]) or not contains(text, prior["names"][0]):
            continue
        overlap = sorted(requested.intersection(terms(text)))
        if overlap and (best is None or len(overlap) > len(best["role"])):
            best = {"pid": pid, "role": overlap, "proposal": prior["value"]}
    return best


def quoted_values(ranking, field, current, evidence):
    """Collect distinct multiword quotes immediately adjacent to a field term."""
    fields = set(terms(field))
    quotes = {}
    for row in ranking:
        name = row["answer"].strip()
        if not name or not row["grounded"]:
            continue
        for pid in row["values"]:
            txt = evidence[pid]["quote"]
            if not contains(txt, name):
                continue
            for match in re.finditer(r'["“]([^"“”]{5,180})["”]', txt):
                title = match[1].strip()
                left = norm(txt[: match.start()]).split()[-1:]
                right = norm(txt[match.end() :]).split()[:1]
                links = [w for w in left + right if len(w) >= 4 and w in fields]
                if (
                    links
                    and norm(title)
                    and norm(title) not in {norm(name), norm(current)}
                    and "|" not in title
                    and len(title.split()) >= 2
                ):
                    quotes.setdefault(
                        norm(title), {"proposal": title, "pid": pid, "adjacent": links}
                    )
    return list(quotes.values())
