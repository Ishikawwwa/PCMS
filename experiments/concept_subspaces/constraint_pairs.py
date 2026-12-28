"""Request-only pair planning and selection of one follow-up heading."""

import math
import re
from collections import Counter
from itertools import combinations

from .corroborated_answers import normalize, witnesses


def protected(candidate, grade):
    return bool(
        grade["grounded"]
        and not grade["conflicts"]
        and grade.get("value_check", {}).get("verdict") != "contradicted"
        and len(set(grade["supported_conditions"])) >= 2
        and witnesses(candidate)
    )


def plan(request, conditions, used, limit):
    """Combine literal clauses only. Never append an inferred subject or answer."""
    if limit <= 0:
        return []
    seen = set(used)
    result = []
    # Slice the actual request to preserve the original words, even if a model
    # returned a different capitalization or omitted punctuation between words.
    words = list(re.finditer(r"\w+", request))
    tokens = [match[0].casefold() for match in words]
    valid = {}
    for key, value in conditions.items():
        terms = normalize(value).split()
        if not terms:
            continue
        for start, token in enumerate(tokens):
            if token == terms[0] and tokens[start : start + len(terms)] == terms:
                end = start + len(terms) - 1
                valid.setdefault(
                    tuple(terms),
                    (start, key, request[words[start].start() : words[end].end()]),
                )
                break
    for (_, a, left), (_, b, right) in combinations(sorted(valid.values()), 2):
        query = " ".join((left + " " + right).split())
        if query.casefold() in seen:
            continue
        seen.add(query.casefold())
        result.append({"clues": [a, b], "query": query, "hits": None})
        if len(result) == limit:
            break
    return result


def heading(text):
    match = re.search(r"(?im)^title:\s*([^\n]+)", text)
    return (match[1] if match else text.splitlines()[0]).strip()[:150]


def coverage(documents, conditions):
    """Score only the follow-up search priority. No term overlap test for admission."""

    def words(text):
        return set(normalize(text).split())

    windows = {key: [words(text) for text in spans] for key, spans in documents.items()}
    freq = Counter(w for spans in windows.values() for w in set().union(*spans))

    def weight(terms):
        return sum(math.log((len(windows) + 1) / (1 + freq[w])) for w in sorted(terms))

    clues = list(map(words, conditions.values()))
    scores = {}
    for key, parts in windows.items():
        scores[key] = round(
            sum(
                max((weight(clue & part) for part in parts), default=0)
                / max(weight(clue), 1e-8)
                for clue in clues
            ),
            6,
        )
    return scores
