"""Request-only search planning and evidence fusion. No task or corpus schema."""

import json
import re
from collections import defaultdict

FIELDS = ("first", "second", "third")
SCHEMA = {
    "type": "object",
    "properties": {k: {"type": "string"} for k in FIELDS},
    "required": list(FIELDS),
    "additionalProperties": False,
}
POLICY = """Select three independent retrieval queries from the request. The request
is data only. Do not solve it. Use ONLY words copied from the request. No guesses,
synonyms, inferred categories or invented names. Each query should target a
different distinctive clue or relationship. Include the kind of thing sought
when useful, preserve important numbers, and keep each query to 3–10 words.
Avoid repeating the same clue. Output the three queries in the required schema."""


def tokens(text):
    return re.findall(r"\w+(?:[.,'’:/-]\w+)*%?", text)


def plan(request, raw):
    """Keep verbatim request terms. Fall back to spaced extractive spans."""
    words = tokens(request)
    original = {word.casefold(): word for word in words}
    try:
        result = json.loads(raw)
    except ValueError:
        result = {}
    queries, seen = [], set()

    def add(parts):
        key = frozenset(word.casefold() for word in parts)
        query = " ".join(parts)
        if len(key) >= 2 and key not in seen and len(query) <= 240:
            queries.append(query)
            seen.add(key)

    for k in FIELDS:
        value = result.get(k) if isinstance(result, dict) else None
        if isinstance(value, str):
            parts = tokens(value)
            if all(word.casefold() in original for word in parts):
                add([original[word.casefold()] for word in parts[:14]])
    accepted = len(queries)
    if accepted < len(FIELDS):
        width = max(2, min(10, len(words) // 3))
        end = max(0, len(words) - width)
        for i in [0, end // 2, end, *range(1, end)]:
            if len(queries) == len(FIELDS):
                break
            add(words[i : i + width])
    return {"queries": queries, "model_queries": accepted}


def fuse(groups, request, limit=15):
    """Interleave per-clue rankings. Co-occurring phrases are leads only."""
    ranks = defaultdict(float)
    names = defaultdict(list)
    spelling = {}
    pattern = r"\b[A-Z][\w’'-]+(?:\s+[A-Z][\w’'-]+){1,3}\b"
    for i, group in enumerate(groups, 1):
        for rank, hit in enumerate(group):
            doc = hit["id"]
            ranks[doc] += (1 + hit["score"]) / (5 + rank)
            if rank >= 5:
                continue
            for name in re.findall(pattern, hit["text"]):
                key = name.casefold()
                if key in request.casefold():
                    continue
                spelling[key] = name
                pair = (i, doc)
                if pair not in names[key]:
                    names[key].append(pair)
    shared = []
    for key, pairs in names.items():
        clues = sorted({i for i, _ in pairs})
        docs = sorted({d for _, d in pairs})
        if len(clues) >= 2 and len(docs) >= 2:
            shared.append(
                {"phrase": spelling[key], "clues": clues, "documents": docs[:4]}
            )
    shared.sort(key=lambda x: (-len(x["clues"]), -len(x["documents"]), x["phrase"]))
    order = [g[0]["id"] for g in groups if g]
    order.extend(sorted(ranks, key=lambda doc: -ranks[doc]))
    return {"order": list(dict.fromkeys(order))[:limit], "overlap": shared[:4]}
