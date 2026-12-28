"""Read-only retrieval over a single interaction history, independent of the task."""

import math
import re
from collections import Counter


def terms(text):
    return set(re.findall(r"\w+", text.casefold()))


class EvidenceArchive:
    """Rank the full text locally, then ask a relevance judge about a small pool."""

    def __init__(self, entries):
        self.entries = entries
        self.index = {}
        self.length = {}
        for key, entry in entries.items():
            tokens = re.findall(r"\w+", entry["text"].casefold())
            self.length[key] = len(tokens)
            for term, freq in Counter(tokens).items():
                self.index.setdefault(term, {})[key] = freq
        self.average = sum(self.length.values()) / max(1, len(entries)) or 1

    def shortlist(self, goal, focus):
        weights = Counter()
        goal_terms, focus_terms = terms(goal), terms(focus)
        for term in sorted(goal_terms | focus_terms):
            postings = self.index.get(term, {})
            idf = math.log(
                1 + (len(self.entries) - len(postings) + 0.5) / (len(postings) + 0.5)
            )
            boost = (1 if term in goal_terms else 0) + (2 if term in focus_terms else 0)
            for key, freq in postings.items():
                weights[key] += (
                    boost
                    * idf
                    * freq
                    * 2.2
                    / (freq + 1.2 * (0.25 + 0.75 * self.length[key] / self.average))
                )
        ordered = sorted(weights, key=lambda k: (-weights[k], k))
        pool = {}
        # Preserve different evidence types, including short prior decisions.
        for kind, n in (("decision", 3), ("source", 6), ("lead", 2), ("note", 1)):
            keys = [k for k in ordered if self.entries[k]["kind"] == kind]
            pool.update((k, self.entries[k]) for k in keys[:n])
        for key in ordered:
            if len(pool) >= 12:
                break
            pool[key] = self.entries[key]
        return pool

    def recall(self, goal, focus, judge):
        pool = self.shortlist(goal, focus)
        if not pool:
            return {"scores": {}, "hits": {}}
        scores = judge(
            goal, focus, {k: f"{e['kind']}: {e['text']}" for k, e in pool.items()}
        )
        if set(scores) != set(pool):
            raise ValueError("Incomplete history ranking")
        # Relevance is not an assertion of truth. Keep provenance on every hit.
        hits = {}
        for kind, n in (("decision", 2), ("source", 3), ("lead", 1), ("note", 1)):
            keys = [k for k in pool if pool[k]["kind"] == kind]
            selected = sorted(keys, key=lambda k: -scores[k])[:n]
            for k in selected:
                if scores[k] >= 0.1 or (
                    k == selected[0] and kind in ("decision", "source")
                ):
                    hits[k] = pool[k]
        return {"scores": scores, "hits": hits}
