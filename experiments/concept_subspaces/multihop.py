"""Expand retrieved observations via concepts shared across archived sources."""

import math
import re
from collections import defaultdict
from itertools import pairwise

from .evidence_archive import terms


def concepts(text):
    words = re.findall(r"\w+", text.casefold())
    singles = {w for w in words if len(w) >= 4 or w.isdecimal()}
    return singles | {
        f"{a} {b}" for a, b in pairwise(words) if a in singles or b in singles
    }


class MultiHopArchive:
    """Keep the original first hop. Only archived source passages can form paths."""

    def __init__(self, base):
        self.base = base
        self.entries = base.entries
        self.links = defaultdict(list)
        self.keys = {}
        for pid, row in self.entries.items():
            if row["kind"] == "source":
                self.keys[pid] = concepts(row["text"])
                for key in self.keys[pid]:
                    self.links[key].append(pid)

    def expand(self, seeds, goal, focus):
        # Prefer specific concepts learned from the passage, and continuations
        # that cover more of the request. Never join on a question word alone.
        n = len(self.keys)
        supplied = concepts(goal + " " + focus)
        direct = {self.entries[k]["text"].casefold() for k in seeds}
        for seed in seeds:
            start = self.entries[seed]
            remaining = terms(goal) - terms(start["text"])
            options = {}
            for key in sorted(self.keys[seed] - supplied):
                matches = self.links[key]
                if not 2 <= len(matches) <= max(2, n // 20):
                    continue
                weight = math.log1p(n / len(matches)) * (1.5 if " " in key else 1)
                for dest in matches:
                    row = self.entries[dest]
                    if (
                        row["docid"] == start["docid"]
                        or row["text"].casefold() in direct
                    ):
                        continue
                    if dest not in options or weight > options[dest][0]:
                        options[dest] = weight, key
            ranked = []
            for dest, (weight, key) in options.items():
                extra = remaining & self.keys[dest]
                gain = sum(math.log1p(n / len(self.links[w])) for w in sorted(extra))
                ranked.append((-(weight + gain), dest, key))
            for _, dest, key in sorted(ranked)[:2]:
                yield {"start": seed, "concept": key, "end": dest}

    def recall(self, goal, focus, judge):
        result = self.base.recall(goal, focus, judge)
        hits = result["hits"]
        seeds = [k for k in hits if k in self.keys]
        paths = {f"path{i}": p for i, p in enumerate(self.expand(seeds, goal, focus))}
        result["multihop"] = {"direct": seeds, "paths": paths, "selected": None}
        if not paths:
            return result
        pairs = {
            k: (
                f"First source: {hits[p['start']]['text']}\n"
                f"Shared concept: {p['concept']}\n"
                f"Second source: {self.entries[p['end']]['text']}"
            )
            for k, p in paths.items()
        }
        scores = judge(
            goal,
            "Follow the shared concept. Does the second source add a relevant fact "
            "beyond the first for this request? Current focus: " + focus,
            pairs,
        )
        if set(scores) != set(paths):
            raise ValueError("Incomplete multi-hop ranking")
        for key, path in paths.items():
            path["score"] = scores[key]
        best = max(paths, key=scores.get)
        if scores[best] < 0.1:
            return result
        path = paths[best]
        result["multihop"]["selected"] = best
        # Preserve the top direct hit and show both ends as original quotes.
        # No additional prompt slots, generated summaries or synthetic citations.
        order = list(dict.fromkeys([seeds[0], path["start"], path["end"], *seeds]))
        result["hits"] = {k: v for k, v in hits.items() if k not in seeds}
        result["hits"].update((k, self.entries[k]) for k in order[:3])
        return result
