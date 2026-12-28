"""Independent semantic candidate lists over immutable, task-local source text."""

import json
from collections import defaultdict

from .semantic_discovery import BATCH, scan


class ConstraintRetrieval:
    def __init__(self, index, groups, judge, progress):
        self.rows = {k: {"text": v} for k, v in index.text.items()}
        self.judge = judge
        self.progress = progress
        self.total = len(self.rows) * sum(len(g["conditions"]) for g in groups)
        self.done = 0
        # A name mentioned in text or a high relevance score cannot grant ownership.
        self.owners = defaultdict(set)
        for subject, postings in index.owners.items():
            for key in postings.get(subject, ()):
                self.owners[key].add(subject)

    def rank(self, target, owner, condition):
        """Do not let other requirements enter this discovery prompt or shortlist."""
        focus = json.dumps(
            {"target": target, "owner": owner, "requirement": condition},
            ensure_ascii=False,
        )
        scores = {}

        def checkpoint(batch):
            if self.progress:
                self.progress(self.done + len(batch), self.total)

        scan(focus, self.rows, self.judge, scores, checkpoint)
        self.done += len(scores)
        top = sorted(scores, key=lambda k: (-scores[k], k))[:BATCH]
        return {"scanned": len(scores), "top": {k: scores[k] for k in top}}

    def candidates(self, top, owner, members, raw, *, unbound=False):
        """Group newly discovered sources by existing owner for verification."""
        batches = defaultdict(list)
        for key in top:
            subjects = self.owners.get(key, set())
            if unbound:
                subjects = set()
            if owner and subjects and owner not in subjects:
                continue
            if not subjects:
                batches[None].append(key)
                continue
            for subject in [owner] if owner else sorted(subjects):
                if key in members.get(subject, {}).get("support", ()) or (
                    subject == owner and key in raw["owned"]
                ):
                    continue
                batches[subject].append(key)
        return batches


def partial_bundles(support, conditions):
    """Prefer coverage of distinct requirements to repeated hits on one fact."""
    partial = []
    for owner, facts in support.items():
        if not 2 <= len(facts) < len(conditions):
            continue
        best = {
            c: min(scores, key=lambda k: (-scores[k], k))
            for c, scores in facts.items()
        }
        partial.append(
            {
                "owner": owner,
                "ids": list(dict.fromkeys(best.values())),
                "matched": list(best),
                "missing": [c for c in conditions if c not in best],
                "score": min(facts[c][k] for c, k in best.items()),
            }
        )
    return sorted(
        partial, key=lambda b: (-len(b["matched"]), -b["score"], b["owner"])
    )
