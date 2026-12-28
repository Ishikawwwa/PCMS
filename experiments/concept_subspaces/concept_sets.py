"""Source-linked set algebra over entity keys in PCMS concept subspaces."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Membership:
    concept: str
    entity: str
    record: str
    state: str = "support"

    def __post_init__(self):
        if not (self.concept and self.entity and self.record):
            raise ValueError(
                "Membership needs a concept, an entity key and a source record"
            )
        if self.state not in {"support", "lead", "contradiction"}:
            raise ValueError("Unexpected membership state")


class ConceptSets:
    """Absence is unknown. A dispute needs review before accepting or excluding."""

    def __init__(self, facts: Iterable[Membership]):
        index = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
        for item in facts:
            index[item.concept][item.entity][item.state].add(item.record)
        self.index = {
            concept: {
                entity: {state: sorted(ids) for state, ids in records.items()}
                for entity, records in entities.items()
            }
            for concept, entities in index.items()
        }

    def status(self, concept: str, entity: str) -> str:
        evidence = self.index.get(concept, {}).get(entity, {})
        if "contradiction" in evidence:
            return "disputed" if "support" in evidence else "excluded"
        if "support" in evidence:
            return "supported"
        return "lead" if "lead" in evidence else "unknown"

    def members(self, concept: str, *, possible=False) -> set[str]:
        states = {"supported", "lead", "disputed"} if possible else {"supported"}
        return {
            key
            for key in self.index.get(concept, {})
            if self.status(concept, key) in states
        }

    def union(self, *concepts: str, possible=False) -> set[str]:
        return set().union(*(self.members(c, possible=possible) for c in concepts))

    def intersection(self, *concepts: str) -> set[str]:
        return (
            set.intersection(*(self.members(c) for c in concepts))
            if concepts
            else set()
        )

    def difference(self, left: str, *right: str) -> set[str]:
        return self.members(left) - self.union(*right)

    def exclusions(self, *concepts: str) -> set[str]:
        return {
            e
            for c in concepts
            for e in self.index.get(c, {})
            if self.status(c, e) == "excluded"
        }

    def evaluate(self, concepts: Iterable[str]) -> dict:
        """Return a JSON-safe, deterministic audit of the conjunction and its gaps."""
        keys = tuple(dict.fromkeys(concepts))
        pool = self.union(*keys, possible=True)
        excluded = self.exclusions(*keys)
        active = pool - excluded
        covered = {c: self.members(c) for c in keys}
        return {
            "memberships": {c: self.index.get(c, {}) for c in keys},
            "union": sorted(pool),
            "intersection": sorted(self.intersection(*keys)),
            "excluded": sorted(excluded),
            "remaining": sorted(active),
            "difference": {c: sorted(active - covered[c]) for c in keys},
            "states": {
                e: {c: self.status(c, e) for c in keys} for e in sorted(pool | excluded)
            },
        }
