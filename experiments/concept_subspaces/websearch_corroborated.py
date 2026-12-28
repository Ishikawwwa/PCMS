"""Use the independent reader's own sources, candidates, and Jev judgments."""

from .corroborated_answers import compare
from .websearch_independent import IndependentReader


class CorroboratedReader(IndependentReader):
    def refine(self, request, candidates, grades, origins, winner, reason):
        decision = compare(candidates, grades, winner)
        self.trace.emit("memory", "Two-source comparison", turn=self.turn, **decision)
        if decision["changed"]:
            return decision["winner"], "Two sources and more identifying clues"
        return winner, reason
