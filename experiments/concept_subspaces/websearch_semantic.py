"""Replay a frozen history with an independent, task-local Jev discovery pass."""

from .lab_trace import atomic_json, read_json
from .semantic_discovery import connect, scan, sources
from .websearch_progress import ProgressReader
from .websearch_replay import snapshot_hash

PROTOCOL = "historical-semantic-jev-v1"
HYPOTHESIS = (
    "Word overlap hid relevant relationships before Jev could assess them. Score "
    "all archived source passages for intermediate relevance and let Jev judge "
    "connections between the observations. Inspect the complete scan, the pair "
    "scores and both verbatim passages in the next actor prompt."
)
EXPECTED = (
    "On the same 11 development finals retain all five progress-aware passes and "
    "recover at least two for >=7/11 (target 7-8). Require full source coverage "
    "on each archive read and a visible Jev pair on two recovered tasks. Compare "
    "to the word-based replay separately. Keep 30 actions, five pins and three "
    "historical source slots. Aim for <15% recorded final cost growth over the "
    "progress-aware control, including Jev and embeddings, excluding setup. "
    "Unpriced requests leave total cost compliance uncertain."
)


class SemanticIndex:
    def __init__(self, base, path, archive_hash, query, trace):
        self.base = base
        self.entries = base.entries
        self.rows = sources(self.entries)
        self.path = path
        self.trace = trace
        self.query = query
        self.identity = snapshot_hash([PROTOCOL, archive_hash, query])
        saved = read_json(path, {"identity": self.identity, "scores": {}})
        self.scores = saved["scores"]
        if (
            saved["identity"] != self.identity
            or not self.scores.keys() <= self.rows.keys()
            or any(
                type(x) not in (int, float) or not 0 <= x <= 1
                for x in self.scores.values()
            )
        ):
            raise ValueError("Invalid semantic discovery checkpoint")

    def checkpoint(self, scores):
        atomic_json(self.path, {"identity": self.identity, "scores": scores})
        self.trace.emit(
            "retrieval",
            "Jev archive coverage",
            scored=len(scores),
            total=len(self.rows),
        )

    def recall(self, goal, focus, judge):
        if goal != self.query:
            raise ValueError("Semantic index belongs to another request")
        # Discovery runs independently, including for queries with zero direct hits.
        if len(self.scores) != len(self.rows):
            scan(goal, self.rows, judge, self.scores, self.checkpoint)
        direct = self.base.recall(goal, focus, judge)
        return connect(goal, focus, self.rows, self.scores, direct, judge)


class SemanticReader(ProgressReader):
    def __init__(self, folder, query, judge, trace, expected):
        super().__init__(folder, query, judge, trace, expected)
        self.index = SemanticIndex(
            self.index, folder / "semantic-index.json", expected, query, trace
        )
