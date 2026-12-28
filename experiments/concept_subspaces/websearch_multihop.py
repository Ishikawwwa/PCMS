"""Use the baseline actor and progress-aware reader with two-hop retrieval."""

from .multihop import MultiHopArchive
from .websearch_progress import ProgressReader

PROTOCOL = "historical-multihop-v1"
HYPOTHESIS = (
    "Direct retrieval overlooked intermediate subjects in earlier documents. "
    "Follow shared concepts from retrieved passages into other archived sources "
    "and rank each pair with Jev against the original request. Check that the "
    "linked passage reaches the actor before a recovered answer."
)
EXPECTED = (
    "Same 11 development finals and frozen evidence as progress-aware recall. "
    "Retain all five passes and recover at least two for >=7/11 (target 7-8). "
    "For at least two recoveries verify both ends of a selected path in an actor "
    "prompt, including a passage absent from the direct hits for that read. "
    "Keep 30 actions, five pins and three historical source slots. Recorded final "
    "cost growth below 15% including Jev and embeddings, excluding setup. "
    "Unpriced requests leave total cost compliance uncertain."
)


class MultiHopReader(ProgressReader):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.index = MultiHopArchive(self.index)
