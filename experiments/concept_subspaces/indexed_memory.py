"""Opt-in online PCMS reader using the same index as frozen evidence replays."""

import json

from .black_box_memory import JEV_READ_MODES as BASE_JEV
from .black_box_memory import READ_MODES as BASE_MODES
from .black_box_memory import BlackBoxMemory
from .indexed_recall import pack, retrieve, route
from .subspace_index import SubspaceIndex

MODE = "jev-indexed"
JEV_READ_MODES = (*BASE_JEV, MODE)
READ_MODES = (*BASE_MODES, MODE)
EVENT = "PCMS indexed intersections"


class IndexedMemory(BlackBoxMemory):
    """The journal is authoritative. Rebuild stale postings without any new model calls."""

    def __init__(
        self, path, complete, count_tokens, trace=None, *, read_mode=MODE, judge
    ):
        if read_mode != MODE:
            raise ValueError("Expected indexed memory")
        super().__init__(
            path, complete, count_tokens, trace, read_mode="jev-gap-fill", judge=judge
        )
        self.read_mode = MODE
        self.index_file = path.with_suffix(".subspaces.json")
        self.index = None
        self.refresh()

    def refresh(self):
        self.index = SubspaceIndex.from_snapshot(self.snapshot(), self.aliases)
        if self.events:
            self.index.save(self.index_file)

    def observe(self, event, *, verbatim=False):
        result = super().observe(event, verbatim=verbatim)
        self.refresh()
        return result

    def recall(self, query, *, token_limit, through=None):
        idx = (
            self.index
            if through is None
            else SubspaceIndex.from_snapshot(self.snapshot(through), self.aliases)
        )
        if not idx.text:
            return {
                "initial_ids": [],
                "delivered_ids": [],
                "table_anchor": False,
                "context": "",
                "tokens": 0,
            }

        def call(prompt, instruction, *, response_schema):
            return json.dumps(
                self.complete(
                    "index-route", instruction, json.loads(prompt), response_schema
                )
            )

        groups = route(query, idx, call)
        view = retrieve(idx, query, groups, self.judge)
        rows = self.snapshot(through).by_id

        def render(k):
            subject = rows[k].subject
            prefix = f"{subject}: " if subject else ""
            return f"[confirmed] {prefix}{idx.text[k]} (evidence: {k})"

        result = pack(view, render, self.count_tokens, token_limit)
        read = {
            "initial_ids": list(
                dict.fromkeys(k for batch in result["order"] for k in batch)
            ),
            "delivered_ids": result["selected"],
            "table_anchor": False,
            "context": result["context"],
            "tokens": result["tokens"],
            "source_lines": [render(k) for k in result["selected"]],
        }
        if self.trace:
            self.trace.emit(
                "retrieval",
                "Packed actor context",
                mode=MODE,
                token_limit=token_limit,
                **read,
            )
            self.trace.emit("memory", EVENT, **result)
        return read
