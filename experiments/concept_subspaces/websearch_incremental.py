"""Incremental online Web Search adapter. Each task owns its journal and deltas."""

import json
import re

from .black_box_memory import BlackBoxMemory
from .incremental_index import MembershipIndex
from .lab_trace import read_json
from .overlap import canonical
from .subspace_index import digest
from .subspace_writer import BATCH
from .websearch_history import append_session, session_delta
from .websearch_memberships import label_calls
from .websearch_online import OnlineMemory as SnapshotMemory
from .websearch_online import seal
from .websearch_replay import snapshot_hash
from .websearch_semantic import SemanticReader

PROTOCOL = "online-persistent-subspaces-v2"
HYPOTHESIS = (
    "A changed owner in a previously opened document reshuffled old passages "
    "into paid indexing batches. Persist passage assignments and apply only "
    "new source text and changed record links at each commit."
)
EXPECTED = (
    "Replay identical writes. Require zero previously committed passage IDs in "
    "indexing prompts, no calls on ownership-only changes, unchanged links for "
    "unrelated passages, identical recovery, and lower recorded writer cost when "
    "v1 repeated work. Keep model, batch size, Jev and actor fixed. On the 11 "
    "development tasks separately target 7/11 finals and retain all six old "
    "passes. Report accuracy, time, known costs and unpriced calls separately."
)


def source_rows(delta):
    return {
        k: (r["docid"], r["text"])
        for k, r in delta["entries"].items()
        if r["kind"] == "source"
    }


class OnlineMemory(SnapshotMemory):
    protocol = PROTOCOL
    writer_protocol = PROTOCOL
    writer_batch_size = BATCH

    def refresh(self):
        # The source postings below replace the duplicate journal-only index.
        self.index = MembershipIndex()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.archive = {"turns": 0, "docs": {}, "entries": {}}
        self.doc_keys = {}
        self.citation_keys = {}
        self.last = None
        self.call, _ = label_calls(self.folder, self.router)
        if self.events:
            with self.path.open("rb") as journal:
                for turn in range(1, len(self.events) + 1):
                    entry = json.loads(journal.readline())
                    path = self.folder / f"online-{turn}"
                    meta = read_json(path / "commit.json")
                    # An interrupted last write can have a durable journal entry
                    # but no finished index. observe() must finish it before read.
                    if meta is None and turn == len(self.events):
                        break
                    delta = read_json(path / "delta.json")
                    if (
                        not meta
                        or not delta
                        or (
                            meta["protocol"] != self.writer_protocol
                            or meta["turns"] != turn
                            or meta["previous"] != digest(self.last)
                            or meta["journal"] != digest(entry)
                            or meta["journal_end"] != journal.tell()
                            or meta["delta"] != digest(delta)
                        )
                    ):
                        raise ValueError("Changed incremental memory checkpoint")
                    self._apply_delta(meta, delta)

    def routing_call(self):
        return self.call

    def _apply_delta(self, meta, delta):
        session = delta["session"]
        append_session(self.archive, self.doc_keys, session)
        fresh = source_rows(session)
        self.index.apply(fresh, delta["memberships"])
        for k, (doc, text) in fresh.items():
            self.citation_keys.setdefault((doc, canonical(text)), []).append(k)
        self.last = meta

    def _session(self, event, turn):
        actions = {}
        with (self.folder / "actions.jsonl").open("rb") as stream:
            stream.seek(self.last["actions_end"] if self.last else 0)
            for raw in stream:
                row = json.loads(raw)["data"]
                if row["turn"] != turn:
                    raise ValueError("Action log crossed a session boundary")
                actions[turn, row["step"]] = row
            end = stream.tell()
        state = read_json(self.folder / f"step-{turn}.json")
        return session_delta(turn, state, event, actions, self.archive["docs"]), end

    def _links(self, rows, session):
        # Join citations by exact origin, session and text. Only newly committed
        # records can add links. Revisions and withdrawals retire earlier rows.
        snapshot = self.snapshot()
        links = {
            rid: link
            for rid, link in self.index.links.items()
            if snapshot.available(snapshot.by_id[rid])
        }
        cited = {}
        for k, (doc, text) in source_rows(session).items():
            cited.setdefault((doc, canonical(text)), []).append(k)

        for row in rows:
            if row.status != "confirmed" or not snapshot.available(row):
                continue
            match = re.fullmatch(r"Document ([^:]+): (.+)", row.text, re.DOTALL)
            if match:
                lookup = match[1], canonical(match[2])
                keys = (
                    self.citation_keys.get(lookup, [])
                    if match[1] in session["reopened"]
                    else cited.get(lookup, [])
                )
                if keys:
                    links[row.id] = {
                        "keys": keys,
                        "concepts": list(row.concepts),
                        "subject": row.subject,
                    }
        return links

    def observe(self, event, *, verbatim=False):
        if event.id not in self.events and len(self.events) != self.archive["turns"]:
            raise ValueError("Finish the interrupted session before writing another")
        if event.id != f"session-{self.archive['turns'] + 1}" and (
            not self.last or event.id != f"session-{len(self.events)}"
        ):
            raise ValueError("Expected the next session")
        rows = BlackBoxMemory.observe(self, event, verbatim=verbatim)
        turns = len(self.events)
        if turns == self.archive["turns"]:
            self.committed()
            return rows
        self.directory.mkdir(exist_ok=True)
        with self.path.open("rb") as journal:
            journal.seek(self.last["journal_end"] if self.last else 0)
            entry = json.loads(journal.readline())
            end = journal.tell()
            if entry["event"]["id"] != event.id or journal.read(1):
                raise ValueError("Unexpected incremental journal boundary")
        session, actions_end = self._session(entry["event"], turns - 1)
        links = self._links(rows, session)
        aliases = [(c, a) for step, c, a in self.aliases if step == turns]
        self.router.turn = turns - 1
        patch, coverage = self.index.prepare(
            source_rows(session),
            links,
            aliases,
            self.call,
            self.progress("Indexing new passages"),
            batch_size=self.writer_batch_size,
        )
        delta = {"session": session, "memberships": patch}
        meta = {
            "protocol": self.writer_protocol,
            "turns": turns,
            "previous": digest(self.last),
            "delta": digest(delta),
            "journal": digest(entry),
            "journal_end": end,
            "actions_end": actions_end,
            "coverage": coverage,
        }
        seal(self.directory / "delta.json", delta)
        seal(self.directory / "commit.json", meta)
        self._apply_delta(meta, delta)
        self.trace.emit(
            "memory",
            "Persistent source index",
            turn=turns - 1,
            document_count=len(self.archive["docs"]),
            passages=len(self.index.text),
            **coverage,
        )
        return rows

    def committed(self):
        if (
            not self.last
            or self.last["turns"] != len(self.events)
            or self.last != read_json(self.directory / "commit.json")
            or self.path.stat().st_size != self.last["journal_end"]
        ):
            raise ValueError("Missing or different incremental memory commit")
        return self.last

    def sources(self, meta):
        if self.reader and read_json(self.directory / "archive.json") != self.archive:
            raise ValueError("Online source history changed")
        return self.archive, self.index

    def final_reader(self, query):
        if self.events:
            self.committed()
            # The existing semantic reader consumes one complete, sealed archive.
            seal(self.directory / "archive.json", self.archive)
            self.reader = SemanticReader(
                self.directory,
                query,
                self.judge,
                self.trace,
                snapshot_hash(self.archive),
            )
        return self.reader


class ConstraintMemory(OnlineMemory):
    """Same incremental writer and final recall tools, independent initial ranking."""

    protocol = "online-independent-constraints-v1"
    independent = True


class EfficientMemory(OnlineMemory):
    """Change only the initial source attribution batch. Keep v2's reader."""

    protocol = writer_protocol = "online-incremental-batch3-v1"
    writer_batch_size = 3
