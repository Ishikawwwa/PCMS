"""Build persistent PCMS from this task's own committed sessions, in order."""

from .indexed_memory import EVENT, MODE, IndexedMemory
from .lab_trace import atomic_json, read_json
from .subspace_index import SubspaceIndex, digest
from .websearch_actor import BUDGET
from .websearch_history import build_history
from .websearch_memberships import label_calls
from .websearch_overlap import checkpoints
from .websearch_persistent import import_history, ingest, project
from .websearch_replay import records, snapshot_hash
from .websearch_semantic import SemanticReader

PROTOCOL = "online-persistent-subspaces-v1"
HYPOTHESIS = (
    "The 6/11 replay shortlisted evidence before comparing requirements. "
    "It also inherited earlier choices. Start each task empty, index every "
    "opened document after each intermediate session, then use verified "
    "same-owner evidence across passages to recover missing support."
)
EXPECTED = (
    "On the same development tasks target at least 7/11 final answers, retain "
    "the six prior passes and recover at least one miss citing a passage from "
    "a verified multi-passage owner intersection delivered to the actor. Report "
    "all-question progress, strict matches, costs, unknown charges and time. "
    "The 6/11 frozen replay is a reference, not a paired memory ablation."
)


def seal(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Changed online memory checkpoint: {path.name}")
    else:
        atomic_json(path, value)


class OnlineMemory(IndexedMemory):
    """The search adapter supplies opened text. Only the source indexer assigns raw passages."""

    def __init__(self, *args, router, **kwargs):
        super().__init__(*args, **kwargs)
        self.router = router
        self.folder = self.path.parent
        self.reader = None

    @property
    def directory(self):
        return self.folder / f"online-{len(self.events)}"

    def progress(self, stage):
        def report(done, total):
            self.trace.emit(
                "retrieval",
                "Membership coverage",
                stage=stage,
                completed=done,
                total=total,
            )

        return report

    def observe(self, event, *, verbatim=False):
        result = super().observe(event, verbatim=verbatim)
        turns = len(self.events)
        if event.id != f"session-{turns}":
            raise ValueError("Expected the latest committed session")
        self.directory.mkdir(exist_ok=True)
        actions = {}
        for record in records(self.folder / "actions.jsonl"):
            data = record["data"]
            if data["turn"] < turns:
                actions[data["turn"], data["step"]] = data
        archive = build_history(self.folder, turns, actions)
        seal(self.directory / "archive.json", archive)
        journal = list(records(self.path))
        idx = import_history(journal, archive)
        # Rebuild the active links on commit. Unchanged source prompts reuse only
        # this task's identical Qwen replies, including after interrupted writes.
        self.router.turn = turns - 1
        call, _ = label_calls(self.folder, self.router)
        coverage = ingest(
            self.directory,
            idx,
            archive["entries"],
            call,
            write=True,
            progress=self.progress("Indexing opened passages"),
        )
        meta = {
            "turns": turns,
            "archive": snapshot_hash(archive),
            "journal": digest(journal),
            "index": digest(idx.export()),
            "coverage": coverage,
        }
        seal(self.directory / "commit.json", meta)
        self.trace.emit(
            "memory",
            "Persistent source index",
            turn=turns - 1,
            document_count=len(archive["docs"]),
            passages=len(idx.text),
            **coverage,
        )
        return result

    def committed(self):
        meta = read_json(self.directory / "commit.json")
        if (
            not meta
            or meta["turns"] != len(self.events)
            or meta["journal"] != digest(list(records(self.path)))
        ):
            raise ValueError("Missing or different online memory commit")
        return meta

    def final_reader(self, query):
        """Keep the same final recall tools, scoped to this task's pre-final evidence."""
        if self.events:
            self.reader = SemanticReader(
                self.directory,
                query,
                self.judge,
                self.trace,
                self.committed()["archive"],
            )
        return self.reader

    def report_route(self, groups):
        for group in groups:
            if "condition_spans" in group:
                self.trace.emit(
                    "retrieval",
                    "Verified shared wording in request",
                    turn=len(self.events),
                    spans=group["condition_spans"],
                )
            if "unresolved_route" in group:
                self.trace.emit(
                    "retrieval",
                    "Checking original request without owner links",
                    turn=len(self.events),
                    rejected=group["unresolved_route"],
                )

    protocol = PROTOCOL
    independent = False

    def sources(self, meta):
        archive = read_json(self.directory / "archive.json")
        if snapshot_hash(archive) != meta["archive"] or archive["turns"] != len(
            self.events
        ):
            raise ValueError("Online source history changed")
        idx = SubspaceIndex.load(self.directory / "indexed-sources.json", meta["index"])
        return archive, idx

    def routing_call(self):
        return label_calls(self.folder, self.router)[0]

    def recall(self, query, *, token_limit):
        if token_limit != BUDGET:
            raise ValueError("Unexpected online memory budget")
        turn = len(self.events)
        if not turn:
            self.trace.emit(
                "retrieval",
                "Packed actor context",
                mode=MODE,
                turn=0,
                token_limit=BUDGET,
                initial_ids=[],
                delivered_ids=[],
                table_anchor=False,
                context="",
                tokens=0,
            )
            return {"context": ""}
        meta = self.committed()
        archive, idx = self.sources(meta)
        self.router.turn = turn
        call = self.routing_call()
        judge = checkpoints(
            self.directory, digest([self.protocol, query, meta, BUDGET]), self.judge
        )
        if idx.text:
            result = project(
                idx,
                query,
                "",
                archive["entries"],
                call,
                judge,
                self.count_tokens,
                self.progress(
                    "Ranking passages per constraint"
                    if self.independent
                    else "Checking uncovered requirements"
                ),
                allow_unbound=True,
                independent=self.independent,
            )
            self.report_route(result["groups"])
        else:
            result = {
                "context": "",
                "tokens": 0,
                "groups": [],
                "order": [],
                "selected": [],
                "delivered": [],
                "checked": 0,
                "expanded": False,
                "discovery": {},
            }
        result["coverage"] = meta["coverage"]
        seal(self.directory / "indexed-recall.json", result)
        # A constraint's scores cannot seed the separate whole-question
        # semantic index used by the actor's subsequent recall tool.
        if self.reader and result["discovery"] and not self.independent:
            index = self.reader.index
            if index.scores and index.scores != result["discovery"]:
                raise ValueError("Different semantic scores for this task")
            index.scores.update(result["discovery"])
            index.checkpoint(index.scores)
        self.trace.emit(
            "retrieval",
            "Packed actor context",
            mode=MODE,
            turn=turn,
            token_limit=BUDGET,
            initial_ids=list(
                dict.fromkeys(k for batch in result["order"] for k in batch)
            ),
            delivered_ids=result["selected"],
            table_anchor=False,
            context=result["context"],
            tokens=result["tokens"],
            source_lines=result["context"].splitlines(),
        )
        self.trace.emit("memory", EVENT, turn=turn, **result)
        return result
