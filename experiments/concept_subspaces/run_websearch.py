"""Run the frozen PCMS reader on MemoryArena's full Progressive Search release."""

import argparse
import json
import math
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import yaml
from filelock import FileLock
from tokenizers import Tokenizer

from constraint_memory.config import verify_tokenizer
from constraint_memory.polza import ChatRefused, EmbeddingRefused
from constraint_memory.secrets import load_env, redact

from .black_box_memory import BlackBoxMemory
from .jev import JevRelevance
from .lab_trace import LabPolzaClient, LabStopped, LabTrace, atomic_json, read_json
from .run_live import ROOT, polza_json
from .run_mage_travel import MAGE_COMMIT, MagePolza
from .websearch_actor import BUDGET, MAX_STEPS, question, score
from .websearch_env import (
    DATA_SHA,
    ENV_SHA,
    INDEX,
    MODEL,
    STAGE,
    WORKER,
    build_env,
    load_source,
)

HYPOTHESIS = (
    "The first Web Search actor timed out on 28 of 42 scored questions. It repeated searches "
    "and copied quotations incorrectly while the action history grew. Restrict generation "
    "to fresh searches, unread sources and evidence-linked answers, compress history and "
    "switch strategies on stalls. Keep PCMS, model route, corpus, scorer and step limit fixed."
)
EXPECTED = (
    "On the same 42 scored questions, target under 10% rejected actions, fewer than "
    "28 timeouts, more than 8 correct and lower recorded actor cost. Inspect whether "
    "the third consecutive search is masked when unread sources exist and compare late "
    "prompt sizes. Report previously attempted tasks separately as development exposure. "
    "Exceed MAGE's published 56.56% final success and 37.90% progress: at least "
    "126/221 finals and 623/1641 questions, with fewer than 1.727M recorded tokens per task. "
    "Measure final reads delivering prior source passages, citation reuse, cost and elapsed time. "
    "Evidence use alone does not establish a causal memory gain."
)
AUDIT = (
    "Official MAGE scorer primary. Report normalized exact alternative matches separately. "
    "Prepare evidence packets for blinded review of final answers without scores, reference "
    "answers or system identifiers. Review against document evidence before unblinding, "
    "record supported, contradicted or insufficient evidence. No score-driven retries or exclusions."
)


def dataset():
    raw = (STAGE / "data.jsonl").read_bytes()
    if sha256(raw).hexdigest() != DATA_SHA:
        raise ValueError("Unexpected MemoryArena search data")
    rows = list(map(json.loads, raw.splitlines()))
    if (
        len(rows) != 221
        or len({r["id"] for r in rows}) != 221
        or sum(len(r["questions"]) for r in rows) != 1641
        or any(
            not r["questions"] or len(r["questions"]) != len(r["answers"]) for r in rows
        )
    ):
        raise ValueError("Incomplete search release")
    return rows


def metrics(tasks):
    finished = [t for t in tasks if len(t["scores"]) == t["count"]]
    return {
        "tasks": len(finished),
        "success": sum(t["scores"][-1] for t in finished),
        "strict": sum(t["strict"][-1] for t in finished),
        "questions": sum(len(t["scores"]) for t in tasks),
        "correct": sum(sum(t["scores"]) for t in tasks),
        "timeouts": sum(t["timeouts"] for t in tasks),
        "actions": sum(t.get("actions", 0) for t in tasks),
        "rejected": sum(t.get("rejected", 0) for t in tasks),
        "prior_passages": sum(t.get("passages", 0) for t in finished),
        "reused": sum(t.get("reuse", 0) for t in finished),
    }


def client_for(cfg, trace, folder):
    s = cfg["agent"]
    client_class = LabPolzaClient
    if hasattr(getattr(trace, "monitor", None), "idle_connections"):
        from .websearch_candidates import ReplayClient

        client_class = ReplayClient
    return client_class(
        trace=trace,
        model=s["model"],
        base_url=s["base_url"],
        provider=s["routing"],
        seed=cfg["experiment"]["seed"],
        temperature=s["temperature"],
        max_tokens=2048,
        extraction_max_tokens=2048,
        stream=True,
        retries=2,
        transient_retries=3,
        persistent_backoff=True,
        connect_timeout=8 if client_class is not LabPolzaClient and not getattr(trace.monitor, "independent_answers", False) else 40,
        extraction_reasoning={"enabled": False},
        timeout=180,
        max_total_tokens=math.inf,
        max_cost_rub=None,
        usage_path=folder / "usage.jsonl",
    )


class Monitor:
    def __init__(self, out, control):
        self.out, self.control = out, control
        self.lock = threading.RLock()
        self.timeline = LabTrace(out, control)
        self.timeline.resume()
        self.cancel = threading.Event()
        self.active, self.waiting = {}, set()
        self.tasks = {}
        self.blocked = {}
        self.phase = "Preparing search environment"
        self.total = {"tokens": 0, "known_rub": 0, "unpriced": 0, "requests": 0}
        self.last = time.monotonic()
        old = read_json(out / "progress.json", {})
        self.elapsed = old.get("elapsed", 0)
        # Preserve the last visible counts until the saved answers are revalidated.
        self.tasks = {t["id"]: t for t in old.get("taskRows", [])}
        self.blocked = {t["id"]: t for t in old.get("blocked", [])}
        for file in out.glob("*/usage.jsonl"):
            with file.open(encoding="utf-8") as lines:
                for line in lines:
                    if line.endswith("\n"):
                        self.usage(json.loads(line))

    def usage(self, row):
        self.total["requests"] += 1
        self.total["tokens"] += row.get("total_tokens") or 0
        self.total["known_rub"] += row.get("cost_rub") or 0
        self.total["unpriced"] += int(row.get("cost_rub") is None)

    def publish(self):
        with self.lock:
            now = time.monotonic()
            paused = bool(self.active) and self.waiting == set(self.active)
            if not paused and self.phase == "Evaluating":
                self.elapsed += now - self.last
            self.last = now
            tasks = list(self.tasks.values())
            report = dict(
                phase=self.phase,
                workers=list(self.active.values()),
                taskRows=tasks,
                blocked=list(self.blocked.values()),
                elapsed=self.elapsed,
                **metrics(tasks),
                **self.total,
            )
            if self.phase == "Downloading search indexes":
                files = json.loads(INDEX.read_text())
                report["bytes_total"] = sum(row[2] for row in files)
                report["bytes_done"] = sum(
                    min(
                        size,
                        sum(
                            p.stat().st_size
                            for p in (STAGE / name).parent.glob(Path(name).name + "*")
                            if not p.name.endswith(".assembling")
                        ),
                    )
                    for name, _, size, _ in files
                )
            atomic_json(self.out / "progress.json", report)
            return report

    def before(self, worker, operation):
        while True:
            if self.cancel.is_set():
                raise LabStopped("Worker interrupted")
            with self.lock:
                command = read_json(self.control, {"mode": "pause", "revision": 0})
                if command["mode"] in ("stop", "terminate"):
                    raise LabStopped(operation)
                if command["mode"] == "run":
                    self.waiting.discard(worker)
                    status = "running"
                else:
                    self.waiting.add(worker)
                    status = (
                        "paused"
                        if self.waiting == set(self.active)
                        else "pause_requested"
                    )
                marker = self.timeline.state_path
                old = read_json(marker, {})
                if (old.get("status"), old.get("revision")) != (
                    status,
                    command["revision"],
                ):
                    seq = self.timeline.emit("control", status, operation=operation)
                    self.timeline._status(status, operation, seq, command["revision"])
                    self.publish()
                if status == "running":
                    return
            time.sleep(0.25)


class SearchTrace:
    def __init__(self, monitor, worker, folder):
        self.monitor, self.worker, self.control = monitor, worker, monitor.control
        self.local = LabTrace(folder)
        self.local.resume()
        self.actions = None

    def capture_actions(self, folder):
        self.actions = LabTrace(folder)
        self.actions.timeline = folder / "actions.jsonl"
        self.actions.resume()

    def before(self, operation, **kwargs):
        self.monitor.before(self.worker, operation)

    def emit(self, kind, title, **data):
        if self.actions is not None:
            if title == "Search action":
                self.actions.emit(kind, title, **data)
            if title in {"Historical evidence retrieved", "Recall progress"}:
                data["turn"] = self.monitor.active[self.worker]["turn"]
        if kind in {"evidence", "retrieval", "memory", "error"} or title in {
            "Search question started",
            "Question scored",
        }:
            self.local.emit(kind, title, **data)
        m = self.monitor
        with m.lock:
            seq = m.timeline.emit(kind, title, search_task=self.worker, **data)
            if kind == "usage":
                m.usage(data)
                m.publish()
            elif title in {"Membership coverage", "Independent review progress"}:
                m.active[self.worker]["operation"] = (
                    f"{data['stage']} {data['completed']}/{data['total']}"
                )
                m.publish()
            elif title == "Jev archive coverage":
                m.active[self.worker]["operation"] = (
                    f"Jev discovery {data['scored']}/{data['total']}"
                    if data["scored"] < data["total"]
                    else "Scoring semantic links"
                )
                m.publish()
            elif kind == "error":
                m.active[self.worker]["operation"] = title
                m.publish()
            return seq


def summarize(row, results):
    last = results[-1] if results else {}
    return {
        "id": row["id"],
        "count": len(row["questions"]),
        "scores": [int(r["passed"]) for r in results],
        "strict": [int(r["exact"]) for r in results],
        "timeouts": sum(not r["answer"] for r in results),
        "actions": sum(r.get("steps", 0) for r in results),
        "rejected": sum(r.get("rejected", 0) for r in results),
        "passages": last.get("passages", 0),
        "reuse": last.get("reuse", 0),
    }


def blocked_search(folder, row, turn, *, chat=False):
    """Bind the hold to the interrupted checkpoint, never to a synthetic score."""
    if not 0 <= turn < len(row["questions"]):
        raise ValueError("Invalid blocked question")
    path = folder / f"step-{turn}.json"
    saved = read_json(path)
    if chat:
        # A memory read can precede the first step file. A write can follow
        # the last action. Neither should consume another actor step.
        journal = folder / "pcms_memory.jsonl"
        count = len(saved["history"]) if saved else 0
        finished = saved and (saved.get("answer") or count >= MAX_STEPS)
        # A refusal during a pending review must hold the checkpoint as-is.
        # There is no committed action or score yet. Other workers can continue.
        if saved and saved.get("pending") is not None and not (
            turn == len(row["questions"]) - 1
            and not finished
            and isinstance(saved["pending"], dict)
            and "review_input" in saved["pending"]
        ):
            raise ValueError("Unexpected pending action for chat refusal")
        return {
            "id": row["id"],
            "turn": turn,
            "step": count if finished else count + 1,
            "remaining": len(row["questions"]) - turn,
            "endpoint": "chat",
            "reason": "Chat content restriction (HTTP 403)",
            "checkpoint_sha256": sha256(path.read_bytes()).hexdigest()
            if saved
            else None,
            "journal_sha256": sha256(journal.read_bytes()).hexdigest()
            if journal.exists()
            else None,
        }
    if not saved or (saved.get("pending") or {}).get("action") != "search":
        raise ValueError("Missing pending search for provider refusal")
    return {
        "id": row["id"],
        "turn": turn,
        "step": len(saved["history"]) + 1,
        "remaining": len(row["questions"]) - turn,
        "reason": "Embedding content restriction (HTTP 403)",
        "checkpoint_sha256": sha256(path.read_bytes()).hexdigest(),
    }


def enqueue(row, folder, results, monitor, queue):
    marker = read_json(folder / "blocked.json")
    if marker is not None:
        if marker != blocked_search(
            folder, row, len(results), chat=marker.get("endpoint") == "chat"
        ):
            raise ValueError("Blocked task checkpoint changed")
        monitor.blocked[row["id"]] = marker
    elif len(results) < len(row["questions"]):
        queue.append(row)
    if results:
        monitor.tasks[row["id"]] = summarize(row, results)


def run_task(
    row,
    monitor,
    cfg,
    mod,
    env,
    tokenizer,
    *,
    candidate_check=False,
    competing=False,
    archive_hash=None,
    progress_aware=False,
    contradiction_review=False,
    epistemic=False,
    independent_clues=False,
    candidate_memory=False,
    multihop=False,
    semantic=False,
    linked_recall=False,
    concept_sets=False,
    relational_sets=False,
    overlap=False,
    memberships_first=False,
    entity_subspaces=False,
    persistent_subspaces=False,
    legacy_online=False,
    constraint_retrieval=False,
    efficient_indexing=False,
    matrix=False,
    evidence_challenge=False,
    independent_answers=False,
    entity_discovery=False,
    role_interpretations=False,
    adaptive_intersections=False,
    independent_entities=False,
    corroborated_answers=False,
    constraint_pairs=False,
    supported_constraints=False,
    linked_fields=False,
    constraint_leads=False,
    lead_coverage=False,
    search_stability=False,
    rival_followup=False,
    cited_candidates=False,
    constraint_evidence=False,
    preview_intersection=False,
    question_first=False,
    eligible_rival=False,
):
    if efficient_indexing and (
        not persistent_subspaces or legacy_online or constraint_retrieval or row.get("snapshot")
    ):
        raise ValueError("Efficient indexing requires the incremental v2 reader")
    key = row["id"]
    folder = monitor.out / f"task-{key}"
    folder.mkdir(exist_ok=True)
    file = folder / "results.json"
    results = read_json(file, [])
    with monitor.lock:
        monitor.active[key] = {
            "id": key,
            "count": len(row["questions"]),
            "operation": "Starting",
            "turn": len(results),
            "step": 0,
        }
        monitor.publish()
    trace = SearchTrace(monitor, key, folder)

    def progress(turn, step, operation):
        with monitor.lock:
            monitor.active[key].update(turn=turn, step=step, operation=operation)
            monitor.publish()

    try:
        with client_for(cfg, trace, folder) as client:
            WORKER.client = client
            actor = MagePolza(
                client, folder, f"search-{key}", False, action_max_tokens=768
            )
            snapshot = row.get("snapshot")
            if snapshot:
                from .websearch_replay import FrozenMemory, snapshot_hash

                if preview_intersection:
                    trace.capture_actions(folder)
                memory = FrozenMemory(snapshot["query"], snapshot["context"])
                trace.emit(
                    "retrieval",
                    "Frozen final context",
                    turn=0,
                    snapshot_sha256=snapshot_hash(snapshot),
                    **snapshot,
                )
            else:
                from .indexed_memory import MODE

                memory_type = BlackBoxMemory
                memory_options = {}
                if persistent_subspaces:
                    if efficient_indexing:
                        from .websearch_incremental import (
                            EfficientMemory as OnlineMemory,
                        )
                    elif constraint_retrieval:
                        from .websearch_incremental import (
                            ConstraintMemory as OnlineMemory,
                        )
                    elif legacy_online:
                        from .websearch_online import OnlineMemory
                    else:
                        from .websearch_incremental import OnlineMemory

                    trace.capture_actions(folder)
                    directory = folder / "memory-router"
                    directory.mkdir(exist_ok=True)
                    memory_type = OnlineMemory
                    memory_options["router"] = MagePolza(
                        client, directory, f"search-{key}", False, action_max_tokens=768
                    )
                memory = memory_type(
                    folder / "pcms_memory.jsonl",
                    lambda op, sys, data, schema: polza_json(
                        client, folder, f"search-{key}", op, sys, data, schema
                    ),
                    lambda s: len(tokenizer.encode(s, add_special_tokens=False).ids),
                    trace,
                    read_mode=MODE if persistent_subspaces else "jev-gap-fill",
                    judge=JevRelevance(client, trace, cache=True),
                    **memory_options,
                )
            for turn in range(len(results), len(row["questions"])):
                trace.before("Begin question")
                q = row["questions"][turn]
                final = turn == len(row["questions"]) - 1
                if competing:
                    from .websearch_candidates import replay

                    if not snapshot or not final or turn:
                        raise ValueError(
                            "Competing discovery requires one frozen final"
                        )
                    client.set_scope(f"search-{key}", 0)
                    state = replay(
                        env,
                        actor,
                        memory,
                        trace,
                        folder,
                        q,
                        progress,
                        JevRelevance(client, trace, cache=True),
                    )
                else:
                    reader = None
                    if persistent_subspaces and not snapshot and final:
                        reader = memory.final_reader(q)
                    if matrix and final:
                        from .websearch_matrix import MatrixReader
                        from .websearch_replay import snapshot_hash

                        reader_type = MatrixReader
                        if preview_intersection:
                            from .websearch_preview_intersection import (
                                PreviewIntersectionReader,
                            )

                            reader_type = PreviewIntersectionReader
                        elif constraint_evidence:
                            from .websearch_constraint_evidence import ConstraintEvidenceReader

                            reader_type = ConstraintEvidenceReader
                        elif rival_followup:
                            from .websearch_rival import CitedRivalReader, RivalReader

                            reader_type = CitedRivalReader if cited_candidates else RivalReader
                        elif search_stability:
                            from .websearch_stability import StabilityReader

                            reader_type = StabilityReader
                        elif lead_coverage:
                            from .websearch_constraint_leads import CoverageReader

                            reader_type = CoverageReader
                        elif constraint_leads:
                            from .websearch_constraint_leads import ConstraintLeadReader

                            reader_type = ConstraintLeadReader
                        elif linked_fields:
                            from .websearch_linked_fields import LinkedFieldsReader

                            reader_type = LinkedFieldsReader
                        elif supported_constraints:
                            from .websearch_supported_constraints import SupportedConstraintsReader

                            reader_type = SupportedConstraintsReader
                        elif constraint_pairs:
                            from .websearch_constraint_pairs import PairSearchReader

                            reader_type = PairSearchReader
                        elif corroborated_answers:
                            from .websearch_corroborated import CorroboratedReader

                            reader_type = CorroboratedReader
                        elif independent_entities:
                            from .websearch_independent_entities import (
                                IndependentEntityReader,
                            )

                            reader_type = IndependentEntityReader
                        elif adaptive_intersections:
                            from .websearch_adaptive import AdaptiveReader

                            reader_type = AdaptiveReader
                        elif role_interpretations:
                            from .websearch_roles import RoleReader

                            reader_type = RoleReader
                        elif entity_discovery:
                            from .websearch_discovery import DiscoveryReader

                            reader_type = DiscoveryReader
                        elif independent_answers:
                            from .websearch_independent import IndependentReader

                            reader_type = IndependentReader
                        elif evidence_challenge:
                            from .websearch_challenge import ChallengeReader

                            reader_type = ChallengeReader

                        client.set_scope(f"search-{key}", turn)
                        directory = folder if snapshot else memory.directory
                        analysis = folder / "matrix-review"
                        analysis.mkdir(exist_ok=True)
                        reader = reader_type(
                            directory, q,
                            JevRelevance(client, trace, cache=True) if snapshot else memory.judge,
                            trace, archive_hash or snapshot_hash(memory.archive),
                            MagePolza(client, analysis, f"search-{key}", False, action_max_tokens=768),
                            turn,
                        )
                        if eligible_rival:
                            reader.eligible_rival = True
                        if snapshot:
                            reader.seed(read_json(folder / "indexed-recall.json")["discovery"])
                        else:
                            memory.reader = reader
                    elif archive_hash:
                        from .websearch_history import HistoryReader

                        reader_class = HistoryReader
                        if progress_aware:
                            from .websearch_progress import ProgressReader

                            reader_class = ProgressReader
                        if multihop:
                            from .websearch_multihop import MultiHopReader

                            reader_class = MultiHopReader
                        if semantic:
                            from .websearch_semantic import SemanticReader

                            reader_class = SemanticReader
                        if linked_recall:
                            from .websearch_linked import LinkedReader

                            reader_class = LinkedReader
                        if concept_sets:
                            from .websearch_sets import SetReader

                            reader_class = SetReader
                        if relational_sets:
                            from .websearch_relations import RelationalReader

                            reader_class = RelationalReader
                        if overlap:
                            from .websearch_overlap import OverlapReader

                            reader_class = OverlapReader
                        if memberships_first:
                            from .websearch_memberships import MembershipReader

                            reader_class = MembershipReader
                        if entity_subspaces:
                            from .websearch_memberships import EntityReader

                            reader_class = EntityReader
                        if persistent_subspaces:
                            from .websearch_persistent import PersistentReader

                            reader_class = PersistentReader
                        if candidate_memory:
                            from .websearch_working import WorkingReader

                            reader_class = WorkingReader
                        if epistemic:
                            from .websearch_epistemic import EpistemicReader

                            reader_class = EpistemicReader
                        if independent_clues:
                            from .websearch_clues import ClueReader

                            reader_class = ClueReader
                        if contradiction_review:
                            from .websearch_review import ReviewReader

                            reader_class = ReviewReader

                        client.set_scope(f"search-{key}", turn)
                        reader = reader_class(
                            folder,
                            q,
                            JevRelevance(client, trace, cache=True),
                            trace,
                            archive_hash,
                        )
                        if (
                            linked_recall
                            or concept_sets
                            or overlap
                            or persistent_subspaces
                        ):
                            directory = folder / "memory-router"
                            directory.mkdir(exist_ok=True)
                            router = MagePolza(
                                client,
                                directory,
                                f"search-{key}",
                                False,
                                action_max_tokens=768,
                            )
                            options = {}
                            if relational_sets:
                                path_dir = folder / "relation-router"
                                path_dir.mkdir(exist_ok=True)
                                options["relation_router"] = MagePolza(
                                    client,
                                    path_dir,
                                    f"search-{key}",
                                    False,
                                    action_max_tokens=768,
                                )
                            memory = FrozenMemory(
                                q,
                                reader.project(
                                    snapshot["context"],
                                    router,
                                    lambda s: len(
                                        tokenizer.encode(
                                            s, add_special_tokens=False
                                        ).ids
                                    ),
                                    **options,
                                ),
                            )
                        if independent_clues:
                            directory = folder / "planner"
                            directory.mkdir(exist_ok=True)
                            reader.planner = MagePolza(
                                client,
                                directory,
                                f"search-{key}",
                                False,
                                action_max_tokens=768,
                            )
                        if contradiction_review:
                            directory = folder / "reviews"
                            directory.mkdir(exist_ok=True)
                            reader.reviewer = MagePolza(
                                client,
                                directory,
                                f"search-{key}",
                                False,
                                action_max_tokens=768,
                            )
                    state = question(
                        env,
                        actor,
                        memory,
                        trace,
                        folder,
                        row["questions"][-1],
                        q,
                        turn,
                        final,
                        progress,
                        candidate_check=candidate_check,
                        constraint_ledger=bool(snapshot) and not archive_hash,
                        history_reader=reader,
                        question_first=question_first,
                    )
                trace.before("Score saved response")
                if final:
                    packet = {
                        "question": q,
                        "answer": state["answer"],
                        "citations": state["citations"],
                        "documents": {
                            c["docid"]: state["docs"][c["docid"]]
                            for c in state["citations"]
                        },
                    }
                    atomic_json(folder / "review.json", packet)
                result = score(mod, state, row["answers"][turn])
                result.update(
                    turn=turn,
                    rejected=sum(bool(h["error"]) for h in state["history"]),
                    passages=int(
                        "Document " in state["prior"]
                        or (persistent_subspaces and "[source " in state["prior"])
                    ),
                    reuse=int(
                        bool(state.get("historical_citations"))
                        or any(
                            f"Document {c['docid']}:" in state["prior"]
                            or (
                                persistent_subspaces
                                and f"[source {c['docid']}:" in state["prior"]
                            )
                            for c in state["citations"]
                        )
                    ),
                )
                results.append(result)
                atomic_json(file, results)
                trace.emit("score", "Question scored", final=final, **result)
                with monitor.lock:
                    monitor.tasks[key] = summarize(row, results)
                    monitor.publish()
    except Exception as exc:
        if (
            isinstance(exc, (EmbeddingRefused, ChatRefused))
            and exc.reason == "content restriction"
        ):
            marker = blocked_search(
                folder, row, len(results), chat=isinstance(exc, ChatRefused)
            )
            atomic_json(folder / "blocked.json", marker)
            with monitor.lock:
                monitor.blocked[key] = marker
                trace.emit(
                    "error", "Task blocked by provider, checkpoint retained", **marker
                )
            return
        if not isinstance(exc, LabStopped):
            monitor.cancel.set()
            trace.emit("error", "Search task interrupted", error=redact(str(exc)))
        raise
    finally:
        with monitor.lock:
            monitor.active.pop(key, None)
            monitor.waiting.discard(key)
            monitor.publish()


def cohort(rows, ids):
    if ids is None:
        return rows
    by_id = {row["id"]: row for row in rows}
    if (
        not ids
        or any(type(i) is not int or i not in by_id for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Expected distinct task IDs from the release")
    return [by_id[i] for i in ids]


def run(
    out,
    control,
    workers,
    *,
    task_ids=None,
    candidate_check=False,
    replay_from=None,
    competing=False,
    historical=False,
    progress_from=None,
    contradiction_review=False,
    epistemic=False,
    independent_clues=False,
    candidate_memory=False,
    multihop=False,
    semantic=False,
    linked_recall=False,
    concept_sets=False,
    relational_sets=False,
    overlap=False,
    memberships_first=False,
    entity_subspaces=False,
    persistent_subspaces=False,
    constraint_retrieval=False,
    efficient_indexing=False,
    matrix_trial=None,
):
    out.mkdir(exist_ok=True, parents=True)
    load_env(ROOT / ".env")
    cfg = yaml.safe_load((ROOT / "configs/travel.yaml").read_text())
    old = read_json(out / "manifest.json", {})
    if matrix_trial:
        if replay_from or progress_from or not (persistent_subspaces and candidate_check):
            raise ValueError("The matrix trial requires the dedicated v2 protocol")
    else:
        replay_from = replay_from or old.get("replay_from")
    progress_from = progress_from or old.get("progress_from")
    epistemic = epistemic or old.get("epistemic", False)
    independent_clues = independent_clues or old.get("independent_clues", False)
    candidate_memory = candidate_memory or old.get("candidate_memory", False)
    multihop = multihop or old.get("multihop", False)
    linked_recall = linked_recall or old.get("linked_recall", False)
    relational_sets = relational_sets or old.get("relational_sets", False)
    concept_sets = relational_sets or concept_sets or old.get("concept_sets", False)
    entity_subspaces = entity_subspaces or old.get("entity_subspaces", False)
    memberships_first = (
        entity_subspaces or memberships_first or old.get("memberships_first", False)
    )
    overlap = memberships_first or overlap or old.get("overlap", False)
    if overlap and (linked_recall or concept_sets):
        raise ValueError("Select only one initial projection")
    semantic = (
        semantic
        or overlap
        or linked_recall
        or concept_sets
        or old.get("semantic", False)
    )
    persistent_subspaces = persistent_subspaces or old.get(
        "persistent_subspaces", False
    )
    constraint_retrieval = constraint_retrieval or old.get("constraint_retrieval", False)
    efficient_indexing = efficient_indexing or old.get("efficient_indexing", False)
    if efficient_indexing and (
        not persistent_subspaces or constraint_retrieval or progress_from or replay_from
        or old.get("actor_protocol") == "online-persistent-subspaces-v1"
    ):
        raise ValueError("Efficient indexing requires the incremental v2 reader")
    if constraint_retrieval and (not persistent_subspaces or progress_from or replay_from):
        raise ValueError("Independent ranking requires online persistent subspaces")
    if persistent_subspaces:
        if any(
            (
                linked_recall,
                concept_sets,
                overlap,
                multihop,
                independent_clues,
                candidate_memory,
                epistemic,
                contradiction_review,
                old.get("contradiction_review"),
            )
        ):
            raise ValueError("Choose only the persistent projection")
        if not progress_from and (semantic or replay_from or historical or competing):
            raise ValueError(
                "Use a fresh session or an overlap replay for persistent subspaces"
            )
        semantic = bool(progress_from)
    if semantic and not progress_from:
        raise ValueError("Semantic discovery requires a frozen progress-aware control")
    if multihop and not progress_from:
        raise ValueError("Multi-hop retrieval requires a frozen progress-aware control")
    if candidate_memory and not progress_from:
        raise ValueError("Candidate memory needs a frozen progress-aware control")
    if independent_clues and not progress_from:
        raise ValueError("Independent clues require a frozen progress-aware control")
    if epistemic and not progress_from:
        raise ValueError("Epistemic memory requires a frozen progress-aware control")
    contradiction_review = contradiction_review or old.get(
        "contradiction_review", False
    )
    if contradiction_review and not progress_from:
        raise ValueError("Contradiction review requires the progress-aware control")
    if progress_from:
        if Path(progress_from).name != progress_from or not progress_from.startswith(
            "concept-subspaces-lab-websearch-"
        ):
            raise ValueError("Invalid history run name")
        history_control = out.parent / progress_from
        replay_from = replay_from or read_json(
            history_control / "manifest.json", {}
        ).get("replay_from")
        historical = True
    competing = competing or old.get("actor_protocol") == "competing-candidates-v1"
    historical = historical or old.get("actor_protocol") == "historical-evidence-v1"
    if historical and (not replay_from or competing):
        raise ValueError("Historical evidence needs a standalone frozen replay")
    if competing and not replay_from:
        raise ValueError("Competing discovery needs a candidate check control")
    if replay_from:
        if Path(replay_from).name != replay_from or not replay_from.startswith(
            "concept-subspaces-lab-websearch-"
        ):
            raise ValueError("Invalid control run name")
        source = out.parent / replay_from
        control_ids = read_json(source / "manifest.json")["task_ids"]
        if task_ids is not None and task_ids != control_ids:
            raise ValueError("Replay must use the full control cohort")
        task_ids, candidate_check = control_ids, True
    if old and task_ids is None:
        task_ids = old.get("task_ids")
    if old.get("actor_protocol") == "candidate-check-v1" or old.get("candidate_check"):
        candidate_check = True
    rows = cohort(dataset(), task_ids)
    if candidate_check and task_ids is None:
        raise ValueError("Specify a cohort for the candidate check trial")
    source_files = [
        Path(__file__).with_name(name + ".py")
        for name in (
            "run_websearch",
            "websearch_actor",
            "websearch_verification",
            "websearch_env",
            "black_box_memory",
            "memory",
            "live_memory",
            "jev",
        )
    ]
    if replay_from:
        source_files.extend(
            Path(__file__).with_name(name + ".py")
            for name in ("websearch_replay", "websearch_constraints")
        )
    if historical:
        source_files.extend(
            Path(__file__).with_name(name + ".py")
            for name in ("websearch_history", "evidence_archive")
        )
    if progress_from:
        source_files.append(Path(__file__).with_name("websearch_progress.py"))
    legacy_online = old.get("actor_protocol") == "online-persistent-subspaces-v1"
    if constraint_retrieval:
        source_files.append(Path(__file__).with_name("constraint_retrieval.py"))
    if persistent_subspaces and not progress_from:
        if not legacy_online:
            source_files.extend(
                Path(__file__).with_name(name + ".py")
                for name in ("websearch_incremental", "incremental_index")
            )
        if not old and any(
            p.name != ".worker.lock" and p != control for p in out.iterdir()
        ):
            raise ValueError("Fresh online evaluation needs an empty run folder")
        source_files.extend(
            Path(__file__).with_name(name + ".py")
            for name in (
                "websearch_online",
                "websearch_replay",
                "websearch_history",
                "websearch_semantic",
                "websearch_progress",
                "evidence_archive",
                "run_live",
                "run_mage_travel",
                "lab_trace",
            )
        )
    if persistent_subspaces:
        source_files.extend(
            Path(__file__).with_name(name + ".py")
            for name in (
                "websearch_persistent",
                "indexed_memory",
                "indexed_recall",
                "subspace_index",
                "subspace_writer",
                "semantic_discovery",
                "concept_identity",
                "concept_sets",
                "entity_subspaces",
                "websearch_memberships",
                "memberships",
                "overlap",
                "websearch_overlap",
                "linked_recall",
            )
        )
    if entity_subspaces:
        source_files.append(Path(__file__).with_name("entity_subspaces.py"))
        source_files.append(Path(__file__).with_name("concept_identity.py"))
    if memberships_first:
        source_files.extend(
            Path(__file__).with_name(name + ".py")
            for name in ("memberships", "websearch_memberships")
        )
    if overlap:
        source_files.extend(
            Path(__file__).with_name(name + ".py")
            for name in ("overlap", "websearch_overlap", "linked_recall")
        )
    if relational_sets:
        source_files.extend(
            Path(__file__).with_name(name + ".py")
            for name in ("websearch_relations", "relational_sets")
        )
    if concept_sets:
        source_files.extend(
            Path(__file__).with_name(name + ".py")
            for name in ("websearch_sets", "set_recall", "concept_sets")
        )
    if linked_recall or concept_sets:
        source_files.extend(
            Path(__file__).with_name(name + ".py")
            for name in ("websearch_linked", "linked_recall")
        )
    if semantic:
        source_files.extend(
            Path(__file__).with_name(name + ".py")
            for name in ("websearch_semantic", "semantic_discovery")
        )
    if multihop:
        source_files.extend(
            Path(__file__).with_name(name + ".py")
            for name in ("websearch_multihop", "multihop")
        )
    if candidate_memory:
        source_files.extend(
            Path(__file__).with_name(name + ".py")
            for name in ("websearch_working", "candidate_memory")
        )
    if independent_clues:
        source_files.extend(
            Path(__file__).with_name(name + ".py")
            for name in ("clues", "websearch_clues")
        )
    if epistemic:
        source_files.extend(
            Path(__file__).with_name(name + ".py")
            for name in ("websearch_epistemic", "epistemic")
        )
    if contradiction_review:
        source_files.extend(
            Path(__file__).with_name(name + ".py")
            for name in ("websearch_review", "contradictions")
        )
    if competing or historical:
        source_files.append(Path(__file__).with_name("websearch_candidates.py"))
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in source_files}
    manifest = {
        "kind": "websearch",
        "case": "Progressive Web Search · PCMS · Action menu",
        "actor_protocol": "evidence-menu-v1",
        "model": cfg["agent"]["model"],
        "route": cfg["agent"]["routing"],
        "memory_tokens": BUDGET,
        "pcms_read_mode": "jev-gap-fill",
        "max_steps": MAX_STEPS,
        "judge_retries": 0,
        "workers": workers,
        "actor_thinking": False,
        "actor_output_limit": 768,
        "search": "BrowseComp-Plus hybrid",
        "embedding_model": MODEL,
        "jev_model": "typesafe/jev",
        "seed": cfg["experiment"]["seed"],
        "temperature": cfg["agent"]["temperature"],
        "author_commit": MAGE_COMMIT,
        "dataset_sha256": DATA_SHA,
        "search_env_sha256": ENV_SHA,
        "index_sha256": sha256(INDEX.read_bytes()).hexdigest(),
        "source_sha256": hashes,
        "total_tasks": len(rows),
        "total_questions": sum(len(row["questions"]) for row in rows),
        "hypothesis": HYPOTHESIS,
        "expected_results": EXPECTED,
        "evaluation": AUDIT,
    }
    if task_ids is not None:
        manifest["task_ids"] = task_ids
    if candidate_check:
        manifest.update(
            case="Progressive Web Search · PCMS · Candidate check",
            actor_protocol="candidate-check-v1",
            hypothesis=(
                "The actor accepted a prior candidate after confirming an attribute, "
                "even when other clues conflicted. Separate the source from the proposed "
                "identity and require a fresh clue search and document inspection before "
                "final submission. Check probe, inspected document and fit in Search action."
            ),
            expected_results=(
                "Matched development trial. For the planned 11 tasks, improve from 2/11 "
                "to at least 5/11 finals, retain both passes and keep total recorded task cost below "
                "120% of matched baseline. Report unknown charges separately. "
                "Check whether one-document misses decrease from five. "
                "No decisions about generalization until tested on unseen tasks."
            ),
        )
    if persistent_subspaces and not progress_from:
        if legacy_online:
            from . import websearch_online as online
        else:
            from . import websearch_incremental as online
        from .indexed_memory import MODE

        manifest.update(
            case="Progressive Web Search · Online persistent subspaces"
            if legacy_online
            else "Progressive Web Search · Incremental persistent subspaces",
            persistent_subspaces=True,
            actor_protocol=online.PROTOCOL,
            pcms_read_mode=MODE,
            candidate_check=candidate_check,
            history_scope="Empty start per task. Only this task's own earlier sessions.",
            source_index="All opened passages before the next question. No answer key or scores.",
            final_recall="Progress-aware Jev semantic recall over this task only",
            hypothesis=online.HYPOTHESIS,
            expected_results=online.EXPECTED,
        )
        if not legacy_online:
            manifest["source_index"] = (
                "Assign new passages once per task. Persist membership changes by source ID."
            )
        elif old.get("source_sha256") != hashes:
            # Only this reviewed, behavior-preserving revision can reopen v1.
            # Pin both ends of each changed source and keep the original receipt.
            transition = read_json(Path(__file__).with_name("websearch_v1_compat.json"))
            prior = old["source_sha256"]
            delta = {
                name: [prior.get(name), hashes.get(name)]
                for name in prior.keys() | hashes.keys()
                if prior.get(name) != hashes.get(name)
            }
            if not transition or delta != transition:
                raise ValueError("Incompatible original online source versions")
            manifest["original_source_sha256"] = prior
            old = {**old, "source_sha256": hashes, "original_source_sha256": prior}
        elif old.get("original_source_sha256"):
            manifest["original_source_sha256"] = old["original_source_sha256"]
        if efficient_indexing:
            manifest.update(
                case="Progressive Web Search · A · Efficient indexing · v2 retrieval",
                actor_protocol=online.EfficientMemory.protocol,
                efficient_indexing=True,
                writer_batch_size=online.EfficientMemory.writer_batch_size,
                hypothesis=(
                    "A. Large source batches often exhaust Qwen's 768 output tokens. "
                    "Starting at three new passages per request should avoid paying "
                    "for failed parent batches. Keep v2's reader, writer prompt, "
                    "output limit, split retries and actor unchanged."
                ),
                expected_results=(
                    "On the same 11 fresh development tasks, target 15–22% less "
                    "recorded cost than incremental v2, shorter active time and "
                    "retention of all four v2 final passes. Check that writer prompts "
                    "contain at most three excerpts from one source, all new passages "
                    "are retained, and spending on truncated writer replies falls. "
                    "Report unknown charges, coverage and final accuracy separately."
                ),
            )
        elif constraint_retrieval:
            manifest.update(
                case="Progressive Web Search · Independent Jev retrieval per constraint",
                actor_protocol=online.ConstraintMemory.protocol,
                constraint_retrieval=True,
                hypothesis=(
                    "B. A shared whole-request shortlist excluded evidence for individual "
                    "requirements in the 4/11 incremental run. Rank all opened passages "
                    "independently for each routed constraint, verify the top 12 per "
                    "constraint and prioritize coverage for the same stored entity."
                ),
                expected_results=(
                    "At least 7/11 correct finals and retain all four incremental v2 passes. "
                    "Check full passage coverage per routed constraint. On a recovered "
                    "final, trace a cited passage from an independent shortlist into "
                    "the initial prompt outside the whole-request top 12. Report any "
                    "unsplit routes, complete and partial intersections separately, "
                    "known cost, unpriced calls and active time. Fresh development tasks."
                ),
            )
    if replay_from:
        from .websearch_replay import freeze

        projection = None
        if persistent_subspaces:
            from .websearch_persistent import audit as projection
        elif entity_subspaces:
            from .websearch_memberships import audit_entities as projection
        elif memberships_first:
            from .websearch_memberships import audit as projection
        elif overlap:
            from .websearch_overlap import audit as projection
        elif relational_sets:
            from .websearch_relations import audit as projection
        elif concept_sets:
            from .websearch_sets import audit as projection
        elif linked_recall:
            from .websearch_linked import audit as projection
        rows = freeze(source, rows, load_source(), out, manifest, projection=projection)
    if historical:
        from .websearch_history import freeze_archives

        freeze_archives(source, rows, out, manifest)
        if entity_subspaces:
            from .websearch_memberships import catalogs

            manifest["catalog_sha256"] = catalogs(source, out, manifest, write=True)
    if progress_from:
        from .websearch_progress import register

        if semantic:
            manifest["semantic"] = True
        if linked_recall:
            manifest["linked_recall"] = True
        if concept_sets:
            manifest["concept_sets"] = True
        if relational_sets:
            manifest["relational_sets"] = True
        if multihop:
            manifest["multihop"] = True
        if candidate_memory:
            manifest["candidate_memory"] = True
        if independent_clues:
            manifest["independent_clues"] = True
        if epistemic:
            manifest["epistemic"] = True
        if contradiction_review:
            manifest["contradiction_review"] = True
        if overlap:
            manifest["overlap"] = True
        if memberships_first:
            manifest["memberships_first"] = True
        if entity_subspaces:
            manifest["entity_subspaces"] = True
        if persistent_subspaces:
            from .websearch_persistent import register as register_persistent

            register_persistent(history_control, manifest, out, write=True)
        else:
            register(history_control, manifest)
    if competing:
        from . import websearch_candidates as candidates

        manifest.update(
            case="Progressive Web Search · Frozen finals · Competing candidates",
            actor_protocol=candidates.PROTOCOL,
            hypothesis=candidates.HYPOTHESIS,
            expected_results=candidates.EXPECTED,
            branches=list(candidates.ROUTES),
            connection_timeout_seconds=8,
            reuse_connections=True,
        )
    if matrix_trial:
        rows = matrix_trial.register(out, rows, manifest)
    if old and (
        old.get("status") == "complete"
        or any(old.get(k) != v for k, v in manifest.items())
    ):
        raise ValueError(
            "Cannot resume a completed run or change the frozen configuration"
        )
    manifest["status"] = "starting"
    atomic_json(out / "manifest.json", manifest)
    mon = Monitor(out, control)
    mon.independent_answers = manifest.get("independent_answers", False)
    if competing or historical or mon.independent_answers:
        mon.idle_connections = []
    try:
        mon.active["setup"] = {"id": "setup", "operation": "Index verification"}
        mon.timeline.emit("run", "Search protocol registered", protocol=manifest)
        while not (STAGE / "ready").exists():
            mon.phase = "Downloading search indexes"
            mon.before("setup", "Preparing indexes")
            mon.publish()
            if (STAGE / "parts.err").exists() and "Traceback" in (
                STAGE / "parts.err"
            ).read_text(errors="replace"):
                raise RuntimeError(
                    "Index download interrupted. See tmp/websearch/parts.err"
                )
            time.sleep(3)
        mon.phase = "Verifying files and loading hybrid search"
        mon.before("setup", mon.phase)
        mon.publish()
        mod = load_source()
        env = build_env(mod)
        tokenizer = Tokenizer.from_file(str(verify_tokenizer(ROOT)[0]))
        mon.phase = "Testing retrieval"
        mon.publish()
        check = out / "preflight"
        check.mkdir(exist_ok=True)
        trace = SearchTrace(mon, "setup", check)
        with client_for(cfg, trace, check) as client:
            client.set_scope("preflight", 0)
            WORKER.client = client
            hits = json.loads(env.search("history of scientific research"))
            if not hits or not json.loads(env.get_document(hits[0]["docid"])).get(
                "text"
            ):
                raise ValueError("Hybrid retrieval preflight failed")
            trace.emit(
                "run",
                "Verified search and document retrieval",
                documents=env._faiss_index.ntotal,
                hits=len(hits),
            )
        mon.active.clear()
        queue = []
        mon.tasks.clear()
        mon.blocked.clear()
        for row in rows:
            folder = out / f"task-{row['id']}"
            results = read_json(folder / "results.json", [])
            for j, result in enumerate(results):
                saved = read_json(folder / f"step-{j}.json")
                scored = score(mod, saved, row["answers"][j])
                if result["turn"] != j or any(
                    result[k] != v for k, v in scored.items()
                ):
                    raise ValueError("Saved score disagrees with saved answer")
            enqueue(row, folder, results, mon, queue)
        manifest["status"] = "running"
        atomic_json(out / "manifest.json", manifest)
        mon.phase = "Evaluating"
        mon.last = time.monotonic()
        mon.publish()

        def worker():
            while not mon.cancel.is_set():
                with mon.lock:
                    if not queue:
                        return
                    row = queue.pop(0)
                run_task(
                    row,
                    mon,
                    cfg,
                    mod,
                    env,
                    tokenizer,
                    candidate_check=candidate_check,
                    competing=competing,
                    archive_hash=manifest.get("archive_sha256", {}).get(str(row["id"])),
                    progress_aware=bool(progress_from),
                    contradiction_review=contradiction_review,
                    epistemic=epistemic,
                    independent_clues=independent_clues,
                    candidate_memory=candidate_memory,
                    multihop=multihop,
                    semantic=semantic,
                    linked_recall=linked_recall,
                    concept_sets=concept_sets,
                    relational_sets=relational_sets,
                    overlap=overlap,
                    memberships_first=memberships_first,
                    entity_subspaces=entity_subspaces,
                    persistent_subspaces=persistent_subspaces,
                    legacy_online=legacy_online,
                    constraint_retrieval=constraint_retrieval,
                    efficient_indexing=efficient_indexing,
                    matrix=bool(matrix_trial),
                    evidence_challenge=manifest.get("evidence_challenge", False),
                    independent_answers=manifest.get("independent_answers", False),
                    entity_discovery=manifest.get("entity_discovery", False),
                    role_interpretations=manifest.get("role_interpretations", False),
                    adaptive_intersections=manifest.get("adaptive_intersections", False),
                    independent_entities=manifest.get("independent_entities", False),
                    corroborated_answers=manifest.get("corroborated_answers", False),
                    constraint_pairs=manifest.get("constraint_pairs", False),
                    supported_constraints=manifest.get("supported_constraints", False),
                    linked_fields=manifest.get("linked_fields", False),
                    constraint_leads=manifest.get("constraint_leads", False),
                    lead_coverage=manifest.get("lead_coverage", False),
                    search_stability=manifest.get("search_stability", False),
                    rival_followup=manifest.get("rival_followup", False),
                    cited_candidates=manifest.get("cited_candidates", False),
                    constraint_evidence=manifest.get("constraint_evidence", False),
                    preview_intersection=manifest.get("preview_intersection", False),
                    question_first=manifest.get("question_first", False),
                    eligible_rival=manifest.get("eligible_rival", False),
                )

        with ThreadPoolExecutor(workers) as pool:
            while True:
                jobs = [pool.submit(worker) for _ in range(workers)]
                errors = [job.exception() for job in jobs if job.exception()]
                if errors:
                    raise next((e for e in errors if not isinstance(e, LabStopped)), errors[0])
                if mon.blocked or not hasattr(matrix_trial, "followup"):
                    break
                more = matrix_trial.followup(out, manifest, mod, mon.publish())
                if not more:
                    break
                # The trial has validated every first-stage score. Only now may
                # the retained tasks enter this same run and its cost ledger.
                atomic_json(out / "manifest.json", manifest)
                mon.timeline.emit(
                    "run",
                    "Next fresh tasks" if manifest.get("search_stability") or manifest.get("rival_followup") else "Retention check unlocked",
                    tasks=len(more),
                )
                for row in more:
                    folder = out / f"task-{row['id']}"
                    enqueue(row, folder, read_json(folder / "results.json", []), mon, queue)
        report = mon.publish()
        pending = sum(t["remaining"] for t in report["blocked"])
        if pending and manifest.get("search_stability") and not matrix_trial.released:
            report["deferred"] = [row["id"] for row in matrix_trial.rest]
            pending += sum(len(row["questions"]) for row in matrix_trial.rest)
        if (
            report["tasks"] + len(report["blocked"]) + len(report.get("deferred", [])),
            report["questions"] + pending,
        ) != (manifest["total_tasks"], manifest["total_questions"]):
            raise RuntimeError("Incomplete coverage")
        manifest["status"] = "blocked" if pending else "complete"
        report["phase"] = manifest["status"]
        atomic_json(
            out / ("partial-summary.json" if pending else "search-summary.json"), report
        )
    except LabStopped:
        manifest["status"] = "stopped"
    except Exception as exc:
        manifest.update(status="failed", error=redact(str(exc)))
        traceback.print_exc()
        raise
    finally:
        for _, connection in getattr(mon, "idle_connections", []):
            connection.close()
        mon.phase = manifest["status"]
        mon.active.clear()
        mon.publish()
        atomic_json(out / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lab-control", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--task-ids", nargs="+", type=int)
    parser.add_argument("--candidate-check", action="store_true")
    parser.add_argument("--replay-from")
    parser.add_argument("--competing", action="store_true")
    parser.add_argument("--historical", action="store_true")
    parser.add_argument("--progress-from")
    parser.add_argument("--contradiction-review", action="store_true")
    parser.add_argument("--epistemic", action="store_true")
    parser.add_argument("--independent-clues", action="store_true")
    parser.add_argument("--candidate-memory", action="store_true")
    parser.add_argument("--multihop", action="store_true")
    parser.add_argument("--semantic", action="store_true")
    parser.add_argument("--linked-recall", action="store_true")
    parser.add_argument("--concept-sets", action="store_true")
    parser.add_argument("--relational-sets", action="store_true")
    parser.add_argument("--overlap", action="store_true")
    parser.add_argument("--memberships-first", action="store_true")
    parser.add_argument("--entity-subspaces", action="store_true")
    parser.add_argument("--persistent-subspaces", action="store_true")
    parser.add_argument("--constraint-retrieval", action="store_true")
    parser.add_argument("--efficient-indexing", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with FileLock(str(args.out / ".worker.lock"), timeout=0):
        run(
            args.out,
            args.lab_control,
            args.workers,
            task_ids=args.task_ids,
            candidate_check=args.candidate_check,
            replay_from=args.replay_from,
            competing=args.competing,
            historical=args.historical,
            progress_from=args.progress_from,
            contradiction_review=args.contradiction_review,
            epistemic=args.epistemic,
            independent_clues=args.independent_clues,
            candidate_memory=args.candidate_memory,
            multihop=args.multihop,
            semantic=args.semantic,
            linked_recall=args.linked_recall,
            concept_sets=args.concept_sets,
            relational_sets=args.relational_sets,
            overlap=args.overlap,
            memberships_first=args.memberships_first,
            entity_subspaces=args.entity_subspaces,
            persistent_subspaces=args.persistent_subspaces,
            constraint_retrieval=args.constraint_retrieval,
            efficient_indexing=args.efficient_indexing,
        )
