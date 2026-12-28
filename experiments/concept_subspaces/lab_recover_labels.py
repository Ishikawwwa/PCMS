"""Continue an isolated fresh online task after optional attribution was denied.

The checkpoint, journal and failed request must agree. Reuse cached annotations,
omit just the denied IDs from inference, and finish the other batches normally.
Never re-send a denied prompt, synthesize a reply, or skip a required inference.
The worker uses the registered reader and shared pause/stop file.
"""

import argparse
from contextlib import nullcontext
import json
import shutil
import time
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from filelock import FileLock

from . import run_websearch as w
from .entity_subspaces import obj
from .incremental_index import MembershipIndex
from .lab_fresh_worker import publish
from .run_linked_fresh import FLAGS, PROTOCOL, FreshLinked, rm
from .subspace_writer import WRITE
from .websearch_incremental import OnlineMemory
from .websearch_memberships import label_calls
from .websearch_online import seal
from .websearch_replay import records, snapshot_hash


def refusal(run, key, turn):
    """Require the exact provider error and a matching full source-label request."""
    task = run / f"task-{key}"
    events = list(records(task / "timeline.jsonl"))
    # A connection loss during recovery may have appended progress events
    # after the hold. Validate the latest hold against its exact request.
    stop = next((i for i in range(len(events)-1, 0, -1)
                 if events[i]["title"] == "Task blocked by provider, checkpoint retained"), None)
    if stop is None:
        raise ValueError("Missing provider hold")
    error, hold = events[stop - 1:stop + 1]
    if hold["title"] != "Task blocked by provider, checkpoint retained" or (
        hold["data"] != w.read_json(task / "blocked.json")
        or error["title"] != "Polza request failed"
        or error["data"]["scope"]["turn"] != turn
        or "HTTP 403 for /api/v1/chat/completions (content restriction)"
        not in error["data"]["error"]
    ):
        raise ValueError("Missing explicit attribution refusal")
    seq = error["data"]["request"]
    for entry in records(run / "timeline.jsonl"):
        if entry["seq"] == seq:
            data = entry["data"]
            if (
                entry["kind"] == "prompt"
                and data.get("search_task") == key
                and data["scope"] == error["data"]["scope"]
            ):
                payload = data["payload"]
                if payload["messages"][0] == {"role": "system", "content": WRITE}:
                    return seq, snapshot_hash(payload["messages"])
            break
    raise ValueError("The refused request was not a label write")


class Unavailable(Exception):
    """The exact optional label batch is unavailable."""


class CachedOnly:
    def __init__(self, expected):
        self.expected = expected

    def run(self, prompt, instruction, *, response_schema):
        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": prompt},
        ]
        if instruction != WRITE or snapshot_hash(messages) != self.expected:
            raise ValueError(
                "Another annotation is missing, refusing to change the request"
            )
        keys = list(json.loads(prompt)["excerpts"])
        if not keys or set(keys) != set(response_schema["properties"]):
            raise ValueError("Changed source identifiers")
        raise Unavailable(keys)


def label_denials(work, key, turn, after=0):
    """Pair same-write refusals with their exact prompts in the continuation log."""
    prompts, gaps = {}, []
    for event in records(work / "timeline.jsonl"):
        data = event["data"]
        scope = data.get("scope") or {}
        if (event["seq"] <= after or data.get("search_task") != key
                or scope.get("turn") != turn):
            continue
        if event["kind"] == "prompt":
            messages = data["payload"].get("messages", [])
            if len(messages) == 2 and messages[0] == {"role": "system", "content": WRITE}:
                prompts[event["seq"]] = (scope, messages)
        elif (event["title"] == "Polza request failed"
              and "HTTP 403 for /api/v1/chat/completions (content restriction)"
              in data.get("error", "")):
            seq = data["request"]
            # A later question can be held in this very log. Its prompt is
            # the already authenticated boundary, but its error follows it.
            # Only distinct, subsequent requests are continuation refusals.
            if after and seq == after:
                continue
            if seq not in prompts or prompts[seq][0] != scope:
                raise RuntimeError("Unverified refusal during attribution")
            _, messages = prompts.pop(seq)
            gaps.append({"request": seq, "request_scope": "continuation",
                         "prompt_hash": snapshot_hash(messages),
                         "passage_ids": list(json.loads(messages[1]["content"])["excerpts"])})
    return gaps


class ContinuationLabels:
    """Called only for uncached labels. A denial never becomes a model response."""
    def __init__(self, task, hold, after, router):
        self.router = router
        self.scope = (task.parent, hold["id"], hold["turn"], after)
        self.pending = label_denials(*self.scope)
        self.verified = []

    def run(self, prompt, instruction, *, response_schema):
        failure = None
        if not self.pending:
            if self.router is None:
                raise RuntimeError("Unexpected provider call during inspection")
            try:
                return self.router.run(prompt, instruction, response_schema=response_schema)
            except w.ChatRefused as error:
                if error.reason != "content restriction":
                    raise
                failure = str(error)
                receipts = label_denials(*self.scope)
                if len(receipts) != len(self.verified) + 1 or receipts[:-1] != self.verified:
                    raise RuntimeError("Missing or changed continuation refusal") from error
                self.pending.append(receipts[-1])
        receipt = self.pending[0]
        messages = [{"role": "system", "content": instruction},
                    {"role": "user", "content": prompt}]
        ids = list(json.loads(prompt)["excerpts"])
        if (instruction != WRITE or receipt["prompt_hash"] != snapshot_hash(messages)
                or not ids or ids != receipt["passage_ids"]
                or set(ids) != set(response_schema["properties"])):
            raise RuntimeError("Refused continuation batch changed")
        if failure is not None:
            client = self.router.client
            record = client.records[-1]
            if (client.call_sequence != receipt["request"]
                    or record.get("request_status") != "failed"
                    or record.get("error") != failure
                    or record.get("group_id") != f"search-{self.scope[1]}"
                    or record.get("traveler") != self.scope[2]):
                raise RuntimeError("Refusal does not match the provider ledger")
            # LabPolzaClient honors this only for uncapped runs. Keep unknown
            # charges in both ledgers. The next request covers other sources.
            client._recovered_attempts.add(id(record))
        self.verified.append(self.pending.pop(0))
        raise Unavailable(ids)


class CachedIndex(MembershipIndex):
    resume = None
    inspect_only = False
    continuation = None

    def prepare(self, sources, links, aliases, call, progress=None, *, batch_size):
        # Reconstruct the original prompt before deciding which optional labels
        # are unavailable. prepare() is pure. No model is reachable from here.
        completed = {}

        def replay(prompt, instruction, *, response_schema):
            raw = call(prompt, instruction, response_schema=response_schema)
            rows = json.loads(raw)
            # Truncated replies are split by the original writer. Only retain
            # the valid child batches it actually reached before the refusal.
            if (isinstance(rows, dict) and rows.keys() == response_schema["properties"].keys()
                    and all(isinstance(v, list) for v in rows.values())):
                completed.update(rows)
            return raw

        try:
            super().prepare(sources, links, aliases, replay, batch_size=batch_size)
        except Unavailable as denied:
            ids = denied.args[0]
        else:
            raise ValueError("No matching gap in the current write")
        if not set(ids) <= sources.keys() or any(
            set(ids).intersection(link["keys"]) for link in links.values()
        ):
            raise ValueError("Refusing to change an explicit evidence link")
        available = {k: v for k, v in sources.items() if k not in ids}
        # The first pass is always offline. Only after matching the exact
        # refusal can a live writer process the remaining, unrelated text.
        def annotate(prompt, instruction, *, response_schema):
            payload = json.loads(prompt)
            excerpts = payload["excerpts"]
            if not excerpts or not excerpts.keys() <= available.keys() or any(
                available[k][1] != text for k, text in excerpts.items()
            ):
                raise RuntimeError("Only confirmed, non-refused excerpts may be indexed")
            # Removing the denied IDs can join the tail of a cached batch to
            # a new one. Never bill those completed excerpts a second time.
            pending = {k: v for k, v in excerpts.items() if k not in completed}
            if pending:
                payload["excerpts"] = pending
                raw = (self.resume or call)(
                    json.dumps(payload, ensure_ascii=False), instruction,
                    response_schema=obj({k: response_schema["properties"][k] for k in pending}),
                )
                rows = json.loads(raw)
                if (not isinstance(rows, dict) or rows.keys() != pending.keys()
                        or not all(isinstance(v, list) for v in rows.values())):
                    raise ValueError("Incomplete continuation batch")
                completed.update(rows)
            return json.dumps({k: completed[k] for k in excerpts}, ensure_ascii=False)

        while True:
            if self.inspect_only and not (self.continuation and self.continuation.pending):
                raise Unavailable(ids)
            try:
                replaying = self.continuation and self.continuation.pending
                patch, counts = super().prepare(
                    available, links, aliases, annotate, None if replaying else progress,
                    batch_size=batch_size,
                )
                if self.continuation and self.continuation.pending:
                    raise RuntimeError("Unreconciled continuation refusal")
                break
            except Unavailable as denied:
                missing = denied.args[0]
                if (not missing or not set(missing) <= available.keys()
                        or set(missing).intersection(completed)
                        or any(set(missing).intersection(link["keys"]) for link in links.values())):
                    raise RuntimeError("Cannot remove completed or explicitly linked evidence")
                ids.extend(missing)
                for key in missing:
                    del available[key]
        self.unavailable = ids
        counts.update(new=len(sources), unavailable=len(ids))
        # OnlineMemory applies the patch to ALL original texts, including ids.
        return patch, counts


class CachedWrite(OnlineMemory):
    def refresh(self):
        self.index = CachedIndex()


def recover_write(task, hold, seq, expected, trace, *, router=None, inspect_only=False,
                  original_hold_seq=None):
    turn = hold["turn"]
    path = task / f"online-{turn + 1}"
    audit = path / "attribution-gap.json"
    previous = w.read_json(audit)
    if previous:
        if previous["hold"] != hold or previous["prompt_hash"] != expected:
            raise ValueError("Recovery receipt changed")
        return previous
    if (path / "commit.json").exists():
        raise ValueError("Already committed")

    def no_inference(*args, **kwargs):
        raise ValueError("Unexpected inference in the offline write")

    memory = CachedWrite(
        task / "pcms_memory.jsonl",
        no_inference,
        len,
        trace,
        judge=no_inference,
        router=CachedOnly(expected),
    )
    if len(memory.events) != turn + 1 or memory.archive["turns"] != turn:
        raise ValueError("Not a pending evidence write")
    memory.index.inspect_only = inspect_only
    primary = hold == w.read_json(task.parent / "original-blocked.json")
    # A stopped worker may finish its pending write under the original worker
    # lock. Its refusal is in the SAME log, unlike an isolated continuation.
    # Only later refusals belong to the continuation.
    if original_hold_seq is not None:
        if original_hold_seq <= seq or refusal(task.parent, hold["id"], turn) != (seq, expected):
            raise ValueError("Unverified original provider refusal")
        primary = True
    if router is not None:
        router.turn = turn
    resumed = ContinuationLabels(task, hold, original_hold_seq or (0 if primary else seq), router)
    memory.index.continuation = resumed
    memory.index.resume, _ = label_calls(task, resumed)
    memory.observe(memory.events[f"session-{turn + 1}"])
    commit = memory.committed()
    keys = memory.index.unavailable
    for key in keys:
        if (
            memory.archive["entries"][key]["text"] != memory.index.text[key]
            or key in memory.index.inferred
        ):
            raise ValueError("Lost raw evidence or added an unsupported assignment")
    receipt = {
        "hold": hold,
        "prompt_hash": expected,
        "original_request": seq,
        "request_scope": "primary" if primary else "continuation",
        "additional_refusals": resumed.verified,
        "passage_ids": keys,
        "coverage": commit["coverage"],
        "policy": "Preserve raw sources without inferred labels",
    }
    trace.emit(
        "memory",
        "Source labels unavailable after provider refusal",
        turn=turn,
        **receipt,
    )
    seal(audit, receipt)
    return receipt


RIVAL_FLAGS = ("constraint_leads", "lead_coverage", "rival_followup",
               "cited_candidates", "constraint_evidence")
ELIGIBLE_FLAGS = ("preview_intersection", "question_first", "eligible_rival")


def reader_flags(m):
    """Do not silently recover a newer trial with the original linked reader."""
    from .run_search_rival import EVIDENCE_PROTOCOL, ELIGIBLE_RIVAL

    flags = FLAGS
    if m["actor_protocol"] == ELIGIBLE_RIVAL:
        flags += RIVAL_FLAGS + ELIGIBLE_FLAGS
    elif any(m.get(k) for k in ELIGIBLE_FLAGS):
        raise ValueError("Unexpected reader options for recovery")
    elif m["actor_protocol"] == EVIDENCE_PROTOCOL:
        flags += RIVAL_FLAGS
    elif m["actor_protocol"] != PROTOCOL or any(m.get(k) for k in RIVAL_FLAGS):
        raise ValueError("Unsupported fresh reader")
    if not all(m.get(k) is True for k in flags):
        raise ValueError("Incomplete reader configuration")
    return dict.fromkeys(flags, True)


def registered_trial(run, m):
    from .run_search_rival import EVIDENCE_PROTOCOL, ELIGIBLE_RIVAL, RivalTrial

    reader_flags(m)
    control = rm.validate_folder(run.parent, m["comparison_run"])
    for name, fingerprint in m["source_sha256"].items():
        if sha256(Path(w.__file__).with_name(name).read_bytes()).hexdigest() != fingerprint:
            raise ValueError("Source changed: " + name)
    if m.get("batch_from"):
        if m.get("release_driver_sha256"):
            from .run_search_release import ReleaseBatch as SearchBatch
        else:
            from .run_search_batch import SearchBatch

        trial = SearchBatch(control, m["task_ids"])
        config = deepcopy(m)
        config["actor_protocol"] = rm.V2
        trial.register(run, trial.rows, config)
        if config != m:
            raise ValueError("Changed fresh batch registration")
        return trial
    if m["actor_protocol"] in (EVIDENCE_PROTOCOL, ELIGIBLE_RIVAL):
        if not m.get("followup_unlocked") or len(m["first_wave"]) != 1:
            raise ValueError("Expected an unlocked cohort")
        trial = RivalTrial(control, m["first_wave"][0])
        # Reconstruct the original registration, including the verified pilot.
        # register mutates only this copy. No prior tasks supply any memory.
        config = deepcopy(m)
        config["actor_protocol"] = rm.V2
        rows = w.cohort(w.dataset(), trial.ids)
        trial.register(run, rows, config)
        if not trial.evidence or not trial.released or config != m:
            raise ValueError("Changed evidence trial registration")
        return trial
    trial = FreshLinked(control)
    rm.check_match(trial.config, m)
    trial.identity = snapshot_hash(m["source_sha256"])
    trial.rows = w.cohort(w.dataset(), trial.ids)
    return trial


def verified_config(run, key, *, review=False):
    m = w.read_json(run / "manifest.json")
    if (
        m["online_protocol"] != rm.V2
        or not m.get("fresh_linked")
        or not m["candidate_check"]
        or not all(m.get(flag) for flag in FLAGS)
        or m.get("replay_from")
        or key not in m["task_ids"]
        or m["status"] not in {"running", "blocked"}
    ):
        raise ValueError("Expected the active fresh linked-fields trial")
    registered_trial(run, m)
    cfg = w.yaml.safe_load((w.ROOT / "configs/travel.yaml").read_text())
    for field, v in {
        "model": cfg["agent"]["model"],
        "route": cfg["agent"]["routing"],
        "temperature": cfg["agent"]["temperature"],
        "seed": cfg["experiment"]["seed"],
        "dataset_sha256": w.DATA_SHA,
        "search_env_sha256": w.ENV_SHA,
        "index_sha256": sha256(w.INDEX.read_bytes()).hexdigest(),
        "max_steps": w.MAX_STEPS,
        "memory_tokens": w.BUDGET,
        "actor_output_limit": 768,
    }.items():
        if m[field] != v:
            raise ValueError(field)
    (row,) = w.cohort(w.dataset(), [key])
    task = run / f"task-{key}"
    p = w.read_json(run / "progress.json")
    if any(a["id"] == key for a in p["workers"]):
        raise ValueError("Primary worker is still active")
    if review:
        from .lab_recover_review import review_hold

        if not m.get("constraint_evidence") or m.get("preview_intersection"):
            raise ValueError("Unsupported review protocol")
        hold = review_hold(run, row)
        seal(task / "blocked.json", hold)
        return cfg, row, hold, reader_flags(m)
    results = w.read_json(task / "results.json", [])
    hold = w.read_json(task / "blocked.json")
    if hold != w.blocked_search(task, row, len(results), chat=True):
        raise ValueError("Interrupted state changed")
    state = w.read_json(task / f"step-{len(results)}.json")
    if (
        len(results) >= len(row["questions"]) - 1
        or not state
        or state["pending"]
        or not (state["answer"] or len(state["history"]) == w.MAX_STEPS)
    ):
        raise ValueError("A required action is unfinished")
    if hold not in p["blocked"]:
        raise ValueError("Not held")
    return cfg, row, hold, reader_flags(m)


class SeparateMonitor(w.Monitor):
    def before(self, worker, operation):
        while True:
            mode = w.read_json(self.control, {}).get("mode")
            manifest = w.read_json(self.source / "manifest.json")
            status = manifest["status"]
            if (mode == "run" and status == "failed"
                    and manifest.get("error") == "Unexpected pending action for chat refusal"):
                # The pending-review publisher may be taking over from the
                # primary. No calls until its saved checkpoints reconcile.
                for _ in range(24):
                    time.sleep(0.25)
                    if w.read_json(self.source / "manifest.json")["status"] != "failed":
                        break
                else:
                    raise w.LabStopped(operation)
                continue
            if status not in {"blocked", "running"} or mode in {"stop", "terminate"}:
                raise w.LabStopped(operation)
            if mode == "run":
                return
            time.sleep(0.5)


def next_write(work, task, row, first):
    """Only reopen an authenticated optional write on a later saved answer."""
    hold = w.read_json(task / "blocked.json")
    turn = len(w.read_json(task / "results.json", []))
    if not first["turn"] < turn < len(row["questions"]) - 1:
        raise ValueError("Expected a later non-final write")
    if hold != w.blocked_search(task, row, turn, chat=True):
        raise ValueError("Continued checkpoint changed")
    state = w.read_json(task / f"step-{turn}.json")
    if not state or state["pending"] or not (state["answer"] or len(state["history"]) == w.MAX_STEPS):
        raise ValueError("A required action is unfinished")
    return hold, *refusal(work, row["id"], turn)


def finish_write(mon, cfg, row, task, trace, hold, seq, expected):
    key = row["id"]
    mon.before(key, "Restore saved evidence")
    mon.active[key] = dict(id=key, count=len(row["questions"]), turn=hold["turn"],
                           step=hold["step"], operation="Restoring saved evidence")
    mon.blocked.pop(key, None)
    mon.publish()
    with w.client_for(cfg, trace, task) as client:
        router = w.MagePolza(client, task / "memory-router", f"search-{key}",
                             False, action_max_tokens=768)
        receipt = recover_write(task, hold, seq, expected, trace, router=router)
    print("Verified saved write", receipt["coverage"], receipt["passage_ids"], flush=True)
    marker = task / "blocked.json"
    if marker.exists():
        if w.read_json(marker) != hold:
            raise ValueError("Changed hold after recovery")
        # Retain the original marker outside the canonical task.
        marker.rename(mon.out / f"resolved-hold-{hold['turn']}.json")


def search_runtime():
    mod = w.load_source()
    return mod, w.build_env(mod), w.Tokenizer.from_file(str(w.verify_tokenizer(w.ROOT)[0]))


def recover(name, key, *, prepare_only=False, review=False, runtime=None):
    run = rm.validate_folder(w.ROOT / "runs", name)
    control = run.parent / ".concept-lab" / (name + ".json")
    work = w.STAGE / (name + f"-hold-{key}")
    cfg, row, hold, flags = verified_config(run, key, review=review)
    if not review:
        seq, expected = refusal(run, key, hold["turn"])
    work.mkdir(exist_ok=True)
    with FileLock(str(work / "lock"), timeout=0):
        source = run / f"task-{key}"
        task = work / source.name
        saved = {
            str(p.relative_to(source)): sha256(p.read_bytes()).hexdigest()
            for p in source.rglob("*")
            if p.is_file()
        }
        seal(work / "original.json", saved)
        seal(work / "original-blocked.json", hold)
        if not task.exists():
            shutil.copytree(source, task, ignore=shutil.ignore_patterns("blocked.json"))
        first = hold
        if (task / "blocked.json").exists():
            if review:
                raise ValueError("Review needs a new provider check")
            hold, seq, expected = next_write(work, task, row, first)
        mon = SeparateMonitor(work, control)
        mon.idle_connections = []
        mon.independent_answers = True
        mon.source = run
        mon.before(key, "Validate original task")
        mon.timeline.emit(
            "control",
            "Resume held task from saved checkpoint",
            search_task=key,
            checkpoint=hold,
        )
        trace = w.SearchTrace(mon, key, task)
        if prepare_only:
            if review:
                print("Verified pending review", hold["original_request"], hold["position"])
                return
            try:
                recover_write(task, hold, seq, expected, trace, inspect_only=True)
            except Unavailable as missing:
                print("Verified refusal offline", seq, missing.args[0], flush=True)
            return
        w.load_env(w.ROOT / ".env")
        w.atomic_json = publish
        mon.phase = "Evaluating"
        mon.active[key] = {
            "id": key,
            "turn": hold["turn"],
            "step": hold["step"],
            "count": len(row["questions"]),
            "operation": "Restoring saved evidence",
        }
        mon.tasks[key] = w.summarize(row, w.read_json(task / "results.json", []))
        mon.publish()
        try:
            reader = nullcontext()
            if review:
                from .lab_recover_review import isolated_reader

                reader = isolated_reader(hold, task)
            else:
                finish_write(mon, cfg, row, task, trace, hold, seq, expected)
            mon.phase = "Loading search environment"
            mon.active[key]["operation"] = "Restored indexed evidence"
            mon.publish()
            mod, env, tokenizer = runtime if runtime is not None else search_runtime()
            mon.phase = "Evaluating"
            mon.last = time.monotonic()
            with reader:
                while True:
                    w.run_task(
                        row, mon, cfg, mod, env, tokenizer,
                        candidate_check=True, persistent_subspaces=True, **flags,
                    )
                    if review or key not in mon.blocked:
                        break
                    try:
                        hold, seq, expected = next_write(work, task, row, hold)
                    except ValueError:
                        break  # Keep a non-label refusal visible and unscored.
                    trace = w.SearchTrace(mon, key, task)
                    finish_write(mon, cfg, row, task, trace, hold, seq, expected)
        finally:
            mon.active.clear()
            # finish_write temporarily hides a hold while doing the work.
            # Restore it if recovery stopped before retiring its marker.
            remaining = w.read_json(task / "blocked.json")
            if remaining:
                mon.blocked[key] = remaining
            mon.phase = (
                "blocked"
                if mon.blocked
                else (
                    "complete"
                    if w.metrics(list(mon.tasks.values()))["tasks"]
                    else "interrupted"
                )
            )
            for _, connection in mon.idle_connections:
                connection.close()
            print(mon.publish(), flush=True)


def recover_batch(name, keys):
    """Share the search corpus exactly as in the main pool, never task memory."""
    from concurrent.futures import ThreadPoolExecutor

    run = rm.validate_folder(w.ROOT / "runs", name)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Expected distinct held tasks")
    for key in keys:
        _, _, hold, _ = verified_config(run, key)
        refusal(run, key, hold["turn"])
    w.load_env(w.ROOT / ".env")
    runtime = search_runtime()
    with ThreadPoolExecutor(max_workers=w.read_json(run / "manifest.json")["workers"]) as pool:
        futures = [pool.submit(recover, name, key, runtime=runtime) for key in keys]
        for future in futures:
            future.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("task", type=int)
    parser.add_argument("--also", type=int, nargs="+", help="Other verified label holds in this same run")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--review", action="store_true", help="Resume a pending independent proposal")
    args = parser.parse_args()
    if args.also:
        if args.prepare_only or args.review:
            parser.error("--also requires confirmed label holds")
        recover_batch(args.run, [args.task, *args.also])
    else:
        recover(args.run, args.task, prepare_only=args.prepare_only, review=args.review)
