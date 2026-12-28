"""Verify and publish the isolated task without racing the live run's Monitor."""

import json
import shutil
import sys
import time
from hashlib import sha256
from pathlib import Path

from filelock import FileLock, Timeout

from . import run_websearch as w
from .lab_recover_labels import registered_trial
from .lab_recover_review import PENDING_ERROR, reconcile_hold
from .run_linked_fresh import rm


def publish_json(path, value):
    for delay in (0, 0.1, 0.3, 0.8, 1.5):
        if delay:
            time.sleep(delay)
        try:
            return w.atomic_json(path, value)
        except PermissionError:
            if delay == 1.5:
                raise


def records(path):
    with path.open("rb") as f:
        for line in f:
            if line.endswith(b"\n"):
                yield json.loads(line)


def ledger(path):
    m = w.Monitor.__new__(w.Monitor)
    m.total = {"tokens": 0, "known_rub": 0.0, "unpriced": 0, "requests": 0}
    for data in records(path):
        m.usage(data)
    return m.total


def verified(mod, row, folder):
    results = w.read_json(folder / "results.json", [])
    for turn, res in enumerate(results):
        step = w.read_json(folder / f"step-{turn}.json")
        score = w.score(mod, step, row["answers"][turn])
        if res["turn"] != turn or any(res[k] != v for k, v in score.items()):
            raise ValueError("Saved score mismatch")
    return results


def visible_hold(task, row, progress, original, scored):
    """Keep the original merge identity separate from the current interruption."""
    if progress["blocked"]:
        return progress["blocked"][0]
    if progress["phase"] != "interrupted":
        return None
    marker = w.read_json(task / "blocked.json")
    if marker:
        if marker != w.blocked_search(task, row, scored, chat=marker.get("endpoint") == "chat"):
            raise ValueError("Interrupted checkpoint changed")
        return marker
    return original if scored == original["turn"] else None


def packet(run, work, row, mod):
    key = row["id"]
    original = run / f"task-{key}"
    task = work / original.name
    hold = w.read_json(work / "original-blocked.json")
    if hold != w.read_json(original / "blocked.json") or hold["id"] != key:
        raise ValueError("Original hold changed")
    progress = w.read_json(work / "progress.json")
    results = verified(mod, row, task)
    prefix = w.read_json(original / "results.json", [])
    if len(prefix) != hold["turn"] or results[: len(prefix)] != prefix:
        raise ValueError("Changed prior score")
    previous = w.metrics([w.summarize(row, prefix)])
    previous.update(ledger(original / "usage.jsonl"))
    current = w.summarize(row, results)
    totals = w.metrics([current])
    totals.update(ledger(task / "usage.jsonl"))
    delta = {k: totals[k] - v for k, v in previous.items()}
    requests = {}
    absent = {}
    for ev in records(task / "timeline.jsonl"):
        data = ev["data"]
        if ev["title"] == "Search question started":
            requests[str(data["turn"])] = {
                "query": data["query"],
                "final": data["final"],
            }
        if ev["title"] == "Source labels unavailable after provider refusal":
            absent[data["prompt_hash"]] = data["passage_ids"]
    return {
        "run": run.name,
        "hold": hold,
        "row": current,
        "delta": delta,
        "phase": progress["phase"],
        "indexPending": False,
        "worker": next(iter(progress["workers"]), None),
        "blocked": visible_hold(task, row, progress, hold, len(results)),
        "requests": requests,
        "results": results,
        "unlabeled": sorted({k for ids in absent.values() for k in ids}),
        "unavailable_reviews": len(w.read_json(task / "review-gap.json", {}).get("unavailable", [])),
    }


def publish(run, work, row, mod):
    result = packet(run, work, row, mod)
    publish_json(run / f"recovery-{row['id']}.json", result)
    return result


def build_timeline(base, extra, dest, offset=0, prefix=0, local=False):
    with base.open("rb") as original, dest.open("wb") as out:
        seq = 0
        for line in original:
            if not line.endswith(b"\n"):
                raise ValueError("Unfinished primary event")
            seq = json.loads(line)["seq"]
            out.write(line)
        if not local:
            offset = seq
        with extra.open("rb") as more:
            more.seek(prefix)
            for line in more:
                event = json.loads(line)
                data = event["data"]
                if isinstance(data.get("request"), int):
                    data["request"] += offset
                if not local:
                    event["seq"] += offset
                if event["seq"] != seq + 1:
                    raise ValueError("Non-consecutive events")
                seq += 1
                out.write((json.dumps(event, ensure_ascii=False) + "\n").encode())
    return offset


def verify_prefix(source, dest, saved, hold=None):
    review = hold and hold.get("stage") == "independent_review"
    turn = hold["turn"] if review else None
    for path in saved:
        if path == "blocked.json":
            continue
        if path == "results.json":
            previous = w.read_json(dest / path)
            unchanged = w.read_json(source / path)[: len(previous)] == previous
        elif review and path == f"step-{turn}.json":
            before, after = w.read_json(dest / path), w.read_json(source / path)
            unchanged = (
                sha256((dest / path).read_bytes()).hexdigest() == hold["checkpoint_sha256"]
                and len(before["history"]) < len(after["history"]) <= w.MAX_STEPS
                and after["history"][:len(before["history"])] == before["history"]
                and after["pending"] is None and after["prior"] == before["prior"]
                and all(after["docs"].get(k) == v for k, v in before["docs"].items())
            )
        elif review and Path(path).as_posix() in {
            f"online-{turn}/candidate-checks.json", f"online-{turn}/matrix-scores/overlap-checks.json",
            f"online-{turn}/history-reads.json",
        }:
            before, after = w.read_json(dest / path), w.read_json(source / path)
            if Path(path).name == "overlap-checks.json":
                if before["identity"] != after["identity"]:
                    raise ValueError("Changed score cache identity")
                before, after = before["scores"], after["scores"]
            unchanged = all(k in after and after[k] == v for k, v in before.items())
        elif path.endswith(".jsonl"):
            unchanged = (
                (source / path).read_bytes().startswith((dest / path).read_bytes())
            )
        else:
            unchanged = (source / path).read_bytes() == (dest / path).read_bytes()
        if not unchanged:
            raise ValueError("Original evidence changed: " + path)


def verify_trial(run, manifest):
    trial = registered_trial(run, manifest)
    trial.verify(run, manifest)


def label_receipts(source, result):
    """Audit every interrupted write, including later holds in this recovery."""
    first = result["hold"]
    receipts = {}
    seen = set()
    for path in source.glob("online-*/attribution-gap.json"):
        receipt = w.read_json(path)
        hold = receipt["hold"]
        turn = hold["turn"]
        ids = receipt["passage_ids"]
        delta = w.read_json(path.parent / "delta.json")
        entries = delta["session"]["entries"]
        if (hold["id"] != first["id"] or turn < first["turn"] or turn in receipts
                or path.parent.name != f"online-{turn + 1}"
                or hold["checkpoint_sha256"] != sha256((source / f"step-{turn}.json").read_bytes()).hexdigest()
                or not ids or seen.intersection(ids)
                or receipt["coverage"]["unavailable"] != len(ids)
                or any(entries[k]["kind"] != "source" or k in delta["memberships"]["inferred"] for k in ids)):
            raise ValueError("Inconsistent source attribution receipt")
        receipts[turn] = receipt
        seen.update(ids)
    if receipts.get(first["turn"], {}).get("hold") != first or sorted(seen) != result["unlabeled"]:
        raise ValueError("Unaccounted source attribution gap")
    return receipts


def integrate(run, work, row, mod):
    # Called only with both worker locks held, after the main process exits.
    key = row["id"]
    manifest = w.read_json(run / "manifest.json")
    if manifest["status"] != "blocked":
        return False
    old = w.read_json(run / "progress.json")
    stage = w.read_json(work / "progress.json")
    if old["workers"] or stage["workers"] or stage["phase"] != "complete":
        return False
    source = work / f"task-{key}"
    dest = run / source.name
    saved = w.read_json(work / "original.json")
    if {
        str(p.relative_to(dest)): sha256(p.read_bytes()).hexdigest()
        for p in dest.rglob("*")
        if p.is_file()
    } != saved:
        raise ValueError("Original task changed during recovery")
    result = publish(run, work, row, mod)
    if result["hold"] not in old["blocked"] or result["delta"]["tasks"] != 1:
        raise ValueError("Mismatched hold or incomplete recovery")
    verify_prefix(source, dest, saved, result["hold"])
    review = result["hold"].get("stage") == "independent_review"
    if review:
        receipt = w.read_json(source / "review-gap.json")
        if (receipt["hold"] != result["hold"]
                or result["hold"]["input_hash"] not in receipt["unavailable"]
                or len(receipt["unavailable"]) != result["unavailable_reviews"]):
            raise ValueError("Missing review receipt")
    else:
        label_receipts(source, result)
    summary = [t for t in old["taskRows"] if t["id"] != key] + [result["row"]]
    holds = [h for h in old["blocked"] if h != result["hold"]]
    totals = w.metrics(summary)
    if (
        len({t["id"] for t in summary if len(t["scores"]) == t["count"]}) + len(holds)
        != manifest["total_tasks"]
        or totals["questions"] + sum(t["remaining"] for t in holds)
        != manifest["total_questions"]
    ):
        raise ValueError("Coverage mismatch")
    # Reconcile the full usage ledger once, including all failed requests.
    ledgers = [ledger(p) for p in run.glob("*/usage.jsonl") if p.parent != dest]
    ledgers.append(ledger(source / "usage.jsonl"))
    usage = {k: sum(l[k] for l in ledgers) for k in ledgers[-1]}
    primary_end = (run / "progress.json").stat().st_mtime
    extra = max(0, (work / "progress.json").stat().st_mtime - primary_end)
    status = "blocked" if holds else "complete"
    report = dict(
        old,
        taskRows=summary,
        blocked=holds,
        phase=status,
        elapsed=old["elapsed"] + extra,
        **totals,
        **usage,
    )
    manifest["status"] = status
    manifest.setdefault("recovered_tasks", {})[str(key)] = {
        "hold": result["hold"],
        "policy": ("Exclude unavailable independent proposals from voting" if review else
                   "Preserve raw sources without inferred labels on refused indexing calls"),
        "passage_ids": result["unlabeled"],
        "unavailable_reviews": result["unavailable_reviews"],
        "audit": f"recovery-{key}.json",
    }
    backup = work / ("pre-merge-" + str(time.time_ns()))
    backup.mkdir()
    if (run / "search-summary.json").exists() or (
        run / "verified-finals.json"
    ).exists():
        raise ValueError("Cannot overwrite a published final result")
    for name in [
        "manifest.json",
        "progress.json",
        "partial-summary.json",
        "timeline.jsonl",
    ]:
        if (run / name).is_file():
            shutil.copy2(run / name, backup / name)
    new = backup / "continuation"
    shutil.copytree(source, new)
    timeline = backup / "combined.jsonl"
    offset = build_timeline(run / "timeline.jsonl", work / "timeline.jsonl", timeline)
    base = dest / "timeline.jsonl"
    build_timeline(
        base,
        source / "timeline.jsonl",
        new / "timeline.jsonl",
        offset,
        base.stat().st_size,
        local=True,
    )
    if (
        w.read_json(run.parent / ".concept-lab" / (run.name + ".json"), {}).get("mode")
        != "run"
    ):
        return False
    # Nothing before this point changes a canonical checkpoint or result.
    dest.rename(backup / "original-task")
    try:
        new.rename(dest)
        timeline.replace(run / "timeline.jsonl")
        publish_json(run / "progress.json", report)
        if not holds and (run / "partial-summary.json").exists():
            (run / "partial-summary.json").rename(
                backup / "retired-partial-summary.json"
            )
        publish_json(
            run / ("partial-summary.json" if holds else "search-summary.json"), report
        )
        publish_json(run / "manifest.json", manifest)
        if not holds:
            verify_trial(run, manifest)
    except Exception:
        if dest.exists():
            dest.rename(backup / "failed-install")
        (backup / "original-task").rename(dest)
        for name in [
            "timeline.jsonl",
            "progress.json",
            "partial-summary.json",
            "manifest.json",
        ]:
            if (backup / name).exists():
                shutil.copy2(backup / name, run / name)
        if not holds and (run / "search-summary.json").exists():
            (run / "search-summary.json").rename(backup / "failed-summary.json")
        raise
    print(
        "Merged", key, report["phase"], report["tasks"], report["questions"], flush=True
    )
    return True


def watch(name, key):
    if Path(name).name != name or not name.startswith(
        "concept-subspaces-lab-websearch-"
    ):
        raise ValueError("Unexpected run name")
    run = rm.validate_folder(w.ROOT / "runs", name)
    work = w.STAGE / (name + f"-hold-{key}")
    if not w.read_json(run / "manifest.json").get("fresh_linked"):
        raise ValueError("Expected a fresh linked-fields trial")
    (row,) = w.cohort(w.dataset(), [key])
    mod = w.load_source()
    hold = w.read_json(work / "original-blocked.json")
    with FileLock(str(work / "publish.lock"), timeout=0):
        stamp = None
        while True:
            manifest = w.read_json(run / "manifest.json")
            if (manifest["status"] == "failed" and manifest.get("error") == PENDING_ERROR
                    and hold.get("stage") == "independent_review"):
                if not reconcile_hold(run, row, hold):
                    time.sleep(0.25)
                continue
            if (manifest["status"] == "failed" and manifest.get("error") == PENDING_ERROR
                    and hold.get("stage") != "independent_review"):
                time.sleep(1)
                continue
            if manifest["status"] in {"complete", "stopped", "failed"}:
                return
            if w.read_json(run.parent / ".concept-lab" / (name + ".json"), {}).get(
                "mode"
            ) in ("stop", "terminate"):
                return
            if not (work / "progress.json").exists():
                time.sleep(1)
                continue
            current = (work / "progress.json").stat().st_mtime_ns
            if stamp != current:
                result = publish(run, work, row, mod)
                print(
                    result["phase"],
                    result["row"]["scores"],
                    result["worker"],
                    flush=True,
                )
                stamp = current
                if result["phase"] in {"blocked", "interrupted"}:
                    return
            if result["phase"] == "complete" and manifest["status"] == "blocked":
                try:
                    with (
                        FileLock(str(run / ".worker.lock"), timeout=0),
                        FileLock(str(work / "lock"), timeout=0),
                    ):
                        if integrate(run, work, row, mod):
                            return
                except Timeout:
                    pass
            time.sleep(3)


if __name__ == "__main__":
    watch(sys.argv[1], int(sys.argv[2]))
