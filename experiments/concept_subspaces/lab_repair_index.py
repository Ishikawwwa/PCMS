"""Finish interrupted Web Search index writes under the original worker lock.

Only optional label refusals and cached singleton length failures are eligible.
Never change an answer, create a score, remove evidence or resume a stopped run.
"""
import argparse
from hashlib import sha256
import json
import shutil
import time
from types import SimpleNamespace

from filelock import FileLock

from . import lab_recover_labels as lr
from .lab_publish_recovery import verified
from .websearch_incremental import OnlineMemory
from .websearch_memberships import label_calls
from .subspace_writer import WRITE
from .websearch_replay import records

w = lr.w
COMPACT = (
    " Use compact single-line JSON without indentation or spaces outside strings."
    " Group labels for the same owner in one object. Avoid duplicate entries."
)


def truncated_pairs(task, turn):
    path = task / "memory-router/author_calls.jsonl"
    calls = list(records(path))
    usage = {r.get("request_id"): r for r in records(task / "usage.jsonl")}
    for first, last in reversed(list(zip(calls, calls[1:]))):
        if first["turn"] != turn or last["turn"] != turn:
            continue
        msgs = last["messages"]
        if (msgs[0]["content"] != WRITE + " Use every supplied ID. Be concise."
                or first["messages"][0]["content"] != WRITE or first["messages"][1] != msgs[1]):
            continue
        ids = list(json.loads(msgs[1]["content"])["excerpts"])
        if len(ids) != 1:
            continue
        for row in (first, last):
            bill = usage.get(row["request_id"], {})
            if bill.get("finish_reason") != "length" or bill.get("output_cap") != 768:
                break
            try:
                json.loads(row["response"])
                break
            except json.JSONDecodeError:
                pass
        else:
            yield msgs, ids, [first["request_id"], last["request_id"]]


def restore_length(task, turn, trace, router, dry):
    pairs = list(truncated_pairs(task, turn))
    if not pairs:
        raise ValueError("No matching isolated truncated pair")
    msgs, ids, originals = pairs[0]

    def unexpected(*args, **kwargs):
        raise RuntimeError("Attempted to repeat a journal extraction")

    memory = OnlineMemory(task / "pcms_memory.jsonl", unexpected, len, trace,
                          judge=unexpected, router=SimpleNamespace() if dry else router)
    if len(memory.events) != turn+1 or memory.archive["turns"] != turn:
        raise ValueError("Not a pending write")
    cached, _ = label_calls(task)
    matched = False

    def retry(prompt, instruction, *, response_schema):
        nonlocal matched
        for prior, keys, _ in pairs:
            if prompt != prior[1]["content"] or instruction != prior[0]["content"]:
                continue
            if set(keys) != set(response_schema["properties"]):
                raise RuntimeError("Different schema")
            if prior != msgs:
                # A later singleton failed after an earlier compact reply was
                # accepted. That earlier reply may only come from this task.
                return cached(prompt, instruction + COMPACT, response_schema=response_schema)
            matched = True
            if dry:
                raise lr.Unavailable(ids)
            instruction += COMPACT
            break
        # No missing request can go to the model until the exact failed pair
        # has been reached by replaying the normal splitting algorithm.
        return (normal if matched else cached)(prompt, instruction, response_schema=response_schema)

    normal = memory.call
    memory.call = retry
    memory.observe(memory.events[f"session-{turn+1}"])
    commit = memory.committed()
    if not matched or not set(ids) <= memory.index.text.keys():
        raise RuntimeError("Unreconciled retry")
    receipt = {"turn":turn,"truncated":originals,"passage_ids":ids,"format_hint":COMPACT,
               "coverage":commit["coverage"],"output_cap":768}
    lr.seal(memory.directory / "length-recovery.json", receipt)
    trace.emit("memory", "Recovered incomplete indexing JSON", **receipt)
    return receipt


def repair(run, key, execute):
    cfg = w.yaml.safe_load((w.ROOT/"configs/travel.yaml").read_text())
    manifest = w.read_json(run/"manifest.json")
    progress = w.read_json(run/"progress.json")
    control = run.parent/".concept-lab"/(run.name+".json")
    if (manifest.get("status") != "failed" or manifest.get("error") != "Unable to index source evidence"
            or progress["workers"] or w.read_json(control)["mode"] != "run"
            or key not in manifest["task_ids"] or manifest["model"] != cfg["agent"]["model"]
            or manifest["route"] != cfg["agent"]["routing"] or manifest["actor_output_limit"] != 768
            or manifest["temperature"] != cfg["agent"]["temperature"]
            or manifest["seed"] != cfg["experiment"]["seed"]):
        raise ValueError("Expected an idle failed index run with the same settings")
    trial = lr.registered_trial(run,manifest)
    row = next(r for r in trial.rows if r["id"] == key)
    task = run/f"task-{key}"
    turn = len(verified(w.load_source(), row, task))
    step = w.read_json(task/f"step-{turn}.json")
    if (not step or step["pending"] or not (step["answer"] or len(step["history"]) == w.MAX_STEPS)
            or turn >= len(row["questions"])-1 or (task/f"online-{turn+1}/commit.json").exists()):
        raise ValueError("Expected a finished action sequence awaiting a non-final index")
    hold = w.read_json(task/"blocked.json")
    if hold:
        if hold != w.blocked_search(task,row,turn,chat=True) or hold not in progress["blocked"]:
            raise ValueError("Unverified checkpoint")
        seq, expected = lr.refusal(run,key,turn)
        held = next(e["seq"] for e in records(run/"timeline.jsonl")
                    if e["seq"]>seq and e["title"]=="Task blocked by provider, checkpoint retained"
                    and e["data"]==dict(hold, search_task=key))
    else:
        errors = [e for e in records(task/"timeline.jsonl") if e["title"]=="Search task interrupted"]
        if not errors or errors[-1]["data"]["error"] != manifest["error"]:
            raise ValueError("No matching stop in this task")
    protected = {p:sha256(p.read_bytes()).hexdigest() for p in task.iterdir()
                 if p.name.startswith("step-") or p.name in ("actions.jsonl","pcms_memory.jsonl","results.json")}
    op = "optional label refusal" if hold else "truncated singleton"
    print(key,"question",turn+1,op,flush=True)

    class DryTrace:
        def emit(self,*args,**kwargs):
            pass

    def restore(trace,router,dry):
        if hold:
            return lr.recover_write(task,hold,seq,expected,trace,router=router,
                                    inspect_only=dry,original_hold_seq=held)
        return restore_length(task,turn,trace,router,dry)
    try:
        restore(DryTrace(),None,True)
    except lr.Unavailable as err:
        print("Verified offline",err.args[0],flush=True)
    else:
        raise ValueError("No exact interrupted write to restore")
    if not execute:
        return
    backup = w.STAGE/(run.name+f"-index-backup-{key}-{time.time_ns()}")
    backup.mkdir()
    for name in ("manifest.json","progress.json","timeline.jsonl"):
        shutil.copy2(run/name,backup/name)
    shutil.copytree(task,backup/task.name)
    print("Backup",backup.name,flush=True)
    w.load_env(w.ROOT/".env")
    w.atomic_json = lr.publish
    mon = w.Monitor(run,control)
    mon.independent_answers = True
    mon.idle_connections = []
    mon.active[key] = dict(id=key, count=len(row["questions"]), turn=turn,
                           step=len(step["history"]), operation="Recovering index")
    mon.phase="Evaluating"
    trace = w.SearchTrace(mon,key,task)
    trace.emit("control","Recover interrupted index write",turn=turn,reason=op,protected={p.name:h for p,h in protected.items()})
    try:
        with w.client_for(cfg,trace,task) as client:
            router=w.MagePolza(client,task/"memory-router",f"search-{key}",False,action_max_tokens=768)
            receipt=restore(trace,router,False)
        if any(sha256(p.read_bytes()).hexdigest()!=h for p,h in protected.items()):
            raise RuntimeError("Changed prior checkpoint")
        index=task/f"online-{turn+1}"
        if w.read_json(index/"commit.json")["turns"]!=turn+1:
            raise RuntimeError("Missing new checkpoint")
        if hold:
            if w.read_json(task/"blocked.json")!=hold:
                raise RuntimeError("Changed hold")
            (task/"blocked.json").rename(index/"resolved-hold.json")
            mon.blocked.pop(key,None)
        print("Committed",receipt["coverage"],"prior decisions unchanged",flush=True)
    finally:
        for _, connection in mon.idle_connections:
            connection.close()
        mon.active.clear()
        mon.publish()
        mon.phase="failed"
        mon.publish()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("task",type=int)
    p.add_argument("--execute",action="store_true")
    args=p.parse_args()
    run=lr.rm.validate_folder(w.ROOT/"runs",args.run)
    with FileLock(str(run/".worker.lock"),timeout=0):
        repair(run,args.task,args.execute)
