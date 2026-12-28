"""Resume the PCMS lane of a paired run after a local search-route 404."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from time import sleep
from types import SimpleNamespace

from constraint_memory.secrets import redact
from .lab_trace import LabStopped, LabTrace, atomic_json, read_json
from .run_live import ROOT
from .run_webshop_mage import Storefront
from .run_webshop_pilot import MAGE_COMMIT, SHOPPING_SHA256, SOURCE, verify_storefront
from .webshop_paired_cohort import summarize
from .webshop_pcms_actor import run_actor


def json_rows(path):
    with path.open(encoding="utf-8") as file:
        yield from map(json.loads, file)


def checkpoint(out, bundle, outcomes, timeline):
    turn = len(outcomes)
    events = [event for event in timeline if event["data"].get("bundle") == bundle]
    saved = [event["data"] for event in events if event["title"] == "WebShop action"]
    backtraces = sum(a["turn"] < turn and str(a["observation"]).startswith("Returned to open product bookmark")
                     for a in saved)
    open_actions = [a for a in saved if a["turn"] == turn]
    if [a["step"] for a in open_actions] != list(range(len(open_actions))):
        raise ValueError("The open product's action trace is not contiguous")
    start = next(i for i, e in enumerate(events) if e["title"] == "Product session started" and e["data"]["turn"] == turn)
    packed = next(e["data"] for e in reversed(events[start:]) if e["title"] == "Packed actor context")
    rest = packed["context"]
    source_lines = []
    for record_id in packed["delivered_ids"]:
        before, marker, rest = rest.partition(f"(evidence: {record_id})")
        if not marker:
            raise ValueError("Could not restore a saved retrieval line")
        source_lines.append(before + marker)
        rest = rest.removeprefix("\n")
    if rest:
        raise ValueError("Saved retrieval context contains unmatched text")
    proposal = next(e for e in reversed(list(json_rows(out / f"bundle-{bundle}/author_calls.jsonl")))
                    if e["turn"] == turn)
    if not re.match(r"(?i)(?:Action:\s*)?search\[", proposal["response"]):
        raise ValueError("The interrupted action is not a recorded search")
    return {"turn": turn, "outcomes": outcomes, "backtraces_left": 5 - backtraces,
            "replay": {"saved_actions": open_actions, "retry_action": proposal["response"],
                       "prior_context": {"delivered_ids": packed["delivered_ids"], "source_lines": source_lines}}}


def run(out, stage, bundle, product, port):
    manifest_path = out / "manifest.json"
    prior = read_json(manifest_path)
    error = prior.get("pcms_error", "")
    if prior.get("pcms_status") != "failed" or "404 Client Error" not in error or "%2F" not in error:
        raise ValueError("Expected an exited PCMS lane with an encoded-slash failure")
    release = (stage / "data/data.jsonl").read_bytes()
    head = subprocess.check_output(["git", "-c", f"safe.directory={SOURCE.as_posix()}",
                                    "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    if sha256(release).hexdigest() != prior["dataset_sha256"] or prior["dataset_sha256"] != SHOPPING_SHA256 or head != MAGE_COMMIT:
        raise ValueError("The release or author revision differs from the original run")
    verify_storefront(stage)
    sys.path[:0] = [str(SOURCE), str(SOURCE / "benchmark/webshop"), str(stage)]
    from benchmark.evaluate import task_success
    import webshop_env

    read = {r["id"]: r for r in map(json.loads, release.splitlines())}
    ids = prior["bundles"]
    start_index = ids.index(bundle)
    trace = LabTrace(out, ROOT / "runs/.concept-lab" / (out.name + ".json"))
    trace.resume()
    timeline = list(json_rows(trace.timeline))
    for bid in ids[:start_index+1]:
        current = read_json(out / f"bundle-{bid}/purchase_results.json")
        scored = [{k: e["data"][k] for k in ("product", "purchase", "passed", "steps")}
                  for e in timeline if e["title"] == "Product scored" and e["data"]["bundle"] == bid]
        limit = product-1 if bid == bundle else len(read[bid]["questions"])
        if current != scored or [r["product"] for r in current] != list(range(1, limit+1)):
            raise ValueError(f"Score checkpoint mismatch in bundle {bid}")
    saved = checkpoint(out, bundle, current, timeline)
    if len(saved["replay"]["saved_actions"]) + 1 != read_json(out / f"bundle-{bundle}/progress.json")["step"]:
        raise ValueError("The failed search is not the next saved step")
    transport = Storefront(port)
    webshop_env.requests = SimpleNamespace(get=transport.get)
    args = SimpleNamespace(out=out, resume=False, lab_control=trace.control)
    trace.emit("run", "Resuming PCMS lane after storefront routing failure", bundle=bundle,
               product=product, completed_products=sum(len(read[bid]["questions"]) for bid in ids[:start_index])+product-1)
    resumed = dict(prior, pcms_status="running", pcms_recovered_from={"bundle": bundle, "product": product,
                   "step": len(saved["replay"]["saved_actions"])+1, "error": error})
    resumed.pop("pcms_error", None)
    atomic_json(manifest_path, resumed)
    try:
        for bid in ids[start_index:]:
            transport.history.clear()
            run_actor(args, read[bid], transport.origin, None, webshop_env.Webshop, task_success,
                      cohort_manifest=resumed, cohort_trace=trace, checkpoint=saved if bid == bundle else None)
    except LabStopped:
        atomic_json(manifest_path, dict(resumed, pcms_status="stopped"))
        return
    except Exception as exc:
        atomic_json(manifest_path, dict(resumed, pcms_status="failed", pcms_error=redact(str(exc))))
        raise
    finally:
        transport.http.close()
        if transport.server:
            transport.server.shutdown()

    atomic_json(manifest_path, dict(resumed, pcms_status="complete"))
    while True:
        mage = read_json(out / "mage/comparison.json", {})
        original_finished = read_json(manifest_path).get("status") in {"complete", "failed", "stopped"}
        if original_finished and mage.get("status") in {"complete", "failed", "stopped"}:
            break
        sleep(15)
    if mage["status"] == "complete":
        report = summarize(out, ids)
        report["pcms_recovery"] = resumed["pcms_recovered_from"]
        report["timing"] += "; PCMS elapsed time includes the recovery gap"
        report["cycle_redirects"] = sum(e["data"].get("next_option") is not None for e in json_rows(trace.timeline)
                                        if e["title"] == "Repeated route without new evidence")
        atomic_json(out / "paired-comparison.json", report)
    status = {"complete": "complete", "failed": "failed", "stopped": "stopped"}[mage["status"]]
    atomic_json(manifest_path, dict(resumed, status=status, pcms_status="complete",
                                    **({"error": mage.get("error")} if status == "failed" else {})))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bundle", type=int, required=True)
    parser.add_argument("--product", type=int, required=True)
    parser.add_argument("--storefront-port", type=int, required=True)
    args = parser.parse_args()
    run(args.out.resolve(), ROOT / "tmp/webshop-pilot", args.bundle, args.product, args.storefront_port)
