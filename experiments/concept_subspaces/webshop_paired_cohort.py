"""Run a fixed WebShop cohort with PCMS and an optional irreversible MAGE lane."""

from contextlib import ExitStack
from datetime import datetime
from hashlib import sha256
import json
import subprocess
import sys
from time import monotonic

import yaml

from constraint_memory.secrets import redact
from .lab_trace import LabStopped, LabTrace, atomic_json, read_json
from .run_live import ROOT
from .run_webshop_pilot import CATALOG_REVISION, MAGE_COMMIT, MAX_STEPS, MEMORY_TOKENS, PILOT_SEED, SHOPPING_SHA256
from .webshop_pcms_actor import run_actor


def lane_totals(arm, directory, results):
    with (directory / "usage.jsonl").open(encoding="utf-8") as file:
        charges = [json.loads(line).get("cost_rub") for line in file]
    with (directory / "timeline.jsonl").open(encoding="utf-8") as file:
        times = [datetime.fromisoformat(event["at"]) for event in map(json.loads, file)
                 if event["title"] in ("Polza completion request", "Polza completion response")]
    product_count = sum(len(r[arm]) for r in results)
    correct = sum(sum(r[arm]) for r in results)
    return {"correct": correct, "products": product_count, "accuracy": correct / product_count,
            "exact_bundles": sum(all(r[arm]) for r in results), "known_rub": round(sum(c or 0 for c in charges), 8),
            "missing_costs": charges.count(None), "elapsed_seconds": (max(times)-min(times)).total_seconds()}


def summarize(out, bundle_ids):
    results = []
    for bundle in bundle_ids:
        pcms = read_json(out / f"bundle-{bundle}/purchase_results.json")
        mage = read_json(out / f"mage/bundle-{bundle}/official-result.json")
        if [r["product"] for r in pcms] != list(range(1, len(mage["sub_scores"]) + 1)):
            raise ValueError(f"Incomplete paired results in bundle {bundle}")
        for result, pair in zip(pcms, mage["answer_pairs"], strict=True):
            purchase = result["purchase"]
            if bool(result["passed"]) != bool(purchase and purchase["asin"] == pair[0]):
                raise ValueError(f"PCMS checkout and official target disagree in bundle {bundle}")
        results.append({"bundle": bundle, "pcms": [int(r["passed"]) for r in pcms],
                        "mage": mage["sub_scores"], "pcms_no_purchase": sum(r["purchase"] is None for r in pcms)})

    pcms = lane_totals("pcms", out, results)
    mage = lane_totals("mage", out / "mage", results)
    pcms["no_purchase"] = sum(r["pcms_no_purchase"] for r in results)
    status = read_json(out / "mage/comparison.json")
    mage["no_purchase"] = sum(row["first"]["asin"] is None for bundle in status["rows"].values() for row in bundle.values())
    return {"bundles": results, "pcms": pcms, "mage": mage,
            "accuracy_target_met": pcms["accuracy"] >= mage["accuracy"],
            "cost_target_met": None if pcms["missing_costs"] or mage["missing_costs"] else pcms["known_rub"] <= mage["known_rub"],
            "timing": "first model request through last response in each lane"}


def summarize_pcms(out, rows, experiment):
    bundles = []
    for row in rows:
        bundle = row["id"]
        purchases = read_json(out / f"bundle-{bundle}/purchase_results.json")
        if [p["product"] for p in purchases] != list(range(1, len(row["answers"]) + 1)):
            raise ValueError(f"Incomplete PCMS results in bundle {bundle}")
        scores = []
        for result, answer in zip(purchases, row["answers"], strict=True):
            purchased = result["purchase"]
            correct = bool(purchased and purchased["asin"] == answer["target_asin"])
            if result["passed"] != correct:
                raise ValueError(f"PCMS checkout and official target disagree in bundle {bundle}")
            scores.append(int(correct))
        bundles.append({"bundle": bundle, "pcms": scores,
                        "pcms_no_purchase": sum(p["purchase"] is None for p in purchases)})
    pcms = lane_totals("pcms", out, bundles)
    pcms["no_purchase"] = sum(b["pcms_no_purchase"] for b in bundles)
    report = {"bundles": bundles, "pcms": pcms, "timing": "first model request through last response"}
    flagged = set(experiment.get("flagged_bundles", []))
    if flagged:
        report["flagged_bundles"] = sorted(flagged)
        report["by_label_status"] = breakdown = {}
        for label, marked in (("flagged", True), ("unflagged", False)):
            cohort = [b["pcms"] for b in bundles if (b["bundle"] in flagged) == marked]
            breakdown[label] = {"bundles": len(cohort), "exact_bundles": sum(all(scores) for scores in cohort),
                                "correct": sum(map(sum, cohort)), "products": sum(map(len, cohort))}
    prior = experiment.get("prior_pcms")
    if prior:
        cumulative = {key: pcms[key] + prior[key] for key in prior}
        cumulative["known_rub"] = round(cumulative["known_rub"], 8)
        cumulative["accuracy"] = cumulative["correct"] / cumulative["products"]
        report["cumulative_pcms"] = cumulative
        report["cumulative_bundles"] = experiment["cumulative_bundles"]
        report["origin_runs"] = experiment["origin_runs"]
    return report


def paired_pcms_checkpoint(out, rows, trace, *, allow_retrieval_restart=False, allow_initial_search_replay=False):
    trace.resume()
    scored = {row["id"]: [] for row in rows}
    started = set()
    actions = {}
    initial_searches = {}
    empty_initial_contexts = set()
    backtraces = {row["id"]: 0 for row in rows}
    with trace.timeline.open(encoding="utf-8") as file:
        for event in map(json.loads, file):
            data = event["data"]
            bundle = data.get("bundle")
            if event["title"] == "Product scored":
                scored[bundle].append({key: data[key] for key in ("product", "purchase", "passed", "steps")})
            elif event["title"] in ("Product session started", "Product session restored"):
                started.add((bundle, data["turn"]))
            elif event["title"] == "Decision table operation" and data["turn"] == 0 and data["step"] == 1:
                initial_searches[bundle] = data["binding"]
            elif (event["title"] == "PCMS context delivered to shopping actor"
                  and data["turn"] == 0 and data["step"] == 1 and data["records"] == []):
                empty_initial_contexts.add(bundle)
            elif event["title"] == "WebShop action":
                actions.setdefault((bundle, data["turn"]), []).append(data)
                if str(data["observation"]).startswith("Returned to open product bookmark"):
                    backtraces[bundle] += 1
    for index, row in enumerate(rows):
        bundle = row["id"]
        path = out / f"bundle-{bundle}/purchase_results.json"
        outcomes = read_json(path, [])
        if outcomes != scored[bundle] or [item["product"] for item in outcomes] != list(range(1, len(outcomes)+1)):
            raise ValueError(f"PCMS scores differ from the trace in bundle {bundle}")
        if len(outcomes) == len(row["questions"]):
            continue
        product = (bundle, len(outcomes))
        saved = actions.get(product, [])
        replay = {}
        if product in started:
            if (allow_initial_search_replay and not outcomes and len(saved) == 1
                    and bundle in empty_initial_contexts):
                action = saved[0]
                if (action["step"] == 0 and action["valid"] and action["action"] == "search"
                        and initial_searches.get(bundle) == {"name": "search", "params": action["params"]}):
                    replay = {"saved_actions": saved, "prior_context": {"delivered_ids": []},
                              "replay_initial_search": True}
            if not replay and (not allow_retrieval_restart or saved):
                raise ValueError("This PCMS checkpoint requires replay of an open product")
        checkpoint = {"outcomes": outcomes, "turn": len(outcomes), "replay": replay,
                      "backtraces_left": 5 - backtraces[bundle]}
        return index, checkpoint if outcomes or (out / f"bundle-{bundle}").exists() else None
    return len(rows), None


def run_cohort(args, rows, url, port, storefront, webshop, score_bundle, *, paired=True):
    out = args.out.resolve()
    if not args.resume and ((out / "timeline.jsonl").exists() or (out / "mage").exists()):
        raise FileExistsError("The paired cohort needs an unused run directory")
    args.lab_control = (ROOT / "runs/.concept-lab" / (out.name + ".json")).resolve()
    args.lab_control.parent.mkdir(exist_ok=True, parents=True)
    if not args.lab_control.exists():
        atomic_json(args.lab_control, {"mode": "run", "revision": 0})
    settings = yaml.safe_load((ROOT / "configs/travel.yaml").read_text())["agent"]
    manifest = read_json(out / "manifest.json", {})
    trace = LabTrace(out, args.lab_control)
    start_index, checkpoint = 0, None
    paused_recovery = False
    if args.resume and not paired:
        if manifest.get("lanes") != ["pcms"] or manifest["status"] not in {"failed", "stopped"}:
            raise ValueError("Expected an interrupted PCMS-only cohort")
        if manifest["bundles"] != [row["id"] for row in rows]:
            raise ValueError("Recovery must use the original cohort")
        if manifest["model"] != settings["model"] or manifest["route"] != settings["routing"]:
            raise ValueError("Recovery model or provider route differs from the original run")
        start_index, checkpoint = paired_pcms_checkpoint(
            out, rows, trace, allow_retrieval_restart=True, allow_initial_search_replay=args.decision_table)
        manifest.pop("error", None)
        manifest.pop("pcms_error", None)
    if args.resume and paired:
        mage = read_json(out / "mage/comparison.json")
        command = read_json(args.lab_control)
        cursor = read_json(out / "mage/control-state.json", {})
        paused_recovery = (manifest["pcms_status"] == "complete" and mage["status"] == "running"
                           and command["mode"] == "pause" and cursor.get("status") == "paused"
                           and cursor.get("revision") == command["revision"])
        billing_recovery = (manifest["status"] == "failed" and manifest["pcms_status"] == "failed"
                            and mage["status"] == "failed" and "HTTP 402" in manifest.get("pcms_error", "")
                            and "HTTP 402" in mage.get("error", ""))
        if not (paused_recovery or billing_recovery):
            raise ValueError("Expected a saved MAGE pause with PCMS complete, or a billing interruption")
        if manifest["bundles"] != [row["id"] for row in rows]:
            raise ValueError("Recovery must use the original paired cohort")
        if manifest["model"] != settings["model"] or manifest["route"] != settings["routing"]:
            raise ValueError("Recovery model or provider route differs from the original run")
        start_index, checkpoint = paired_pcms_checkpoint(out, rows, trace)
        if paused_recovery:
            if start_index != len(rows):
                raise ValueError("PCMS does not have all cohort scores")
            manifest["pause_recovery"] = {"bundle": mage["bundle"], "product": mage["product"],
                                          "checkpoint": cursor["checkpoint"]}
        else:
            manifest["billing_recovery"] = {"pcms_error": manifest.pop("pcms_error"),
                                            "mage_error": mage["error"]}
            manifest.pop("error", None)
            manifest["pcms_status"] = "running"
    manifest.update(status="running", kind="webshop", case="Frozen PCMS vs irreversible MAGE" if paired else "PCMS coverage",
                    lanes=["pcms", "mage"] if paired else ["pcms"],
                    actor="upstream-policy-pcms-cycle-recovery", model=settings["model"], route=settings["routing"],
                    bundles=[row["id"] for row in rows], products_per_bundle=len(rows[0]["questions"]),
                    memory_tokens=MEMORY_TOKENS, pcms_read_mode="jev-gap-fill", actor_thinking=False,
                    max_steps=MAX_STEPS, actor_stop=["\nObservation:"], actor_output_limit=512,
                    checkout="irreversible", storefront_seed=PILOT_SEED,
                    author_commit=MAGE_COMMIT, dataset_sha256=SHOPPING_SHA256, catalog_revision=CATALOG_REVISION,
                    source_sha256=sha256(ROOT.joinpath("experiments/concept_subspaces/webshop_pcms_actor.py").read_bytes()).hexdigest(),
                    checkout_source_sha256=sha256(ROOT.joinpath("experiments/concept_subspaces/webshop_checkout.py").read_bytes()).hexdigest(),
                    hypothesis="The PCMS cost advantage observed on the development bundle carries over to unseen bundles at comparable accuracy.",
                    expected_results="At least as many correct products as MAGE at no greater total cost. Report exact bundles, timeouts, elapsed time and cycle redirects.")
    if args.decision_table:
        manifest["actor"] = "pcms-eligibility-table"
    experiment = read_json(out / "experiment.json", {})
    if experiment:
        manifest.update(hypothesis=experiment["hypothesis"], expected_results=experiment["expected"])
        if experiment.get("flagged_bundles"):
            manifest["flagged_bundles"] = experiment["flagged_bundles"]
    atomic_json(out / "manifest.json", manifest)
    message = "Catalog verified. PCMS and MAGE are using separate sessions." if paired else "Catalog verified. PCMS evaluation is running."
    atomic_json(out / "setup.json", {"status": "ready", "message": message})
    if args.resume:
        reason = ("saved pause" if paused_recovery else "billing interruption") if paired else "worker interruption"
        trace.emit("run", f"Restoring WebShop evaluation after {reason}",
                   pcms_bundle=rows[start_index]["id"] if start_index < len(rows) else None,
                   pcms_products_saved=sum(len(row["questions"]) for row in rows[:start_index])
                   + (len(checkpoint["outcomes"]) if checkpoint else 0))
    prior_elapsed = manifest.get("elapsed_seconds", 0) if args.resume and not paired else 0
    start = monotonic()
    pcms_error = None
    with ExitStack() as stack:
        try:
            mage = None
            if paired:
                command = [sys.executable, "-u", "-m", "experiments.concept_subspaces.run_webshop_mage",
                           str(out), "--storefront-port", str(port)]
                if args.resume:
                    command.append("--resume")
                if paused_recovery:
                    command.append("--resume-paused")
                log = stack.enter_context((out / "mage-worker.log").open("ab"))
                mage = stack.enter_context(subprocess.Popen(
                    command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)))
            try:
                for index, row in enumerate(rows[start_index:], start_index):
                    run_actor(args, row, url, storefront, webshop, score_bundle,
                              cohort_manifest=manifest, cohort_trace=trace,
                              checkpoint=checkpoint if index == start_index else None)
            except LabStopped:
                manifest["pcms_status"] = "stopped"
            except Exception as error:
                pcms_error = error
                manifest.update(pcms_status="failed", pcms_error=redact(str(error)))
            else:
                manifest["pcms_status"] = "complete"
            atomic_json(out / "manifest.json", manifest)
            mage_exit = mage.wait() if mage is not None else 0
            mage_status = read_json(out / "mage/comparison.json", {}).get("status") if paired else "complete"
            if pcms_error is not None:
                raise pcms_error
            if mage_exit or mage_status not in {"complete", "stopped"}:
                raise RuntimeError("The MAGE lane ended before all products were evaluated. See mage-worker.log.")
            if manifest["pcms_status"] == "stopped" or mage_status == "stopped":
                manifest["status"] = "stopped"
            else:
                report = summarize(out, manifest["bundles"]) if paired else summarize_pcms(out, rows, experiment)
                if args.resume:
                    report["timing"] += "; elapsed time includes recovery downtime"
                with trace.timeline.open(encoding="utf-8") as file:
                    report["cycle_redirects"] = sum(event["data"].get("next_option") is not None
                                                   for event in map(json.loads, file)
                                                   if event["title"] == "Repeated route without new evidence")
                atomic_json(out / ("paired-comparison.json" if paired else "pcms-summary.json"), report)
                manifest["status"] = "complete"
        except Exception as error:
            manifest.update(status="failed", error=redact(str(error)))
            raise
        finally:
            manifest["elapsed_seconds"] = prior_elapsed + monotonic() - start
            atomic_json(out / "manifest.json", manifest)
