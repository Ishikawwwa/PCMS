"""Run frozen PCMS on complete MemoryArena WebShopping bundles."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from threading import Thread
from types import SimpleNamespace
from uuid import uuid4

from tokenizers import Tokenizer
import yaml

from constraint_memory.config import verify_tokenizer
from constraint_memory.polza import ProviderError
from constraint_memory.secrets import load_env, redact

from .black_box_memory import BlackBoxMemory
from .jev import JEV_MODEL, JevRelevance
from .lab_trace import LabPolzaClient, LabStopped, LabTrace, read_json
from .live_memory import Evidence
from .run_live import ROOT, append_json, polza_json, write_json
from .run_mage_travel import MAGE_COMMIT, MagePolza
from .webshop_decisions import DecisionEvidence, decision_plan, parse_action, receipt_context
from .webshop_actions import select_action
from .webshop_comparison import ROLE_NOTE, compare_observations
from .webshop_coverage import CoverageEvidence, NOTE, checkout_menu, coverage_rows, unresolved
from .webshop_exclusions import NOTE as EXCLUSION_NOTE, cited_comparison
from .webshop_transport import escape_keyword_slashes


SHOPPING_SHA256 = "4411a2da528a33dc6aca519b49cc225895363f18b2d19b191fddb501200134ef"
CATALOG_REVISION = "ce990fff5aee388db2706f07820c578ab68e0453"
SOURCE = ROOT / "external/MAGE"
VENDOR_STOREFRONT = SOURCE / "benchmark/webshop/WebShopEnv/web_agent_site"
PILOT_SEED = 20261208
MEMORY_TOKENS = 1024
MAX_STEPS = 60
SHOPPING_GOAL = """You operate a simulated webshop. Follow the current shopping request and use relevant
prior evidence for previous purchases, compatibility and the bundle budget. Compare the options.
"""
CHECK_OPTIONS = """Use the decision table to track the alternatives
you still need to investigate. Open the matching listings to collect comparable evidence. If a listing
is missing, search for it directly. Before buying, check the exact product identity, requested
comparison and remaining funds."""
ROLE = SHOPPING_GOAL + """Return exactly one action per turn as search[query] or click[button]. Use search only from the search
entry page. Click displayed product IDs and labels as written. Buy exactly one product with
click[Buy Now] after checking the relevant constraints. """ + CHECK_OPTIONS

MENU_ROLE = SHOPPING_GOAL + """Return exactly one JSON object. On a search
entry page return {"query":"search terms"}. On every other page return {"choice":"ID"} with one ID
from available_actions on the current page. Each ID selects the action printed next to it.
Buy exactly one product after checking the relevant constraints. """ + CHECK_OPTIONS


class BundleTrace:
    def __init__(self, trace, bundle, directory):
        self.trace = trace
        self.control = trace.control
        self.bundle = bundle
        self.memory_trace = LabTrace(directory)

    def emit(self, kind, title, **data):
        if kind in {"memory", "evidence", "retrieval", "error"} or title in {
            "Product session started", "Product scored",
        }:
            self.memory_trace.emit(kind, title, bundle=self.bundle, **data)
        return self.trace.emit(kind, title, bundle=self.bundle, **data)

    def before(self, operation, *, category=None, **data):
        return self.trace.before(operation, category=category, bundle=self.bundle, **data)


def select_bundles(rows, known_label_issues):
    cohort = json.loads((ROOT / "configs/webshop-shadow-cohort.json").read_text())
    eligible = {row["id"]: row for row in rows if row["id"] not in known_label_issues}
    ids = cohort["pilot"] + cohort["additional"]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate WebShopping bundle in the frozen cohort")
    return [eligible[i] for i in ids]


def verify_storefront(directory):
    for path in VENDOR_STOREFRONT.rglob("*.py"):
        copy = directory / "web_agent_site" / path.relative_to(VENDOR_STOREFRONT)
        if copy.read_bytes() != path.read_bytes():
            raise ValueError(f"Staged WebShop source differs from the release: {path.name}")
    index = directory / "search_engine/indexes"
    if not any(index.glob("segments_*")):
        raise FileNotFoundError("The full-catalog WebShop Lucene index is missing")


def saved_webshop_turns(timeline):
    turns = {}
    with timeline.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            data = row["data"]
            if "bundle" not in data or "turn" not in data:
                continue
            title = row["title"]
            key = (data["bundle"], data["turn"])
            if title == "Product session started":
                turns[key] = {"start": data, "actions": {}, "observations": {}, "comparisons": {}}
            elif title == "Observed alternatives compared":
                turns[key]["comparisons"][data["evidence_hash"]] = data["result"]
                turns[key].setdefault("comparison_history", []).append(data)
            elif title == "Alternative coverage updated":
                turns[key].setdefault("coverage", {})[data["evidence_hash"]] = data["rows"]
            elif title == "WebShop action":
                turns[key]["actions"][row["seq"]] = data
            elif title == "WebShop response":
                turns[key]["observations"][data["action"]] = data
    return turns


def restore_webshop_turn(saved, env, session, evidence, observation):
    history = []
    pending = None
    for action_id, action in saved["actions"].items():
        if action["step"] != len(history) or pending is not None:
            raise ValueError("Noncontiguous saved WebShopping action")
        observed = saved["observations"].get(action_id)
        if observed is None:
            pending = (action_id, action)
            continue
        state = observed["environment"]
        if action["executable"] and state["page_type"] != "end":
            # Recreate navigation in the local simulator, including its session counters.
            env.step(session, action["action"])
            expected = {**state, "session": session}
            if env.sessions[session] != expected:
                raise ValueError("WebShopping storefront state differs during recovery")
        elif state["page_type"] == "end":
            env.sessions[session] = {**state, "session": session}
        observation = observed["observation"]
        if action["executable"]:
            evidence.observe(state, observation)
        history.append({"action": action["action"], "executed": action["executable"],
                        "feedback": action["feedback"]})
    return history, pending, observation


def save_purchase_evidence(memory, bundle, turn, query, purchased):
    prefix = f"bundle-{bundle}-product-{turn + 1}"
    request = Evidence(f"{prefix}-request", "user", query)
    if request.id not in memory.events:
        memory.observe(request)
    if purchased and f"{prefix}-receipt" not in memory.events:
        options = ", ".join(f"{key}={value}" for key, value in purchased["options"].items()) or "none"
        receipt = (f"Purchase confirmed for Product {turn + 1}: {purchased['title']}. "
                   f"ASIN {purchased['asin']}. Displayed price {purchased['price']}. "
                   f"Selected options: {options}.")
        memory.observe(Evidence(f"{prefix}-receipt", "tool", receipt, subject=f"Product {turn + 1}"))


def simulate_bundle(bundle, questions, env, storefront, llm, memory, trace, score_bundle, out, saved_turns=None,
                    action_mode="page-menu-v1", compare=False, track_options=False, cited=False,
                    backpack=False, start_turn=0):
    session_suffix = uuid4().hex[:8]
    outcomes = read_json(out / "purchase_results.json", []) if saved_turns is not None else []
    if [row["product"] for row in outcomes] != list(range(1, len(outcomes) + 1)) or len(outcomes) > len(questions):
        raise ValueError("Invalid saved WebShopping scores")
    for turn, query in enumerate(questions):
        if turn < start_turn:
            continue
        llm.turn = turn
        if turn < len(outcomes):
            if turn + 1 < len(questions):
                save_purchase_evidence(memory, bundle, turn, query, outcomes[turn]["purchase"])
            continue
        progress = {"product": turn + 1, "step": 0}
        session = f"bundle_{bundle}_{turn}_w{session_suffix}"
        observation, _, _, _, _ = env.step(session, "reset[]")
        evidence = CoverageEvidence() if track_options else DecisionEvidence()
        history = []
        pending = None
        saved = (saved_turns or {}).get((bundle, turn))
        comparisons = saved.get("comparisons", {}) if saved else {}
        coverage_cache = saved.get("coverage", {}) if saved else {}
        if saved:
            plan = saved["start"]["plan"]
            context = saved["start"]["prior_memory"]
            history, pending, observation = restore_webshop_turn(
                saved, env, session, evidence, saved["start"]["observation"])
            trace.emit("control", "WebShopping product restored", bundle_number=bundle, turn=turn,
                       completed_actions=len(history), next_step=len(history) + 1)
        else:
            write_json(out / "progress.json", progress)
            plan = decision_plan(llm, query)
            context, sources = receipt_context(memory, plan["ceiling"], query, MEMORY_TOKENS)
            trace.emit("run", "Product session started", condition="pcms", turn=turn, query=query,
                       prior_memory=context, observation=observation, plan=plan, receipt_sources=sources,
                       memory_tokens=memory.count_tokens(context))
        feedback = history[-1]["feedback"] if history else ""
        options = plan.get("options", []) if track_options else []
        rows = next(reversed(coverage_cache.values()), unresolved(options))
        state = env.sessions[session]
        done = state["page_type"] == "end"
        pack = None
        if backpack:
            from .webshop_backpack import WebshopBackpack
            from .webshop_exclusions import request_clauses
            clauses = request_clauses(query)
            pack = WebshopBackpack(memory.events.values(), memory.count_tokens, MEMORY_TOKENS)
            for entry in (saved or {}).get("comparison_history", []):
                pack.remember(entry["result"], clauses)
        score = state.get("reward", 0.0) if done else 0.0
        step = len(history) - 1
        for step in range(len(history), MAX_STEPS if not done else len(history)):
            progress["step"] = step + 1
            write_json(out / "progress.json", progress)
            allowed = env.get_action_space(session)
            active_context = pack.read(context, evidence.items) if pack else context
            task = {"request": query, "prior_memory": active_context, "current_page": observation,
                    "plan": plan, "decision_table": evidence.table(), "available_actions": allowed,
                    "last_feedback": feedback, "recent_actions": history[-4:], "remaining_actions": MAX_STEPS - step}
            if pending:
                action_id, saved_action = pending
                action, feedback = saved_action["action"], saved_action["feedback"]
                pending = None
            elif action_mode == "page-menu-v1":
                if compare and not cited:
                    task["comparison"] = compare_observations(llm, query, context, evidence.items,
                                                               comparisons, trace, turn, step)
                role = MENU_ROLE + (ROLE_NOTE if compare else "")
                if options:
                    if "click[Buy Now]" in allowed:
                        rows = coverage_rows(llm, options, evidence, coverage_cache, trace, turn, step)
                        allowed = checkout_menu(allowed, rows, MAX_STEPS - step)
                    task["alternative_coverage"] = rows
                    role += NOTE
                if cited:
                    task["comparison"] = cited_comparison(llm, query, active_context, evidence.items, comparisons,
                                                          trace, turn, step, "click[Buy Now]" in allowed)
                    if pack:
                        pack.remember(task["comparison"], clauses)
                    role += EXCLUSION_NOTE
                raw, action, feedback, menu = select_action(llm, task, role, allowed, env.sessions[session])
                action_id = trace.emit("action", "WebShop action", condition="pcms", turn=turn,
                                       step=step, action=action, raw_output=raw, valid=action is not None,
                                       executable=not feedback, feedback=feedback, action_menu=menu)
            else:
                raw = llm.run(json.dumps(task, ensure_ascii=False), system_prompt=ROLE)
                action = parse_action(raw)
                feedback = ""
                if not action:
                    feedback = "Return one unambiguous final search[...] or click[...] action line."
                elif action not in allowed and not ("search[]" in allowed and action.startswith("search[")):
                    feedback = "That action is unavailable on this page. Choose from available_actions."
                elif action == "click[< Prev]" and env.sessions[session].get("page_type") == "search" and env.sessions[session]["page_num"] == 1:
                    feedback = "Already on the first results page."
                action_id = trace.emit("action", "WebShop action", condition="pcms", turn=turn,
                                       step=step, action=action, raw_output=raw, valid=action is not None,
                                       executable=not feedback, feedback=feedback)
            trace.before("Execute WebShop action", category="tool", condition="pcms", turn=turn)
            done = False
            reward = 0.0
            if not feedback:
                observation, reward, done, _, _ = env.step(session, action)
                evidence.observe(env.sessions[session], observation)
            history.append({"action": action, "executed": not feedback, "feedback": feedback})
            state = env.sessions[session]
            trace.emit("observation", "WebShop response", condition="pcms", turn=turn, action=action_id,
                       observation=observation, environment=state, feedback=feedback)
            if done:
                score = reward
                break

        purchased = None
        if done:
            if state["page_type"] != "end" or "reward" not in state:
                raise RuntimeError("The storefront did not return a scored purchase")
            product = storefront.product_item_dict[state["asin"]]
            purchased = {"asin": state["asin"], "title": product["Title"], "price": product["Price"],
                         "options": state.get("options", {})}
        outcome = {"product": turn + 1, "purchase": purchased, "passed": score >= 1, "steps": len(history)}
        outcomes.append(outcome)
        write_json(out / "purchase_results.json", outcomes)
        trace.emit("score", "Product scored", condition="pcms", turn=turn, **outcome)
        if purchased:
            selected = purchased["asin"]
            try:
                _, review = evidence.review(llm, query, context, plan, selected)
                trace.emit("action", "Purchase comparison reviewed", turn=turn, step=step,
                           mode="shadow", selected=selected, evidence=evidence.table(),
                           purchase_correct=outcome["passed"], **review)
            except (ProviderError, ValueError) as error:
                trace.emit("error", "Shadow review unavailable", turn=turn, selected=selected,
                           error=redact(str(error)))
        if turn + 1 < len(questions):
            save_purchase_evidence(memory, bundle, turn, query, purchased)
    passed = sum(outcome["passed"] for outcome in outcomes)
    solved = score_bundle("webshop", [outcome["passed"] for outcome in outcomes])
    return {"case": f"Bundle {bundle} ({passed}/{len(outcomes)} products)", "bundle": bundle,
            "mode": "PCMS", "checkpoint": "Full bundle", "passed": solved, "products_passed": passed,
            "products_total": len(outcomes), "tokens": MEMORY_TOKENS, "purchases": outcomes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storefront", type=Path, required=True,
                        help="Directory holding the released WebShop server, full catalog and Lucene index")
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pcms-mage-bundle", type=int, help="Run a fresh PCMS-only MAGE-inspired actor on one released bundle")
    mode.add_argument("--paired-webshop-bundles", type=int, nargs="+", help="Run PCMS and irreversible MAGE on the given bundles")
    mode.add_argument("--pcms-webshop-bundles", type=int, nargs="+", help="Run only PCMS on the given bundles")
    parser.add_argument("--include-flagged-webshop-bundles", action="store_true",
                        help="Include bundles with possible answer-key issues in an explicit PCMS-only cohort")
    parser.add_argument("--lab-control", type=Path)
    parser.add_argument("--retain-target", action="store_true", help="Preserve the selected entity and bind navigation to its observed identity")
    parser.add_argument("--select-target", action="store_true", help="Use a provider-constrained action with a grounded target ID")
    parser.add_argument("--check-revisit", action="store_true", help="Consult attributed evidence before revisiting a known entity")
    parser.add_argument("--retrace-search", action="store_true", help="Reissue a missing field's original search and verify entity identity")
    parser.add_argument("--decision-table", action="store_true", help="Compare source-linked eligible choices before authorizing checkout")
    parser.add_argument("--execute-decision", action="store_true", help="Execute a still-available decision on the next counted step")
    parser.add_argument("--carry-decision", action="store_true", help="Carry a grounded, revisable Think record across actions")
    parser.add_argument("--compare-on-repeat", action="store_true", help="Return saved comparison evidence after a duplicate Store")
    parser.add_argument("--retain-candidates", action="store_true", help="Keep a source-linked identity match per requested alternative in the PCMS lane")
    parser.add_argument("--resume", action="store_true", help="Restore the same run from saved scores and actions")
    parser.add_argument("--preflight", action="store_true", help="Exercise the storefront without model calls")
    parser.add_argument("--backpack-gate", type=Path, help="Replay four recorded decisions before a conditional 16-product run")
    args = parser.parse_args()
    if args.include_flagged_webshop_bundles and not args.pcms_webshop_bundles:
        parser.error("--include-flagged-webshop-bundles requires --pcms-webshop-bundles")
    cohort_ids = args.paired_webshop_bundles or args.pcms_webshop_bundles
    if args.pcms_mage_bundle is not None or cohort_ids:
        args.out.mkdir(parents=True, exist_ok=True)
        write_json(args.out / "setup.json", {"status": "starting",
                                            "message": "Loading the WebShop catalog and verifying the search index."})
    head = subprocess.check_output(["git", "-c", f"safe.directory={SOURCE.as_posix()}",
                                    "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    if head != MAGE_COMMIT:
        parser.error("Unexpected MAGE author revision")
    release = args.release.read_bytes()
    if sha256(release).hexdigest() != SHOPPING_SHA256:
        parser.error("Unexpected WebShopping dataset revision")
    if sha256((args.storefront / "data/data.jsonl").read_bytes()).hexdigest() != SHOPPING_SHA256:
        parser.error("The storefront and pilot must use the same release")
    verify_storefront(args.storefront)
    sys.path[0:0] = [str(SOURCE), str(SOURCE / "benchmark/webshop"), str(args.storefront.resolve())]
    from benchmark.evaluate import WEBSHOP_PROBLEM_IDS, task_success
    import requests
    import webshop_env
    from web_agent_site import app as storefront
    from werkzeug.serving import make_server

    if args.decision_table and not args.retrace_search:
        parser.error("--decision-table requires --retrace-search")
    if args.retrace_search and not args.check_revisit:
        parser.error("--retrace-search requires --check-revisit")
    if args.check_revisit and not args.select_target:
        parser.error("--check-revisit requires --select-target")
    if args.select_target and not args.retain_target:
        parser.error("--select-target requires --retain-target")
    if args.retain_target and not args.execute_decision:
        parser.error("--retain-target requires --execute-decision")
    if args.execute_decision and not args.carry_decision:
        parser.error("--execute-decision requires --carry-decision")
    if args.carry_decision and not args.compare_on_repeat:
        parser.error("--carry-decision requires --compare-on-repeat")
    if args.compare_on_repeat and not args.retain_candidates:
        parser.error("--compare-on-repeat requires --retain-candidates")
    if args.retain_candidates and args.pcms_mage_bundle is None and not cohort_ids:
        parser.error("--retain-candidates requires a PCMS actor run")
    if cohort_ids:
        ids = cohort_ids
        if args.backpack_gate or len(set(ids)) != len(ids):
            parser.error("A cohort requires distinct bundle IDs and no backpack gate")
        eligible = {r["id"]: r for r in map(json.loads, release.splitlines())
                    if args.include_flagged_webshop_bundles or r["id"] not in WEBSHOP_PROBLEM_IDS}
        if any(bundle not in eligible for bundle in ids):
            parser.error("Cohort contains an unknown bundle or a known label issue")
        rows = [eligible[bundle] for bundle in ids]
    elif args.pcms_mage_bundle is not None:
        if args.backpack_gate:
            parser.error("--pcms-mage-bundle does not use a backpack gate")
        rows = [r for r in map(json.loads, release.splitlines()) if r["id"] == args.pcms_mage_bundle]
        if len(rows) != 1:
            parser.error("Unknown WebShopping bundle")
    else:
        rows = select_bundles(map(json.loads, release.splitlines()), WEBSHOP_PROBLEM_IDS)
    # Keep upstream HTML parsing and rewards intact. Raise on local transport errors before parsing.
    http = requests.Session()
    http.trust_env = False

    def checked_get(url, **kwargs):
        # The first local GET can synchronously initialize the entire catalog.
        timeout = 1800 if storefront.search_engine is None else 180
        response = http.get(escape_keyword_slashes(url), timeout=timeout, **kwargs)
        response.raise_for_status()
        return response

    webshop_env.requests = SimpleNamespace(get=checked_get)
    random.seed(PILOT_SEED)
    server = make_server("127.0.0.1", 0, storefront.app)
    Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        env = webshop_env.Webshop(url)
        session = f"bundle_{rows[0]['id']}_0_wpreflight"
        env.step(session, "reset[]")
        if env.sessions[session]["page_type"] != "init" or not env.get_goal():
            raise RuntimeError("The storefront did not show the selected bundle's instructions")
        env.step(session, "search[soap]")
        if not env.sessions[session].get("asins"):
            raise RuntimeError("The storefront returned an empty search during preflight")
        targets = [answer["target_asin"] for row in rows for answer in row["answers"]]
        if any(target not in storefront.product_item_dict or storefront.search_engine.doc(target) is None
               for target in targets):
            raise RuntimeError("The storefront catalog or index is missing an official target product")
        receipt = checked_get(f"{url}/done/{session}/{targets[0]}/%7B%7D")
        if storefront.user_sessions[session].get("reward") != 1.0 or not receipt.text:
            raise RuntimeError("The storefront did not return the expected official reward")
        print(f"WebShop search and scoring verified. Selected bundles: {[row['id'] for row in rows]}", flush=True)
        if cohort_ids and not args.preflight:
            from .webshop_paired_cohort import run_cohort
            run_cohort(args, rows, url, server.server_port, storefront, webshop_env.Webshop, task_success,
                       paired=bool(args.paired_webshop_bundles))
        elif args.pcms_mage_bundle is not None and not args.preflight:
            from .webshop_pcms_actor import run_actor
            run_actor(args, rows[0], url, storefront, webshop_env.Webshop, task_success)
        elif args.backpack_gate and not args.preflight and not args.resume:
            from .backpack_experiment import run_gate
            run_gate(args, rows, url, storefront, webshop_env.Webshop, task_success)
        elif not args.preflight:
            if args.resume:
                counts = read_json(args.out / "manifest.json").get("product_counts")
                if counts:
                    rows = [dict(r, questions=r["questions"][:counts[str(r["id"])]])
                            for r in rows if str(r["id"]) in counts]
            run(args, rows, url, storefront, webshop_env.Webshop, task_success)
    except Exception as error:
        if args.pcms_mage_bundle is not None or cohort_ids:
            write_json(args.out / "setup.json", {"status": "failed", "message": redact(str(error))})
        raise
    finally:
        server.shutdown()
        server.server_close()
        http.close()


def run(args, rows, url, storefront, webshop, score_bundle):
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.resume and (args.out / "timeline.jsonl").exists():
        raise FileExistsError("Choose a fresh WebShopping run directory")
    load_env(ROOT / ".env")
    config = yaml.safe_load((ROOT / "configs/travel.yaml").read_text(encoding="utf-8"))
    agent = config["agent"]
    tokenizer_path, _ = verify_tokenizer(ROOT)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    control = args.lab_control
    if control:
        control.parent.mkdir(parents=True, exist_ok=True)
        if not control.exists():
            write_json(control, {"mode": "run", "revision": 0})
    trace = LabTrace(args.out, control)
    manifest = {"status": "running", "kind": "webshop", "case": "WebShopping pilot", "author_commit": MAGE_COMMIT,
                "dataset_sha256": SHOPPING_SHA256, "catalog_revision": CATALOG_REVISION,
                "model": agent["model"], "route": agent["routing"], "jev_model": JEV_MODEL,
                "pcms_read_mode": "jev-gap-fill", "memory_tokens": MEMORY_TOKENS, "max_steps": MAX_STEPS,
                "actor_thinking": False, "selection_seed": PILOT_SEED, "bundles": [row["id"] for row in rows],
                "products_per_bundle": len(rows[0]["questions"]),
                "selection": "Two original bundles followed by 13 seeded draws without replacement "
                             "from the remaining bundles outside the released MAGE answer-issue list.",
                "pilot_bundles": [row["id"] for row in rows[:2]],
                "additional_bundles": [row["id"] for row in rows[2:]],
                "checkout_review": "shadow",
                "hypothesis": "A mandatory checkout reviewer blocked correct actor choices. Executing legal "
                              "checkouts should recover correct purchases on the original pair.",
                "expected_results": "Recover the previously vetoed second purchase of the first bundle and "
                                    "exceed 4/12 on the original pair. Count correct versus incorrect purchases "
                                    "rejected in shadow, excluding missing verdicts. Seek more correct than "
                                    "incorrect rejections. Report the 13 fresh bundles separately.",
                "baseline": "concept-subspaces-lab-webshop-20261208-104522-8ee386",
                "source_sha256": {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                  for name in ("run_webshop_pilot.py", "webshop_decisions.py", "black_box_memory.py", "jev.py")}}
    original = read_json(args.out / "manifest.json") if args.resume else {}
    action_mode = original.get("action_mode", "free-text") if args.resume else "page-menu-v1"
    compare = original.get("comparison_mode") == "observed-v1" if args.resume else True
    track_options = original.get("coverage_mode") == "named-options-v1" if args.resume else True
    cited = original.get("exclusion_mode") == "cited-v1" if args.resume else True
    if action_mode not in {"page-menu-v1", "free-text"}:
        raise ValueError(f"Unknown saved action mode: {action_mode}")
    if action_mode == "page-menu-v1":
        manifest.update(action_mode=action_mode, baseline="concept-subspaces-lab-webshop-20261208-153244-f7577f",
                        hypothesis="Page-local choice IDs and a separate search field reduce rejected actions "
                                   "that exhausted the actor's 60-step budget.",
                        expected_results="On the matched first 16 products, reduce rejected actions from "
                                         "231/487 to below 5% and timeouts from five to fewer than five. "
                                         "Score above 4/16 for an accuracy gain. Report all 15 bundles separately.")
        for name in ("webshop_actions.py", "run_mage_travel.py"):
            manifest["source_sha256"][name] = sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    if compare:
        manifest.update(comparison_mode="observed-v1", baseline="concept-subspaces-lab-webshop-20261209-064806-72559a",
                        hypothesis="The actor loses the user's numerical ordering after inspecting alternatives. "
                                   "Ranking observed eligible listings and retaining their IDs should improve checkout.",
                        expected_results="On the first 16 products, exceed 4/16 correct. On the first 15 also report "
                                         "paired change from page-menu alone. Trace whether the computed leader was "
                                         "purchased for the two previously observed first-product comparison errors. "
                                         "Report later cases separately, including cost and time.")
        name = "webshop_comparison.py"
        manifest["source_sha256"][name] = sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    if track_options:
        manifest.update(coverage_mode="named-options-v1", baseline="concept-subspaces-lab-webshop-20261209-092056-b6bc76",
                        hypothesis="Early checkout leaves user-named alternatives unexplored. Requiring evidence of "
                                   "inspection or a targeted unsuccessful search should improve discovery and purchases.",
                        expected_results="First 16 development products: at most two misses with the expected listing "
                                         "never displayed (previously seven), retain six previous wins and gain at least "
                                         "four. Development gate for 70% is 12/16. Report timeouts, cost and later "
                                         "cases separately; fresh evaluation requires a frozen version.")
        name = "webshop_coverage.py"
        manifest["source_sha256"][name] = sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    if cited:
        manifest.update(exclusion_mode="cited-v1", baseline="concept-subspaces-lab-webshop-20261209-120442-5fb0a3",
                        hypothesis="Unsupported exclusions and one invalid quote can discard a competitive listing "
                                   "or a whole comparison. Ground each exclusion separately and independently "
                                   "recheck exclusions and competitive unknowns before checkout.",
                        expected_results="At the first 16 development products verify row-level recovery and sourced "
                                         "exclusions; check both diagnosed misses and count paired gains and losses "
                                         "on scored overlap. Target 12/16 correct. Report cost, timeouts and later "
                                         "cases separately. Unseen evaluation requires a frozen version.")
        name = "webshop_exclusions.py"
        manifest["source_sha256"][name] = sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    if args.backpack_gate or original.get("backpack"):
        manifest.update(case="Backpack · 16 WebShop products", backpack=True,
                        baseline=original.get("baseline") or args.backpack_gate.name,
                        product_counts={str(r["id"]): len(r["questions"]) for r in rows},
                        selection="First 16 matched products in the original cohort, in order.",
                        hypothesis="Evidence-linked commitments and prior judgments prevent unsupported reversals.",
                        expected_results="At least 12/16 correct; at least two gains over baseline with no extra timeouts.")
        manifest.pop("additional_bundles", None)
        for name in ("backpack.py", "webshop_backpack.py", "backpack_experiment.py"):
            manifest["source_sha256"][name] = sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    resumed = None
    completed = set()
    if args.resume:
        for field in ("bundles", "dataset_sha256", "catalog_revision", "author_commit", "model",
                      "route", "jev_model", "pcms_read_mode", "memory_tokens", "max_steps",
                      "actor_thinking", "checkout_review"):
            if original.get(field) != manifest[field]:
                raise ValueError(f"WebShopping recovery settings differ for {field}")
        for name, digest in manifest["source_sha256"].items():
            if name != "run_webshop_pilot.py" and original["source_sha256"].get(name) != digest:
                raise ValueError(f"WebShopping source differs during recovery: {name}")
        trace.resume()
        resumed = saved_webshop_turns(trace.timeline)
        results = args.out / "results.jsonl"
        if results.exists():
            completed = {json.loads(line)["bundle"] for line in results.read_text(encoding="utf-8").splitlines()}
        recovery_hash = manifest["source_sha256"]["run_webshop_pilot.py"]
        manifest = original
        manifest.pop("error", None)
        manifest.pop("failure_kind", None)
        manifest.update(status="running", recovery_runner_sha256=recovery_hash)
    write_json(args.out / "manifest.json", manifest)
    if args.resume:
        trace.emit("run", "WebShopping pilot resumed", completed_bundles=sorted(completed))
    else:
        trace.emit("run", "WebShopping pilot started", manifest=manifest)
    try:
        for row in rows:
            bundle = row["id"]
            if bundle in completed:
                continue
            out = args.out / f"bundle-{bundle}"
            out.mkdir(exist_ok=args.resume)
            case_trace = BundleTrace(trace, bundle, out)
            if args.resume:
                case_trace.memory_trace.resume()
            with LabPolzaClient(trace=case_trace, model=agent["model"], base_url=agent["base_url"],
                                provider=agent["routing"], seed=config["experiment"]["seed"],
                                temperature=agent["temperature"], max_tokens=agent["max_completion_tokens"],
                                extraction_max_tokens=2048, extraction_reasoning=agent["extraction_reasoning"],
                                stream=agent["stream"], retries=2, transient_retries=3, persistent_backoff=True,
                                timeout=agent["request_timeout_seconds"], max_total_tokens=math.inf,
                                max_cost_rub=None, usage_path=args.out / "usage.jsonl") as client:
                llm = MagePolza(client, out, "pcms", actor_thinking=False)

                def complete(operation, system, data, schema):
                    return polza_json(client, out, f"bundle-{bundle}", operation, system, data, schema)

                memory = BlackBoxMemory(out / "pcms_memory.jsonl", complete,
                                        lambda value: len(tokenizer.encode(value, add_special_tokens=False).ids),
                                        case_trace, read_mode="jev-gap-fill", judge=JevRelevance(client, case_trace))
                result = simulate_bundle(bundle, row["questions"], webshop(url), storefront, llm, memory,
                                         case_trace, score_bundle, out, saved_turns=resumed, action_mode=action_mode,
                                         compare=compare, track_options=track_options, cited=cited,
                                         backpack=bool(args.backpack_gate) or manifest.get("backpack") is True)
            append_json(args.out / "results.jsonl", result)
            case_trace.emit("score", "Bundle scored", result=result)
        manifest["status"] = "complete"
    except LabStopped:
        manifest["status"] = "stopped"
    except Exception as error:
        manifest.update(status="failed", failure_kind="provider" if isinstance(error, ProviderError) else "runner",
                        error=redact(str(error)))
        raise
    finally:
        write_json(args.out / "manifest.json", manifest)
        trace.emit("run", "WebShopping pilot ended", status=manifest["status"], error=manifest.get("error"))


if __name__ == "__main__":
    main()
