"""Loopback-only browser console for the Polza concept-memory experiments."""

import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import subprocess
import sys
from threading import RLock, Thread
from urllib.parse import parse_qs, urlsplit
import webbrowser

from constraint_memory.secrets import load_env, redact

from .black_box_memory import READ_MODES
from .lab_trace import atomic_json, read_json
from .run_live import ROOT
from .run_travel_benchmark import ARMS, reconcile_saved_scores, summarize


UI = Path(__file__).with_name("lab_ui")
RUN_ID = re.compile(r"concept-subspaces-[a-z0-9-]+\Z")
SHOPPING = ROOT / "tmp/concept-subspaces-shopping-release.jsonl"
WEBSHOP_SETUP = ROOT / "tmp/webshop-pilot"
WEBSHOP_CATALOG_BYTES = 5_479_720_229
TRAVEL = ROOT / "data/hidden/memoryarena_travel.jsonl"
TRAIN = ROOT / "tmp/concept-subspaces-travel-train.csv"
TEXT_SUFFIXES = {".log", ".json", ".jsonl", ".txt"}
FILE_PAGE = 256 * 1024
TERMINAL = {"complete", "failed", "stopped", "terminated", "blocked"}
BREAKPOINTS = {"model", "memory", "retrieval", "tool", "score", "arm"}


class Conflict(ValueError):
    pass


def integer(value, name, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer from {minimum} to {maximum}")
    return value


def webshop_catalog_progress():
    data = WEBSHOP_SETUP / "data"
    catalog = data / "items_shuffle.json"
    assembled = catalog.stat().st_size if catalog.is_file() else 0
    unmerged = 0
    for path in (data / "catalog-parts").glob("*.part"):
        match = re.fullmatch(r"(\d+)-(\d+)\.part", path.name)
        if not match:
            continue
        start, end = map(int, match.groups())
        try:
            received = min(start + path.stat().st_size, end + 1)
        except FileNotFoundError:
            continue
        unmerged += max(0, received - max(start, assembled))
    return {"bytes": min(assembled + unmerged, WEBSHOP_CATALOG_BYTES), "assembled": assembled,
            "total": WEBSHOP_CATALOG_BYTES}


class Runs:
    def __init__(self, directory):
        self.directory = directory.resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.controls = self.directory / ".concept-lab"
        self.controls.mkdir(exist_ok=True)
        self.children = {}
        self.forced = set()
        self.lock = RLock()

    def folder(self, run):
        if not isinstance(run, str) or not RUN_ID.fullmatch(run):
            raise FileNotFoundError("Unknown run")
        candidate = (self.directory / run).resolve()
        if candidate.parent != self.directory or (not candidate.is_dir() and run not in self.children):
            raise FileNotFoundError("Unknown run")
        return candidate

    def control_path(self, run):
        return self.controls / f"{run}.json"

    def recover(self, run):
        folder = self.folder(run)
        manifest = read_json(folder / "manifest.json", {})
        if manifest.get("benchmark") != "travel" or manifest.get("status") not in {"running", "failed", "stopped", "terminated"}:
            raise Conflict("Choose an interrupted travel benchmark")
        options = {
            "experiment": "benchmark",
            "memory_tokens": manifest["memory_tokens"],
            "max_steps": manifest["max_steps"],
            "thinking": manifest["actor_thinking"],
            "workers": manifest["workers"],
            "pcms_only": manifest["conditions"] == ["pcms"],
            "pcms_checklist": manifest.get("pcms_checklist", False),
            "pcms_empty_search_feedback": manifest.get("pcms_empty_search_feedback", False),
            "pcms_read_mode": manifest.get("pcms_read_mode", "raw"),
            "repair_checks_only": manifest["partition"] == "repair-checks",
            "verify_repair_first": bool(manifest["repair_check_groups"]),
        }
        if manifest["partition"] == "selected":
            options["groups"] = [row["group"] for row in self.benchmark(run)["groups"]]
        return self.launch(options, recover=run)

    def launch(self, options, *, recover=None):
        if not isinstance(options, dict):
            raise ValueError("Expected run options")
        experiment = options.get("experiment")
        if experiment == "webshop":
            return self.launch_webshop()
        memory_tokens = integer(options.get("memory_tokens"), "Memory tokens", 1, 4096)
        if experiment in {"shopping", "travel"}:
            module = "run_live"
            args = ["--case", experiment]
            if experiment == "shopping":
                if not SHOPPING.is_file():
                    raise ValueError("The pinned shopping release file is missing. See the setup instructions.")
                args += ["--shopping-release", str(SHOPPING)]
        elif experiment in {"paired", "benchmark"}:
            max_steps = integer(options.get("max_steps"), "Action limit", 1, 100)
            thinking = options.get("thinking")
            if type(thinking) is not bool:
                raise ValueError("Choose an actor reasoning setting")
            if not (TRAVEL.is_file() and TRAIN.is_file() and (ROOT / "external/MAGE/benchmark/travelplan").is_dir()):
                raise ValueError("The pinned MAGE source or travel inputs are missing. See the setup instructions.")
            args = ["--max-steps", str(max_steps), "--travel-release", str(TRAVEL), "--train-csv", str(TRAIN)]
            if experiment == "benchmark":
                module = "run_travel_benchmark"
                args += ["--workers", str(integer(options.get("workers", 8), "Workers", 1, 16))]
                read_mode = options.get("pcms_read_mode", "raw")
                if read_mode not in READ_MODES:
                    raise ValueError("Unknown PCMS read mode")
                args += ["--pcms-read-mode", read_mode]
                if options.get("pcms_only") is True:
                    args.append("--pcms-only")
                if options.get("pcms_checklist") is True:
                    args.append("--pcms-checklist")
                if options.get("pcms_empty_search_feedback") is True:
                    args.append("--pcms-empty-search-feedback")
                if options.get("verify_repair_first") is True:
                    args.append("--verify-repair-first")
                if options.get("repair_checks_only") is True:
                    args.append("--repair-checks-only")
                if "groups" in options:
                    groups = options["groups"]
                    if not isinstance(groups, list) or not groups:
                        raise ValueError("Choose at least one group")
                    args.extend(["--groups", *(str(integer(group, "Group", 1, 270)) for group in groups)])
                if thinking:
                    args.append("--actor-thinking")
            else:
                module = "run_mage_travel"
                args.append("--black-box-memory")
                group = integer(options.get("group"), "Development group", 1, 270)
                if group not in self.groups():
                    raise ValueError("Select a development group")
                args += ["--group", str(group), "--actor-thinking" if thinking else "--no-actor-thinking"]
                if options.get("turns") is not None:
                    args += ["--turns", str(integer(options["turns"], "Traveler limit", 1, 20))]
        else:
            raise ValueError("Choose an experiment")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        run = recover or f"concept-subspaces-lab-{experiment}-{stamp}-{secrets.token_hex(3)}"
        if recover:
            args.append("--recover")
        out = self.directory / run
        control = self.control_path(run)
        command = [sys.executable, "-X", "utf8", "-m", f"experiments.concept_subspaces.{module}", *args,
                   "--memory-tokens", str(memory_tokens), "--out", str(out), "--lab-control", str(control)]
        with self.lock:
            if run in self.children and self.children[run].poll() is None:
                raise Conflict("This benchmark already has a supervisor")
            revision = read_json(control, {}).get("revision", 0) + 1 if recover else 0
            atomic_json(control, {"mode": "run" if recover else "pause", "revision": revision})
            with (self.controls / f"{run}.log").open("ab" if recover else "wb") as log:
                process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT,
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.children[run] = process
        return run

    def launch_search(self, run, task_ids=None, candidate_check=False, replay_from=None, competing=False, historical=False, progress_from=None, contradiction_review=False, epistemic=False, independent_clues=False, candidate_memory=False, multihop=False, semantic=False, linked_recall=False, concept_sets=False, relational_sets=False, overlap=False, memberships_first=False, entity_subspaces=False, persistent_subspaces=False, constraint_retrieval=False, efficient_indexing=False, matrix_from=None, matrix_gate=None, evidence_challenge=False, independent_answers=False, entity_discovery=False, role_interpretations=False, adaptive_intersections=False, independent_entities=False, corroborated_answers=False, constraint_pairs_from=None, supported_constraints=False, linked_fields_from=None, fresh_linked_from=None, leads_from=None, passed_screen=None, coverage_from=None, stability_from=None, rival_from=None, intersection_from=None, decision_gate=None, batch_from=None):
        if not RUN_ID.fullmatch(run) or not run.startswith("concept-subspaces-lab-websearch-"):
            raise ValueError("Invalid Web Search run ID")
        out = self.directory / run
        out.mkdir(exist_ok=True)
        self.folder(run)
        with self.lock:
            if any("-lab-websearch-" in key and proc.poll() is None for key, proc in self.children.items()):
                raise Conflict("Search is already running")
            manifest = read_json(out / "manifest.json", {})
            if manifest and (manifest.get("kind") != "websearch" or manifest["status"] == "complete"):
                raise Conflict("Expected an unfinished Web Search run")
            options = []
            if replay_from:
                options.extend(["--replay-from", replay_from])
            if competing:
                options.append("--competing")
            if historical:
                options.append("--historical")
            if progress_from:
                options.extend(["--progress-from", progress_from])
            if contradiction_review:
                options.append("--contradiction-review")
            if epistemic:
                options.append("--epistemic")
            if independent_clues:
                options.append("--independent-clues")
            if candidate_memory:
                options.append("--candidate-memory")
            if multihop:
                options.append("--multihop")
            if semantic:
                options.append("--semantic")
            if linked_recall:
                options.append("--linked-recall")
            if concept_sets:
                options.append("--concept-sets")
            if relational_sets:
                options.append("--relational-sets")
            if overlap:
                options.append("--overlap")
            if memberships_first:
                options.append("--memberships-first")
            if entity_subspaces:
                options.append("--entity-subspaces")
            if persistent_subspaces:
                options.append("--persistent-subspaces")
            if constraint_retrieval:
                options.append("--constraint-retrieval")
            if efficient_indexing:
                options.append("--efficient-indexing")
            if candidate_check:
                options.append("--candidate-check")
            if task_ids:
                options.extend(["--task-ids", *map(str, task_ids)])
            module = "experiments.concept_subspaces.run_websearch"
            if supported_constraints and not constraint_pairs_from:
                raise ValueError("Supported constraints require a matched pair screen")
            if (passed_screen or coverage_from) and not leads_from:
                raise ValueError("A passed screen requires an unread-source trial")
            if batch_from:
                if (not task_ids or options != ["--task-ids", *map(str, task_ids)]
                        or any((intersection_from, decision_gate, stability_from, rival_from,
                                leads_from, matrix_from, matrix_gate, fresh_linked_from,
                                constraint_pairs_from, linked_fields_from))):
                    raise ValueError("Provide only fresh task IDs and the frozen batch reference")
                module = ("experiments.concept_subspaces.run_search_batch" if len(task_ids) == 11
                          else "experiments.concept_subspaces.run_search_release")
                options.extend(["--batch-from", batch_from])
            elif intersection_from:
                if (not task_ids or len(task_ids) != 1
                        or options != ["--task-ids", str(task_ids[0])]
                        or any((stability_from, rival_from, leads_from, matrix_from, matrix_gate,
                                coverage_from, passed_screen, fresh_linked_from, linked_fields_from))):
                    raise ValueError("Provide one decision task and the completed control")
                module = "experiments.concept_subspaces.run_preview_intersection"
                options.extend(["--intersection-from", intersection_from])
                if decision_gate:
                    options.extend(["--decision-gate", decision_gate])
            elif stability_from or rival_from:
                count = 1 if rival_from else 3
                if stability_from and rival_from:
                    raise ValueError("Choose only one fresh protocol")
                if not task_ids or len(task_ids) != count or options != ["--task-ids", *map(str, task_ids)] or any((
                        matrix_from, matrix_gate, evidence_challenge, independent_answers, entity_discovery,
                        role_interpretations, adaptive_intersections, independent_entities, corroborated_answers,
                        constraint_pairs_from, supported_constraints, linked_fields_from, fresh_linked_from,
                        leads_from, passed_screen, coverage_from)):
                    raise ValueError(f"Provide {count} first-wave task ID(s) and a fresh control only")
                module = ("experiments.concept_subspaces.run_search_rival" if rival_from
                          else "experiments.concept_subspaces.run_search_stability")
                options.extend(["--rival-from", rival_from] if rival_from else ["--stability-from", stability_from])
            elif leads_from:
                if not task_ids or len(task_ids) != 2 or options != ["--task-ids", *map(str, task_ids)] or any((
                        matrix_from, matrix_gate, evidence_challenge, independent_answers, entity_discovery,
                        role_interpretations, adaptive_intersections, independent_entities, corroborated_answers,
                        constraint_pairs_from, supported_constraints, linked_fields_from, fresh_linked_from)):
                    raise ValueError("Use two missed task IDs and a fresh control for the unread-source trial")
                module = "experiments.concept_subspaces.run_constraint_leads"
                options.extend(["--leads-from", leads_from])
                if coverage_from:
                    options.extend(["--coverage-from", coverage_from])
                if passed_screen:
                    options.extend(["--passed-screen", passed_screen])
            elif fresh_linked_from:
                if options or any((matrix_from, matrix_gate, evidence_challenge, independent_answers,
                        entity_discovery, role_interpretations, adaptive_intersections, independent_entities,
                        corroborated_answers, constraint_pairs_from, supported_constraints, linked_fields_from)):
                    raise ValueError("Fresh linked fields inherits all settings from its control")
                module = "experiments.concept_subspaces.lab_fresh_worker"
                options.extend(["--fresh-linked-from", fresh_linked_from])
            elif linked_fields_from:
                if not matrix_from or options or matrix_gate or any((
                        evidence_challenge, independent_answers, entity_discovery, role_interpretations,
                        adaptive_intersections, independent_entities, corroborated_answers,
                        constraint_pairs_from, supported_constraints)):
                    raise ValueError("Linked fields requires a v2 source and one completed control")
                module = "experiments.concept_subspaces.run_linked_fields"
                options.extend(["--matrix-from", matrix_from, "--linked-fields-from", linked_fields_from])
            elif independent_entities or corroborated_answers or constraint_pairs_from:
                if sum(map(bool, (independent_entities, corroborated_answers, constraint_pairs_from))) != 1 or not matrix_from or options or matrix_gate or any((evidence_challenge, independent_answers,
                        entity_discovery, role_interpretations, adaptive_intersections)):
                    raise ValueError("Choose one staged reader and a single frozen v2 source")
                module = "experiments.concept_subspaces.run_entity_screen"
                options.extend(["--matrix-from", matrix_from])
                if corroborated_answers:
                    options.append("--corroborated-answers")
                if constraint_pairs_from:
                    options.extend(["--constraint-pairs-from", constraint_pairs_from])
                    if supported_constraints:
                        options.append("--supported-constraints")
            elif matrix_from:
                if options:
                    raise ValueError("A matrix trial inherits the v2 control settings")
                module = "experiments.concept_subspaces.run_matrix"
                options.extend(["--matrix-from", matrix_from])
                if adaptive_intersections:
                    options.append("--adaptive-intersections")
                elif role_interpretations:
                    options.append("--role-interpretations")
                elif entity_discovery:
                    options.append("--entity-discovery")
                elif independent_answers:
                    options.append("--independent-answers")
                elif evidence_challenge:
                    options.append("--evidence-challenge")
                if matrix_gate:
                    options.extend(["--matrix-gate", matrix_gate])
            control = self.control_path(run)
            atomic_json(control, {"mode": "run", "revision": read_json(control, {}).get("revision", 0) + 1})
            with (self.controls / f"{run}.log").open("ab") as log:
                self.children[run] = subprocess.Popen(
                    [sys.executable, "-X", "utf8", "-u", "-m", module,
                     "--out", str(out), "--lab-control", str(control), *options], cwd=ROOT, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def follow_intersection(self, screen, fresh):
        """The fresh worker independently verifies the gate again before preflight."""
        if self.children[screen].wait() != 0:
            return
        with self.lock:
            folder = self.folder(screen)
            protocol = read_json(folder / "manifest.json", {})
            gate = read_json(folder / "gate.json", {})
            if (read_json(self.control_path(screen), {}).get("mode") != "run"
                    or protocol.get("status") != "complete"
                    or not protocol.get("preview_intersection") or not protocol.get("replay_from")
                    or gate.get("qualified") is not True
                    or gate.get("passed") != protocol.get("task_ids")
                    or (self.directory / fresh).exists()):
                return
            self.launch_search(fresh, task_ids=protocol["task_ids"],
                               intersection_from=protocol["replay_from"], decision_gate=screen)

    def follow_leads(self, screen, fresh):
        """Queue empty sessions only after the matched worker verifies both passes."""
        if self.children[screen].wait() != 0:
            return
        with self.lock:
            folder = self.folder(screen)
            protocol = read_json(folder / "manifest.json", {})
            audit = read_json(folder / "lead-audit.json", {})
            if (read_json(self.control_path(screen), {}).get("mode") != "run"
                    or protocol.get("status") != "complete"
                    or not protocol.get("lead_coverage") or protocol.get("fresh_linked")
                    or len(protocol.get("task_ids", [])) != 2
                    or audit.get("target_met") is not True
                    or audit.get("passed") != protocol["task_ids"]
                    or (self.directory / fresh).exists()):
                return
            self.launch_search(fresh, task_ids=protocol["task_ids"],
                               leads_from=protocol["replay_from"], passed_screen=screen,
                               coverage_from=protocol["coverage_from"])

    def follow_matrix(self, screen, baseline, fresh):
        """Only a successful, independently rescored screen can start a fresh run."""
        if self.children[screen].wait() != 0:
            return
        folder = self.folder(screen)
        with self.lock:
            if (read_json(self.control_path(screen), {}).get("mode") != "run"
                    or read_json(folder / "manifest.json", {}).get("status") != "complete"
                    or read_json(folder / "gate.json", {}).get("qualified") is not True
                    or (self.directory / fresh).exists()):
                return
            protocol = read_json(folder / "manifest.json", {})
            options = ({"adaptive_intersections": True} if protocol.get("adaptive_intersections")
                       else {"role_interpretations": True} if protocol.get("role_interpretations")
                       else {"entity_discovery": True} if protocol.get("entity_discovery")
                       else {"independent_answers": True} if protocol.get("independent_answers")
                       else {"evidence_challenge": protocol.get("evidence_challenge", False)})
            self.launch_search(fresh, matrix_from=baseline, matrix_gate=screen, **options)

    def launch_webshop(self, recover=None):
        launcher = WEBSHOP_SETUP / "launch.ps1"
        if not launcher.is_file():
            raise ValueError("The local WebShopping pilot setup is missing")
        with self.lock:
            if any("-lab-webshop-" in run and child.poll() is None for run, child in self.children.items()):
                raise Conflict("The WebShopping pilot is already active")
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            run = recover or f"concept-subspaces-lab-webshop-{stamp}-{secrets.token_hex(3)}"
            out = self.directory / run
            if recover:
                out = self.folder(recover)
                manifest = read_json(out / "manifest.json", {})
                if manifest.get("kind") != "webshop" or manifest.get("status") == "complete":
                    raise Conflict("Only unfinished WebShopping runs can be resumed")
                resume = (out / "timeline.jsonl").exists()
                if resume and manifest.get("checkout_review") != "shadow":
                    raise Conflict("This WebShopping run predates shadow-review recovery")
            else:
                resume = False
                out.mkdir()
                cohort = json.loads((ROOT / "configs/webshop-shadow-cohort.json").read_text())
                manifest = {"status": "starting", "kind": "webshop", "case": "WebShopping pilot",
                            "bundles": cohort["pilot"] + cohort["additional"], "products_per_bundle": 6,
                            "memory_tokens": 1024, "max_steps": 60}
            if resume:
                manifest["status"] = "starting"
            atomic_json(out / "manifest.json", manifest)
            atomic_json(out / "setup.json", {"status": "starting", "message": "Preparing the released storefront."})
            control = self.control_path(run)
            previous = read_json(control, {}) if resume else {}
            atomic_json(control, {"mode": "run", "revision": previous.get("revision", -1) + 1})
            command = ["powershell.exe", "-NoProfile", "-File", str(launcher),
                       "-OutDirectory", str(out), "-ControlFile", str(control)]
            if resume:
                command.append("-Resume")
            with (self.controls / f"{run}.log").open("ab" if recover else "wb") as log:
                self.children[run] = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                                      stdout=log, stderr=subprocess.STDOUT,
                                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return run

    def groups(self):
        manifest = read_json(ROOT / "data/manifests/splits.json", {})
        return manifest.get("partitions", {}).get("dev", [])

    def describe(self, run):
        folder = self.folder(run)
        manifest_path = (folder / "manifest.json").resolve()
        if manifest_path.parent != folder:
            raise FileNotFoundError("Run manifest is outside the run")
        manifest = read_json(manifest_path, {})
        with self.lock:
            process = self.children.get(run)
            result = {"id": run, "manifest": manifest, "timeline": (folder / "timeline.jsonl").exists(),
                      "managed": process is not None, "status": manifest.get("status", "archived")}
            if manifest.get("kind") == "websearch":
                result["search"] = read_json(folder / "progress.json", {})
            if manifest.get("kind") == "webshop":
                setup = read_json(folder / "setup.json", {})
                result["webshop"] = {
                    "setup": setup,
                    "mage": read_json(folder / "mage/comparison.json"),
                    "bundles": [{"id": bundle,
                                 "progress": read_json(folder / f"bundle-{bundle}/progress.json", {}),
                                 "outcomes": read_json(folder / f"bundle-{bundle}/purchase_results.json", [])}
                                for bundle in manifest["bundles"]],
                }
                if result["status"] == "starting":
                    result["webshop"]["catalog"] = webshop_catalog_progress()
                    if setup.get("status") in TERMINAL:
                        result["status"] = setup["status"]
            if process is None:
                return result
            exit_code = process.poll()
            result["exit_code"] = exit_code
            if exit_code is not None:
                if result["status"] not in TERMINAL:
                    result["status"] = "terminated" if run in self.forced else "failed"
                return result
            command = read_json(self.control_path(run))
            state = read_json(self.control_path(run).with_suffix(".state.json"), {})
            result.update(command=command, checkpoint=state)
            if result["status"] in TERMINAL:
                return result
            if command["mode"] in {"stop", "terminate"}:
                result["status"] = "stop_requested"
            elif not state:
                result["status"] = ("pause_requested" if manifest.get("kind") == "webshop"
                                    and command["mode"] == "pause" else "starting")
            elif state["revision"] != command["revision"]:
                result["status"] = {"pause": "pause_requested", "run": "resuming", "step": "executing_step",
                                    "run_to": "resuming"}[command["mode"]]
            else:
                result["status"] = state["status"]
            return result

    def list(self):
        with self.lock:
            names = set(self.children)
            names.update(path.name for path in self.directory.iterdir() if path.is_dir()
                         and path.name != "concept-subspaces-references" and RUN_ID.fullmatch(path.name))
        items = []
        for name in names:
            try:
                item = self.describe(name)
                folder = self.folder(name)
                marker = folder / "manifest.json"
                updated = marker.stat().st_mtime if marker.is_file() else self.control_path(name).stat().st_mtime
                items.append({**item, "updated": updated})
            except (FileNotFoundError, PermissionError, json.JSONDecodeError):
                continue
        return sorted(items, key=lambda item: (item["updated"], item["id"]), reverse=True)

    def command(self, run, action, target=None):
        with self.lock:
            info = self.describe(run)
            process = self.children.get(run)
            if process is None or process.poll() is not None or info["status"] in TERMINAL:
                raise Conflict("This run is read-only")
            if action == "terminate":
                if info["manifest"].get("benchmark") or "-lab-benchmark-" in run:
                    atomic_json(self.control_path(run), {"mode": "terminate", "revision": info["command"]["revision"] + 1})
                    return self.describe(run)
                self.forced.add(run)
                process.terminate()
                return self.describe(run)
            if action not in {"run", "run_to", "pause", "step", "stop"}:
                raise ValueError("Unknown control command")
            if (info["manifest"].get("benchmark") or info["manifest"].get("kind") == "websearch") and action in {"step", "run_to"}:
                raise ValueError("Parallel benchmarks support pause, resume and stop")
            if info["status"] == "stop_requested":
                raise Conflict("The run is stopping")
            if action == "step" and info["status"] != "paused":
                raise Conflict("Wait until the worker reaches a paused checkpoint before stepping")
            control = self.control_path(run)
            command = {"mode": action, "revision": info["command"]["revision"] + 1}
            if action == "run_to":
                if target not in BREAKPOINTS:
                    raise ValueError("Choose a breakpoint")
                command["target"] = target
                if info["status"] == "paused":
                    command["skip"] = info["checkpoint"]["checkpoint"]
            atomic_json(control, command)
            return self.describe(run)

    def benchmark(self, run):
        data = read_json(self.file(run, "benchmark.json"))
        info = self.describe(run)
        if info["managed"] and info.get("exit_code") is None:
            return data
        arms = tuple(info["manifest"].get("conditions", ()))
        if arms not in (ARMS, ("pcms",)):
            return data
        rows = {row["group"]: row for row in data["groups"]}
        if reconcile_saved_scores(self.folder(run), rows, arms):
            partitions = {"all": list(rows)}
            for name in ("holdout", "validation", "dev"):
                partitions[name] = [group for group, row in rows.items() if row.get("partition") == name]
            data["splits"] = summarize(rows, partitions, arms)
        return data

    def files(self, run):
        folder = self.folder(run)
        files = []
        for path in folder.rglob("*"):
            if path.suffix in TEXT_SUFFIXES and not path.name.startswith(".") and path.resolve().is_relative_to(folder):
                try:
                    if path.is_file():
                        files.append({"path": path.relative_to(folder).as_posix(), "bytes": path.stat().st_size})
                except FileNotFoundError:
                    continue
        log = self.controls / f"{run}.log"
        if log.is_file():
            files.append({"path": "@worker.log", "bytes": log.stat().st_size})
        return sorted(files, key=lambda entry: entry["path"])

    def file(self, run, name):
        folder = self.folder(run)
        if name == "@worker.log":
            path = (self.controls / f"{run}.log").resolve()
            if path.parent == self.controls and path.is_file():
                return path
            raise FileNotFoundError("Artifact not found")
        relative = Path(name)
        path = (folder / relative).resolve()
        if (relative.is_absolute() or any(part.startswith(".") or ":" in part for part in relative.parts)
                or not path.is_relative_to(folder) or path.suffix not in TEXT_SUFFIXES or not path.is_file()):
            raise FileNotFoundError("Artifact not found")
        return path


def event_batch(path, offset):
    events = []
    if not path.exists():
        return {"next": 0, "events": events}
    with path.open("rb") as stream:
        stream.seek(min(offset, path.stat().st_size))
        while len(events) < 200:
            start = stream.tell()
            line = stream.readline()
            if not line.endswith(b"\n"):
                return {"next": start, "events": events}
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            data = row.get("data", {})
            scope = data.get("scope", {})
            summary = {key: row[key] for key in ("seq", "at", "kind", "title")}
            summary.update(offset=start, scope=scope, condition=data.get("condition"), turn=data.get("turn"),
                           mode=data.get("mode"), evidence_id=data.get("evidence_id"),
                           tokens=data.get("total_tokens"), cost=data.get("cost_rub"))
            if "search_task" in data:
                summary["condition"] = f"Task {data['search_task']}"
            if "bundle" in data:
                summary["bundle"] = data["bundle"]
            if row["kind"] == "usage":
                summary.update({key: data.get(key) for key in ("input_tokens", "output_tokens", "total_tokens",
                                                              "cost_rub", "request_status", "operation")})
            events.append(summary)
        return {"next": stream.tell(), "events": events}


def memory_batch(path, offset):
    """Read a bounded slice of memory events without sending actor prompts or tool snapshots."""
    events = []
    with path.open("rb") as stream:
        stream.seek(min(offset, path.stat().st_size))
        while len(events) < 100 and stream.tell() - offset < 4 * 1024 * 1024:
            start = stream.tell()
            line = stream.readline()
            if not line.endswith(b"\n"):
                return {"next": start, "events": events, "caught_up": True}
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if row["kind"] in {"memory", "evidence", "retrieval", "error"} or row["title"] in {
                "PCMS traveler task prepared", "PCMS traveler turn ended", "MAGE execution state",
                "Product session started", "Product scored", "Search question started", "Question scored",
            }:
                if row["title"] == "MAGE execution state":
                    data = row["data"]
                    row["data"] = {key: data.get(key) for key in ("condition", "turn", "active_node", "active_summary")}
                    row["offset"] = start
                elif row["title"] == "PCMS traveler turn ended":
                    row["data"] = {key: row["data"].get(key) for key in ("turn", "condition")}
                events.append(row)
        return {"next": stream.tell(), "events": events, "caught_up": False}


MEMORY_CASE = re.compile(r"(?:group-\d{3}/attempt-\d+|bundle-\d+|task-\d+)")


def memory_timeline(runs, run, case):
    if case and not MEMORY_CASE.fullmatch(case):
        raise FileNotFoundError("Unknown case")
    return runs.file(run, f"{case}/timeline.jsonl" if case else "timeline.jsonl")


def file_page(path, end):
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        end = size if end is None else min(end, size)
        start = max(0, end - FILE_PAGE)
        stream.seek(start)
        return {"start": start, "end": end, "size": size,
                "text": redact(stream.read(end - start).decode("utf-8", errors="replace"))}


class LabHTTP(ThreadingHTTPServer):
    def __init__(self, address, runs):
        super().__init__(address, Handler)
        self.runs = runs
        self.token = secrets.token_urlsafe(24)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, status, content, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(content)

    def json(self, status, data):
        self.send(status, json.dumps(redact(data), ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def dispatch(self, write):
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if self.headers.get("Host") not in hosts:
            self.json(403, {"error": "The console only accepts local requests"})
            return
        target = urlsplit(self.path)
        query = {key: values[-1] for key, values in parse_qs(target.query).items()}
        runs = self.server.runs
        try:
            if write:
                if (self.headers.get("X-Lab-Control") != self.server.token
                        or self.headers.get("Origin") not in {f"http://{host}" for host in hosts}):
                    self.json(403, {"error": "Invalid local control session"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8192:
                    raise ValueError("Invalid control request length")
                data = json.loads(self.rfile.read(length))
                if target.path == "/api/start":
                    self.json(201, {"run": runs.launch(data)})
                elif target.path == "/api/control" and isinstance(data, dict):
                    self.json(200, runs.command(data.get("run"), data.get("action"), data.get("target")))
                else:
                    raise FileNotFoundError("Unknown endpoint")
                return

            static = {"/": ("index.html", "text/html"), "/lab.css": ("lab.css", "text/css"),
                      "/memory.js": ("memory.js", "text/javascript"),
                      "/lab.js": ("lab.js", "text/javascript")}
            if target.path in static:
                name, kind = static[target.path]
                self.send(200, (UI / name).read_bytes(), kind + "; charset=utf-8")
                return
            if target.path == "/api/config":
                self.json(200, {"token": self.server.token, "groups": runs.groups(), "shopping_ready": SHOPPING.is_file(),
                                "webshop_ready": (WEBSHOP_SETUP / "launch.ps1").is_file(),
                                "paired_ready": TRAVEL.is_file() and TRAIN.is_file()})
                return
            if target.path == "/api/runs":
                self.json(200, runs.list())
                return
            run = query.get("run")
            folder = runs.folder(run)
            if target.path == "/api/events":
                path = folder / "timeline.jsonl"
                if path.resolve().parent != folder:
                    raise FileNotFoundError("Timeline is outside the run")
                self.json(200, event_batch(path, max(0, int(query.get("after", "0")))))
            elif target.path == "/api/benchmark":
                self.json(200, runs.benchmark(run))
            elif target.path == "/api/memory-cases":
                paths = [*folder.glob("group-*/attempt-*/timeline.jsonl"), *folder.glob("bundle-*/timeline.jsonl"),
                         *folder.glob("task-*/timeline.jsonl")]
                cases = [path.parent.relative_to(folder).as_posix()
                         for path in paths
                         if path.resolve().is_relative_to(folder)
                         and MEMORY_CASE.fullmatch(path.parent.relative_to(folder).as_posix())]
                self.json(200, sorted(cases, key=lambda case: (case.split("/")[0], int(case.rsplit("-", 1)[-1]))))
            elif target.path == "/api/memory":
                path = memory_timeline(runs, run, query.get("case", ""))
                self.json(200, memory_batch(path, max(0, int(query.get("after", "0")))))
            elif target.path == "/api/memory-event":
                path = memory_timeline(runs, run, query.get("case", ""))
                with path.open("rb") as stream:
                    stream.seek(max(0, int(query["offset"])))
                    self.json(200, json.loads(stream.readline()))
            elif target.path == "/api/event":
                with runs.file(run, "timeline.jsonl").open("rb") as stream:
                    stream.seek(max(0, int(query["offset"])))
                    self.json(200, json.loads(stream.readline()))
            elif target.path == "/api/files":
                self.json(200, runs.files(run))
            elif target.path == "/api/file":
                end = max(0, int(query["end"])) if "end" in query else None
                self.json(200, file_page(runs.file(run, query.get("path", "")), end))
            else:
                raise FileNotFoundError("Unknown endpoint")
        except FileNotFoundError as error:
            self.json(404, {"error": str(error)})
        except Conflict as error:
            self.json(409, {"error": str(error)})
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            self.json(400, {"error": str(error)})
        except (BrokenPipeError, ConnectionResetError):
            return
        except OSError as error:
            self.json(500, {"error": str(error)})

    def do_GET(self):
        self.dispatch(write=False)

    def do_POST(self):
        self.dispatch(write=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--websearch", metavar="RUN", help="Run or resume a PCMS Web Search cohort")
    parser.add_argument("--batch-from", help="Use a completed Web Search configuration on new tasks")
    parser.add_argument("--task-ids", nargs="+", type=int)
    parser.add_argument("--candidate-check", action="store_true")
    parser.add_argument("--replay-from", help="Completed candidate check for a frozen final replay")
    parser.add_argument("--competing", action="store_true", help="Run the independent candidate discovery replay")
    parser.add_argument("--historical", action="store_true", help="Replay finals with task-local historical evidence")
    parser.add_argument("--progress-from", help="Replay a completed historical trial with retrieval loop protection")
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
    parser.add_argument("--matrix-from", help="Completed incremental v2 baseline")
    parser.add_argument("--evidence-challenge", action="store_true")
    parser.add_argument("--independent-answers", action="store_true")
    parser.add_argument("--entity-discovery", action="store_true")
    parser.add_argument("--role-interpretations", action="store_true")
    parser.add_argument("--adaptive-intersections", action="store_true")
    parser.add_argument("--independent-entities", action="store_true")
    parser.add_argument("--corroborated-answers", action="store_true")
    parser.add_argument("--constraint-pairs-from", help="Completed two-source recovery screen")
    parser.add_argument("--supported-constraints", action="store_true")
    parser.add_argument("--linked-fields-from", help="Completed supported-constraints retention control")
    parser.add_argument("--fresh-linked-from", help="Repeat linked fields from empty memory on all questions")
    parser.add_argument("--leads-from", help="Screen two final questions from an audited fresh control")
    parser.add_argument("--passed-screen", help="Require a verified screen before seven fresh tasks")
    parser.add_argument("--stability-from", help="Run the full fresh cohort in two waves, with three first-wave task IDs")
    parser.add_argument("--rival-from", help="Run one fresh pilot and unlock the other tasks only on a verified final pass")
    parser.add_argument("--intersection-from", help="Replay one saved follow-up under preview intersection")
    parser.add_argument("--decision-gate", help="Verified decision replay for an empty-start cohort")
    parser.add_argument("--coverage-from", help="Compare A + B to the prior two-final screen")
    parser.add_argument("--matrix-gate", help="Qualifying frozen screen for a fresh run")
    parser.add_argument("--if-qualified", help="Start this fresh run only after a passing screen")
    parser.add_argument("--open", action="store_true", help="Open the console in the default browser")
    parser.add_argument("--recover", metavar="RUN", help="Restart an interrupted travel benchmark after its workers have exited")
    parser.add_argument("--continue-webshop", metavar="RUN", help="Resume an unfinished WebShopping run in the same tab")
    args = parser.parse_args()
    if args.batch_from and (not args.websearch or not args.task_ids or args.if_qualified):
        parser.error("Use --batch-from with --websearch and --task-ids")
    if (ROOT / "tmp/websearch/data.jsonl").is_file():
        # The pinned extractor imports native search libraries and configures Java.
        # Isolate that setup from the server and its benchmark workers.
        try:
            subprocess.run(
                [sys.executable, "-X", "utf8", "-m", "experiments.concept_subspaces.lab_websearch_gold"],
                cwd=ROOT, timeout=30, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError) as error:
            print(f"Web Search reference refresh unavailable ({type(error).__name__})", file=sys.stderr)
    load_env(ROOT / ".env")
    with LabHTTP(("127.0.0.1", args.port), Runs(ROOT / "runs")) as server:
        if (args.stability_from or args.rival_from) and (not args.websearch or args.if_qualified):
            parser.error("Stability requires an independent fresh run")
        if args.decision_gate and (not args.intersection_from or args.if_qualified):
            parser.error("Provide the original control with the verified decision gate")
        if args.websearch:
            if (args.fresh_linked_from or args.passed_screen or (args.leads_from and not args.coverage_from)) and args.if_qualified:
                parser.error("A fresh run cannot queue another run")
            if (args.independent_entities or args.corroborated_answers or args.constraint_pairs_from or args.linked_fields_from) and (not args.matrix_from or args.matrix_gate or args.if_qualified):
                parser.error("Use --matrix-from only. The entity screen cannot start fresh sessions.")
            if (args.matrix_gate or (args.if_qualified and not (args.coverage_from or args.intersection_from)) or args.evidence_challenge or args.independent_answers or args.entity_discovery or args.role_interpretations or args.adaptive_intersections) and not args.matrix_from:
                parser.error("Provide the incremental v2 baseline for a gated trial")
            if args.matrix_gate and args.if_qualified:
                parser.error("A fresh run cannot queue another run")
            if (args.coverage_from or args.intersection_from) and args.if_qualified and (
                    not RUN_ID.fullmatch(args.if_qualified)
                    or not args.if_qualified.startswith("concept-subspaces-lab-websearch-")
                    or args.if_qualified == args.websearch):
                parser.error("Choose a separate Web Search run for the fresh tasks")
            server.runs.launch_search(args.websearch, args.task_ids, args.candidate_check, args.replay_from, args.competing, args.historical, args.progress_from, args.contradiction_review, args.epistemic, args.independent_clues, args.candidate_memory, args.multihop, args.semantic, args.linked_recall, args.concept_sets, args.relational_sets, args.overlap, args.memberships_first, args.entity_subspaces, args.persistent_subspaces, args.constraint_retrieval, efficient_indexing=args.efficient_indexing, matrix_from=args.matrix_from, matrix_gate=args.matrix_gate, evidence_challenge=args.evidence_challenge, independent_answers=args.independent_answers, entity_discovery=args.entity_discovery, role_interpretations=args.role_interpretations, adaptive_intersections=args.adaptive_intersections, independent_entities=args.independent_entities, corroborated_answers=args.corroborated_answers, constraint_pairs_from=args.constraint_pairs_from, supported_constraints=args.supported_constraints, linked_fields_from=args.linked_fields_from, fresh_linked_from=args.fresh_linked_from, leads_from=args.leads_from, passed_screen=args.passed_screen, coverage_from=args.coverage_from, stability_from=args.stability_from, rival_from=args.rival_from, intersection_from=args.intersection_from, decision_gate=args.decision_gate, batch_from=args.batch_from)
            if args.if_qualified and args.intersection_from:
                Thread(target=server.runs.follow_intersection,
                       args=(args.websearch, args.if_qualified), daemon=True).start()
            elif args.if_qualified and args.coverage_from:
                Thread(target=server.runs.follow_leads,
                       args=(args.websearch, args.if_qualified), daemon=True).start()
            elif args.if_qualified:
                Thread(target=server.runs.follow_matrix,
                       args=(args.websearch, args.matrix_from, args.if_qualified), daemon=True).start()
        if args.recover:
            server.runs.recover(args.recover)
        if args.continue_webshop:
            server.runs.launch_webshop(recover=args.continue_webshop)
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Concept Memory Lab is listening at {url}", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            for run, child in list(server.runs.children.items()):
                if child.poll() is None:
                    try:
                        server.runs.command(run, "stop")
                    except Conflict:
                        pass


if __name__ == "__main__":
    main()
