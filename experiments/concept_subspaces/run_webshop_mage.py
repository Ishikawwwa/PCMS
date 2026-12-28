"""Pair the released WebShop evaluator with an existing PCMS run, in isolation."""

import argparse
from collections import deque
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import sys
from threading import Thread
from types import SimpleNamespace
from urllib.parse import urlsplit

import requests
import yaml

from constraint_memory.secrets import load_env, redact
from .lab_trace import LabPolzaClient, LabStopped, LabTrace, atomic_json, read_json
from .run_live import ROOT, append_json
from .run_mage_travel import MAGE_COMMIT, MagePolza
from .run_webshop_pilot import PILOT_SEED, SHOPPING_SHA256, SOURCE, verify_storefront
from .webshop_transport import escape_keyword_slashes


class Storefront:
    """Share the indexed catalog; preserve isolated sessions when its owner exits."""

    def __init__(self, port):
        self.origin = f"http://127.0.0.1:{port}"
        self.http = requests.Session()
        self.http.trust_env = False
        self.history = []
        self.server = None

    def get(self, url, **kwargs):
        path = urlsplit(escape_keyword_slashes(url)).path
        kwargs.setdefault("timeout", 180)
        try:
            response = self.http.get(self.origin + path, **kwargs)
        except requests.ConnectionError:
            if self.server is not None:
                raise
            from web_agent_site import app as site
            from werkzeug.serving import make_server
            random.seed(PILOT_SEED)
            self.server = make_server("127.0.0.1", 0, site.app)
            Thread(target=self.server.serve_forever, daemon=True).start()
            self.origin = f"http://127.0.0.1:{self.server.server_port}"
            for previous in self.history:
                self.http.get(self.origin + previous, timeout=600).raise_for_status()
            response = self.http.get(self.origin + path, timeout=600)
        response.raise_for_status()
        self.history.append(path)
        return response


class TracedPolza(MagePolza):
    def restore(self, calls, actions):
        self.saved_calls = calls
        self.saved_actions = actions

    def run(self, prompt, system_prompt=None, *, response_schema=None):
        if getattr(self, "saved_calls", None):
            entry = self.saved_calls[0]
            messages = [{"role": "system", "content": system_prompt or "You are a helpful assistant."},
                        {"role": "user", "content": prompt}]
            if entry["turn"] != self.turn or entry["messages"] != messages:
                raise ValueError(f"MAGE prompt replay diverged at product {self.turn + 1}")
            self.saved_calls.popleft()
            return entry["response"]
        if getattr(self, "saved_actions", None):
            raise ValueError("MAGE replay still has recorded storefront actions")
        return super().run(prompt, system_prompt, response_schema=response_schema)

    def reset_trace(self):
        self.start = len(self.client.records)

    def save_trace(self, path):
        atomic_json(Path(path), self.client.records[self.start:])


class IrreversibleCheckout:
    """Keep MAGE's exploration within the open product until the first receipt."""

    def __init__(self, *args, **kwargs):
        kwargs["max_verify_retries"] = 0
        super().__init__(*args, **kwargs)
        self.initial_page = self._get_env_snapshot()

    def forward(self, task, action):
        observation = super().forward(task, action)
        if self.webshop_env.sessions[self.session_id]["page_type"] == "end":
            task.completion = "completed"
        return observation

    def _build_task_instruction(self):
        instruction = super()._build_task_instruction().replace(
            "Here are your current purchases so far, you can backtrace to one of the steps to undo if needed:",
            "Here are the outcomes of your earlier products:", 1)
        return (instruction + "\nThe first successful checkout closes this product. "
                "Earlier products are closed. You can revisit pages while shopping for the current product.")

    def _restore_context(self, target_step, task=None):
        prior = self.shared_state.subtask_tree.active_records()
        if target_step != self._task_start_node_id and any(
                rec.subtask_idx < self.subtask_idx and node and node.node_id == target_step
                for rec in prior for node in [self.exploration_tree.nodes.get(rec.parent_node_id)]):
            return "This product is closed. Only the current product can be revisited."
        return super()._restore_context(target_step, task)

    def _on_backtrace_env_restore(self, snapshot):
        # A product's start node can still contain the preceding product's page.
        if not snapshot or snapshot.get("session_id") != self.session_id:
            snapshot = self.initial_page
        sessions = dict(self.webshop_env.sessions)
        sessions[self.session_id] = snapshot["sessions"][self.session_id]
        super()._on_backtrace_env_restore({"session_id": self.session_id, "sessions": sessions})


def check_scores(result, records, product_count):
    pairs = list(zip(result["sub_scores"], result["answer_pairs"], strict=True))
    if len(pairs) != product_count:
        raise ValueError("MAGE product count differs from the release")
    for product, (score, pair) in enumerate(pairs, 1):
        receipt = records[str(product)]["first"]
        if receipt["passed"] != bool(score) or (receipt["asin"] and receipt["asin"] != pair[1]):
            raise RuntimeError("Released WebShop scorer diverged from the irreversible receipt")


def run(parent, port, *, resume=False, resume_paused=False):
    manifest = read_json(parent / "manifest.json")
    stage = ROOT / "tmp/webshop-pilot"
    release = (stage / "data/data.jsonl").read_bytes()
    if manifest["author_commit"] != MAGE_COMMIT or sha256(release).hexdigest() != manifest["dataset_sha256"] or manifest["dataset_sha256"] != SHOPPING_SHA256:
        raise ValueError("Mismatched WebShop source or release")
    verify_storefront(stage)
    sys.path[:0] = [str(SOURCE), str(SOURCE / "benchmark/webshop"), str(stage)]
    from benchmark import evaluate
    import webshop_env
    import shop_mage_agent
    rows = {r["id"]: r for r in map(json.loads, release.splitlines())}
    out = parent / "mage"
    out.mkdir(exist_ok=True)
    status_path = out / "comparison.json"
    if status_path.exists() and not resume:
        raise FileExistsError("This PCMS run already has a MAGE comparison")
    load_env(ROOT / ".env")
    config = yaml.safe_load((ROOT / "configs/travel.yaml").read_text())
    agent = config["agent"]
    if (agent["model"], agent["routing"]) != (manifest["model"], manifest["route"]):
        raise ValueError("The configured model or route differs from PCMS")
    status = {"status": "running", "pid": os.getpid(), "bundles": manifest["bundles"], "rows": {},
              "protocol": "irreversible", "max_verify_retries": 0,
              "hypothesis": "MAGE can use its exploration tree to find compatible products when every checkout is binding.",
              "expected": "Test 70% product accuracy on the matched cohort. Require zero revised receipts and agreement between every receipt score and the released evaluator.",
              "model": agent["model"], "route": agent["routing"], "max_steps": manifest["max_steps"],
              "max_bundle_retries": 0, "author_commit": MAGE_COMMIT}
    if resume:
        previous = read_json(status_path)
        if resume_paused:
            cursor = read_json(out / "control-state.json")
            if previous["status"] != "running" or cursor["status"] != "paused" or cursor["checkpoint"] != manifest["pause_recovery"]["checkpoint"]:
                raise ValueError("The MAGE pause no longer matches the saved checkpoint")
        elif previous["status"] != "failed" or "HTTP 402" not in previous.get("error", ""):
            raise ValueError("Expected a recoverable billing interruption")
        if any(previous[key] != status[key] for key in ("bundles", "model", "route", "max_steps", "author_commit")):
            raise ValueError("MAGE recovery configuration differs")
        status.update(rows=previous["rows"], bundle=previous["bundle"], product=previous["product"],
                      recovered_from={"bundle": previous["bundle"], "product": previous["product"],
                                      "reason": "paused checkpoint" if resume_paused else previous["error"]})
    def save():
        atomic_json(status_path, status)
    save()
    transport = Storefront(port)
    webshop_env.requests = shop_mage_agent.requests = SimpleNamespace(get=transport.get)
    author_env = webshop_env.Webshop
    author_agent = shop_mage_agent.ShoppingMAGEAgent
    trace = LabTrace(out, ROOT / "runs/.concept-lab" / (parent.name + ".json"), out / "control-state.json")
    if resume:
        trace.resume()
    if resume_paused:
        command = read_json(trace.control)
        if command["mode"] == "pause":
            atomic_json(trace.control, {"mode": "run", "revision": command["revision"] + 1})
    try:
        for bundle in manifest["bundles"]:
            transport.history.clear()
            directory = out / f"bundle-{bundle}"
            records = status["rows"].setdefault(str(bundle), {})
            saved_calls, saved_actions = deque(), deque()
            if directory.exists() and resume:
                official = read_json(directory / "official-result.json", {})
                if official:
                    check_scores(official, records, len(rows[bundle]["questions"]))
                    continue
                with (directory / "author_calls.jsonl").open(encoding="utf-8") as file:
                    saved_calls.extend(map(json.loads, file))
                with (directory / "actions.jsonl").open(encoding="utf-8") as file:
                    saved_actions.extend(map(json.loads, file))
                trace.emit("run", "Restoring MAGE exploration from recorded calls", bundle=bundle,
                           calls=len(saved_calls), storefront_actions=len(saved_actions))
            else:
                directory.mkdir()
            class ObservedEnv(author_env):
                def step(self, session, action):
                    product = int(session.split("_")[2]) + 1
                    llm.turn = product - 1
                    if saved_actions:
                        stored = saved_actions[0]
                        if (product, action) != (stored["product"], stored["action"]):
                            raise ValueError(f"MAGE storefront action replay diverged at product {product}")
                        result = super().step(session, action)
                        if result[0] != stored["observation"] or result[1] != stored["reward"]:
                            raise ValueError(f"MAGE storefront observation replay diverged at product {product}")
                        saved_actions.popleft()
                        return result
                    if "first" in records.get(str(product), {}):
                        raise RuntimeError(f"Attempted storefront action on closed product {product}")
                    result = super().step(session, action)
                    status.update(bundle=bundle, product=product)
                    item = records.setdefault(str(product), {})
                    if action == "click[Buy Now]" and result[2] and self.sessions[session]["page_type"] == "end":
                        receipt = {"asin": self.sessions[session]["asin"], "passed": result[1] >= 1}
                        item.setdefault("first", receipt)
                        append_json(directory / "receipts.jsonl", {"product": product, **receipt})
                    append_json(directory / "actions.jsonl", {"product": product, "action": action,
                                "observation": result[0], "reward": result[1]})
                    save()
                    return result

            class ObservedAgent(IrreversibleCheckout, author_agent):
                def __call__(self, task):
                    result = super().__call__(task)
                    records[str(self.subtask_idx + 1)].setdefault("first", {"asin": None, "passed": False})
                    for rec in self.shared_state.subtask_tree.active_records():
                        receipt = records[str(rec.subtask_idx + 1)]["first"]
                        if rec.purchased_asin != (receipt["asin"] or ""):
                            raise RuntimeError("MAGE memory diverged from committed checkout history")
                    save()
                    return result

            webshop_env.Webshop = ObservedEnv
            shop_mage_agent.ShoppingMAGEAgent = ObservedAgent
            with LabPolzaClient(trace=trace, model=agent["model"], base_url=agent["base_url"],
                    provider=agent["routing"], seed=config["experiment"]["seed"], temperature=agent["temperature"],
                    max_tokens=agent["max_completion_tokens"], stream=agent["stream"], retries=2,
                    transient_retries=3, persistent_backoff=True, timeout=agent["request_timeout_seconds"],
                    max_total_tokens=math.inf, max_cost_rub=None, usage_path=out / "usage.jsonl") as client:
                llm = TracedPolza(client, directory, f"mage-{bundle}", manifest["actor_thinking"])
                llm.restore(saved_calls, saved_actions)
                llm.reset_trace()
                args = SimpleNamespace(max_steps=manifest["max_steps"], max_retry_num=0, debug=False)
                result = evaluate.evaluate_webshop(rows[bundle], llm, args, directory)
                atomic_json(directory / "official-result.json", result)
                check_scores(result, records, len(rows[bundle]["questions"]))
                save()
        status["status"] = "complete"
    except LabStopped:
        status["status"] = "stopped"
    except BaseException as error:
        status.update(status="failed", error=redact(str(error)))
        raise
    finally:
        save()
        transport.http.close()
        if transport.server:
            transport.server.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--storefront-port", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-paused", action="store_true")
    args = parser.parse_args()
    if args.resume_paused and not args.resume:
        parser.error("--resume-paused requires --resume")
    run(args.parent.resolve(), args.storefront_port, resume=args.resume, resume_paused=args.resume_paused)
