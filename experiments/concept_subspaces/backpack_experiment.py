"""Replay a recorded decision prefix and gate a fresh, matched development run."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import math
from types import SimpleNamespace

from tokenizers import Tokenizer
import yaml

from constraint_memory.config import verify_tokenizer
from constraint_memory.secrets import load_env
from .lab_trace import atomic_json, LabTrace, LabPolzaClient
from .live_memory import Evidence
from .run_mage_travel import MagePolza
from . import run_webshop_pilot as pilot


def checkpoint(events, bundle, turn):
    observed = [e for e in events if e["data"].get("bundle") == bundle and e["data"].get("turn") == turn]
    step = next(e["data"]["step"] for e in observed if e["title"] == "WebShop action" and
                "click[Buy Now]" in e["data"]["action_menu"].values())
    saved = {"actions": {}, "observations": {}, "comparisons": {}, "comparison_history": [], "coverage": {}}
    for event in observed:
        d, title = event["data"], event["title"]
        if title == "Product session started":
            saved["start"] = d
        elif title == "WebShop action" and d["step"] < step:
            saved["actions"][event["seq"]] = d
        elif title == "WebShop response" and d["action"] in saved["actions"]:
            saved["observations"][d["action"]] = d
        elif title == "Observed alternatives compared" and d["step"] < step:
            saved["comparison_history"].append(d)
        elif title == "Alternative coverage updated" and d["step"] <= step:
            saved["coverage"][d["evidence_hash"]] = d["rows"]
    return step, saved


def run_gate(args, rows, url, storefront, webshop, score_bundle):
    source = args.backpack_gate
    gate = args.out / "gate"
    gate.mkdir(parents=True, exist_ok=False)
    cases = (1, 2, 5, 6)
    spec = {"source": source.name, "bundle": 106, "products": cases, "status": "running",
            "hypothesis": "Evidence-linked commitments and prior judgments prevent unsupported reversals.",
            "expected": "Require 4/4 correct irreversible purchases from the first checkout opportunity. Only then run 16 products, targeting 12/16. Compare gains and timeouts on scored baseline overlap only.",
            "source_sha256": {name: sha256((pilot.ROOT / "experiments/concept_subspaces" / name).read_bytes()).hexdigest()
                              for name in ("backpack.py", "webshop_backpack.py", "run_webshop_pilot.py", "backpack_experiment.py")},
            "results": {}}
    def publish():
        atomic_json(gate / "report.json", spec)
        manifest = {"status": "running" if spec["status"] == "running" else
                    "failed" if spec["status"] == "replay_error" else "complete",
                    "case": "Backpack checkout replay", "kind": "webshop", "bundles": [],
                    "products_per_bundle": 6, "max_steps": pilot.MAX_STEPS, "backpack_gate": spec}
        atomic_json(args.out / "manifest.json", manifest)
    publish()
    baseline = json.loads((source / "manifest.json").read_text())
    events = [json.loads(line) for line in (source / "timeline.jsonl").read_text(encoding="utf-8").splitlines()]
    source_memory = [json.loads(line)["event"] for line in
                     (source / "bundle-106/pcms_memory.jsonl").read_text(encoding="utf-8").splitlines()]
    questions = next(r["questions"] for r in rows if r["id"] == 106)
    load_env(pilot.ROOT / ".env")
    config = yaml.safe_load((pilot.ROOT / "configs/travel.yaml").read_text())
    agent = config["agent"]
    if (agent["model"], agent["routing"], pilot.MEMORY_TOKENS, pilot.MAX_STEPS) != (
            baseline["model"], baseline["route"], baseline["memory_tokens"], baseline["max_steps"]):
        raise ValueError("Replay configuration differs from the baseline")
    tokenizer = Tokenizer.from_file(str(verify_tokenizer(pilot.ROOT)[0]))

    def replay(product):
        turn = product - 1
        step, saved = checkpoint(events, 106, turn)
        directory = gate / f"product-{product}"
        directory.mkdir()
        trace = LabTrace(directory)
        allowed = set(saved["start"]["receipt_sources"])
        memory = SimpleNamespace(events={e["id"]: Evidence(**e) for e in source_memory if e["id"] in allowed},
                                 count_tokens=lambda s: len(tokenizer.encode(s, add_special_tokens=False).ids))
        with LabPolzaClient(trace=trace, model=agent["model"], base_url=agent["base_url"], provider=agent["routing"],
                seed=config["experiment"]["seed"], temperature=agent["temperature"], max_tokens=agent["max_completion_tokens"],
                stream=agent["stream"], retries=2, transient_retries=3, persistent_backoff=True,
                timeout=agent["request_timeout_seconds"], max_total_tokens=math.inf, max_cost_rub=None,
                usage_path=directory / "usage.jsonl") as client:
            llm = MagePolza(client, directory, "pcms", actor_thinking=False)
            result = pilot.simulate_bundle(106, questions[:product], webshop(url), storefront, llm, memory,
                trace, score_bundle, directory, saved_turns={(106, turn): saved}, start_turn=turn,
                compare=True, track_options=True, cited=True, backpack=True)
        outcome, = result["purchases"]
        return {**outcome, "restored_steps": step}

    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        futures = {pool.submit(replay, p): p for p in cases}
        for future in as_completed(futures):
            product = futures[future]
            try:
                spec["results"][product] = future.result()
            except Exception as error:
                spec["results"][product] = {"error": str(error)}
            publish()
    if any("error" in r for r in spec["results"].values()):
        spec["status"] = "replay_error"
    elif all(r["passed"] for r in spec["results"].values()):
        spec["status"] = "passed"
    else:
        spec["status"] = "failed_gate"
    publish()
    if spec["status"] == "passed":
        cohort = [dict(row, questions=row["questions"][:n]) for row, n in zip(rows, (6, 6, 4))]
        pilot.run(args, cohort, url, storefront, webshop, score_bundle)
