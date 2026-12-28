"""Reproduce the recorded final decisions before releasing a frozen-context trial."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from .lab_trace import atomic_json, read_json
from .websearch_actor import question, score

PROTOCOL = "constraint-ledger-v1"
HYPOTHESIS = (
    "The actor marked all seven misses supported and spent 45 steps repeating queries. "
    "Keep disputed clues linked to each candidate and require fresh passage evidence "
    "to close them before early submission. Redirect duplicate searches to new actions. "
    "Inspect ledger transitions, evidence links and redirected moves in Search action."
)
EXPECTED = (
    "Replay every final from the completed candidate check, using its original packed "
    "context. Require at least 6/11 official successes, retain all four successes, "
    "zero duplicate search actions and under 10% growth in recorded final actor plus "
    "search embedding charges, excluding setup. Unknown charges make cost inconclusive. "
    "Report last-step fallbacks separately. Development sample only."
)


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


class FrozenMemory:
    def __init__(self, query, context):
        self.query, self.context = query, context

    def recall(self, query, *, token_limit):
        if query != self.query:
            raise ValueError("Frozen question changed")
        return {"context": self.context}


def reproduce(folder, row, events, mod):
    """Run the unchanged v1 policy on recorded responses and observations, offline."""
    turn = len(row["questions"]) - 1
    query = row["questions"][turn]
    saved = read_json(folder / f"step-{turn}.json")
    calls = [x for x in records(folder / "author_calls.jsonl") if x["turn"] == turn]
    if not calls or len(calls) != len(events) or len(calls) != len(saved["history"]):
        raise ValueError("Incomplete control trace")
    index = 0

    def run(prompt, system, **kwargs):
        nonlocal index
        call = calls[index]
        index += 1
        if [m["content"] for m in call["messages"]] != [system, prompt]:
            raise ValueError(f"Control prompt drift at task {row['id']} step {index}")
        return call["response"]

    def observe(arg):
        return json.dumps(events[index - 1]["observation"])

    def emit(kind, title, **data):
        if title == "Search action":
            event = events[index - 1]
            if any(event[k] != data[k] for k in ("step", "decision", "observation")):
                raise ValueError(f"Control action drift at step {index}")

    with TemporaryDirectory() as tmp:
        actual = question(
            SimpleNamespace(search=observe, get_document=observe),
            SimpleNamespace(run=run),
            FrozenMemory(query, saved["prior"]),
            SimpleNamespace(emit=emit, before=lambda *a, **k: None),
            Path(tmp),
            query,
            query,
            turn,
            True,
            lambda *a: None,
            candidate_check=True,
        )
    result = read_json(folder / "results.json")[turn]
    scored = score(mod, actual, row["answers"][turn])
    if actual != saved or any(result[k] != v for k, v in scored.items()):
        raise ValueError(f"Control checkpoint drift for task {row['id']}")
    return {"query": query, "context": actual["prior"], "source_turn": turn}


def snapshot_hash(snapshot):
    return sha256(
        json.dumps(snapshot, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def verify_prior(folder, snapshot, projection=None):
    """Rebuild the exact context given to the actor before reusing a checkpoint."""
    checkpoint = read_json(folder / "step-0.json")
    if checkpoint is None:
        return
    expected = snapshot["context"]
    if projection is not None:
        expected = projection(folder, snapshot, read_json(folder / "archive.json"))
    if checkpoint["prior"] != expected:
        raise ValueError("Replay checkpoint has different context")


def freeze(source, rows, mod, out, manifest, *, projection=None):
    old = read_json(source / "manifest.json")
    if old["status"] != "complete" or old["actor_protocol"] != "candidate-check-v1":
        raise ValueError("Expected a complete candidate check control")
    for key in (
        "task_ids",
        "dataset_sha256",
        "search_env_sha256",
        "index_sha256",
        "model",
        "route",
        "max_steps",
        "memory_tokens",
        "pcms_read_mode",
        "seed",
        "temperature",
        "embedding_model",
        "jev_model",
        "actor_thinking",
        "actor_output_limit",
        "author_commit",
    ):
        if old[key] != manifest[key]:
            raise ValueError(f"Control differs in {key}")
    turns = {row["id"]: len(row["questions"]) - 1 for row in rows}
    events = {key: [] for key in turns}
    for event in records(source / "timeline.jsonl"):
        if event["title"] == "Search action":
            data = event["data"]
            key = data["search_task"]
            if turns[key] == data["turn"]:
                events[key].append(data)
    frozen, hashes = [], {}
    for row in rows:
        key = row["id"]
        snapshot = reproduce(source / f"task-{key}", row, events[key], mod)
        path = out / f"task-{key}" / "snapshot.json"
        path.parent.mkdir(exist_ok=True)
        if path.exists() and read_json(path) != snapshot:
            raise ValueError("Frozen snapshot changed")
        if not path.exists():
            atomic_json(path, snapshot)
        verify_prior(path.parent, snapshot, projection)
        hashes[str(key)] = snapshot_hash(snapshot)
        frozen.append(
            {
                "id": key,
                "questions": [snapshot["query"]],
                "answers": [row["answers"][-1]],
                "snapshot": snapshot,
            }
        )
    manifest.update(
        case="Progressive Web Search · Frozen finals · Constraint ledger",
        actor_protocol=PROTOCOL,
        replay_from=source.name,
        snapshot_sha256=hashes,
        total_questions=len(rows),
        hypothesis=HYPOTHESIS,
        expected_results=EXPECTED,
    )
    return frozen
