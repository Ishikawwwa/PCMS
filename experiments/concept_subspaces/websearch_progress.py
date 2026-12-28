"""Replay historical evidence with progress-aware action availability."""

from hashlib import sha256

from .lab_trace import read_json
from .websearch_actor import query_key
from .websearch_history import HistoryReader
from .websearch_replay import snapshot_hash

PROTOCOL = "historical-progress-v1"
HYPOTHESIS = (
    "Three historical replays each spent 25 actions recalling during mandatory "
    "inspection. Keep the required open action exclusive and pause explicit recall "
    "after a lookup adds no evidence until another action succeeds. Verify inspect "
    "menus, passage novelty and the next executed action after each stalled read."
)
EXPECTED = (
    "Replay all 11 finals against the completed historical-evidence run. Retain all "
    "five passes, recover at least two misses, score at least 7/11, reach step 30 on "
    "at most one task, and spend at most RUB 40 on the finals including Jev and "
    "embeddings. Exclude setup. Unknown charges prevent confirming cost compliance. "
    "No recall during mandatory inspection or immediately after a stale recall. "
    "Development cohort only."
)


def register(control, manifest):
    previous = read_json(control / "manifest.json")
    reviewing = bool(manifest.get("contradiction_review"))
    epistemic = bool(manifest.get("epistemic"))
    independent = bool(manifest.get("independent_clues"))
    working = bool(manifest.get("candidate_memory"))
    multihop = bool(manifest.get("multihop"))
    semantic = bool(manifest.get("semantic"))
    if manifest.get("linked_recall") and not semantic:
        raise ValueError("Linked recall requires semantic discovery")
    treatments = sum((epistemic, reviewing, independent, working, multihop, semantic))
    if treatments > 1:
        raise ValueError("Use one treatment at a time")
    expected_protocol = PROTOCOL if treatments else "historical-evidence-v1"
    if manifest.get("concept_sets"):
        from .websearch_linked import PROTOCOL as linked_protocol

        if not semantic or manifest.get("linked_recall"):
            raise ValueError("Use concept sets as the only semantic projection")
        expected_protocol = linked_protocol
    if manifest.get("relational_sets"):
        from .websearch_sets import PROTOCOL as direct_protocol

        if not manifest.get("concept_sets"):
            raise ValueError("Relational projection requires direct sets")
        expected_protocol = direct_protocol
    if manifest.get("overlap"):
        from .websearch_relations import PROTOCOL as relation_protocol

        if (
            not semantic
            or manifest.get("concept_sets")
            or manifest.get("linked_recall")
        ):
            raise ValueError("Use observation overlap as the only semantic projection")
        expected_protocol = relation_protocol
    if manifest.get("memberships_first"):
        from .websearch_overlap import PROTOCOL as overlap_protocol

        if not manifest.get("overlap"):
            raise ValueError("Memberships first requires the overlap projection")
        expected_protocol = overlap_protocol
    if manifest.get("entity_subspaces") and not manifest.get("memberships_first"):
        raise ValueError("Request entities must be indexed before source selection")
    if (
        not previous
        or previous["status"] != "complete"
        or previous["actor_protocol"] != expected_protocol
    ):
        raise ValueError("A completed historical-evidence control is required")
    for key in (
        "replay_from",
        "task_ids",
        "snapshot_sha256",
        "archive_sha256",
        "model",
        "route",
        "memory_tokens",
        "temperature",
        "seed",
        "max_steps",
        "actor_output_limit",
        "actor_thinking",
        "embedding_model",
        "jev_model",
        "index_sha256",
        "dataset_sha256",
        "search_env_sha256",
        "pcms_read_mode",
        "author_commit",
    ):
        if manifest[key] != previous[key]:
            raise ValueError("Different historical control: " + key)
    if manifest.get("relational_sets") or manifest.get("overlap"):
        for key in ("workers", "search"):
            if manifest[key] != previous[key]:
                raise ValueError("Different relation control: " + key)
        for filename, digest in previous["source_sha256"].items():
            if manifest.get("overlap") and filename in (
                "relational_sets.py",
                "websearch_relations.py",
                "websearch_sets.py",
                "set_recall.py",
                "concept_sets.py",
                "websearch_linked.py",
            ):
                continue
            if (
                filename not in ("run_websearch.py", "websearch_progress.py")
                and manifest["source_sha256"].get(filename) != digest
            ):
                raise ValueError("Changed direct-set dependency: " + filename)
    for i in manifest["task_ids"]:
        for field in ("snapshot", "archive"):
            saved = read_json(control / f"task-{i}" / f"{field}.json")
            if snapshot_hash(saved) != manifest[field + "_sha256"][str(i)]:
                raise ValueError("Historical control input changed")
    manifest.update(
        case="Progressive Web Search · Frozen finals · Progress-aware recall",
        actor_protocol=PROTOCOL,
        progress_from=control.name,
        hypothesis=HYPOTHESIS,
        expected_results=EXPECTED,
    )
    if semantic:
        from . import websearch_semantic as semantic_reader

        manifest.update(
            case="Progressive Web Search · Frozen finals · Jev semantic discovery",
            actor_protocol=semantic_reader.PROTOCOL,
            hypothesis=semantic_reader.HYPOTHESIS,
            expected_results=semantic_reader.EXPECTED,
        )
    if manifest.get("overlap"):
        from . import websearch_overlap as overlap

        manifest.update(
            case="Progressive Web Search · Frozen finals · Overlapping subspaces",
            actor_protocol=overlap.PROTOCOL,
            hypothesis=overlap.HYPOTHESIS,
            expected_results=overlap.EXPECTED,
        )
    if manifest.get("memberships_first"):
        from . import websearch_memberships as memberships

        manifest.update(
            case="Progressive Web Search · Frozen finals · Memberships first",
            actor_protocol=memberships.PROTOCOL,
            hypothesis=memberships.HYPOTHESIS,
            expected_results=memberships.EXPECTED,
        )
    if manifest.get("entity_subspaces"):
        from . import entity_subspaces as entities
        from .websearch_memberships import catalogs

        if manifest.get("catalog_sha256") != catalogs(
            control.parent / previous["replay_from"], control, manifest
        ):
            raise ValueError("Historical concept provenance mismatch")

        manifest.update(
            case="Progressive Web Search · Frozen finals · Request entities",
            actor_protocol=entities.PROTOCOL,
            hypothesis=entities.HYPOTHESIS,
            expected_results=entities.EXPECTED,
        )
    if manifest.get("linked_recall"):
        from . import websearch_linked as linked

        manifest.update(
            case="Progressive Web Search · Frozen finals · Source-linked recall",
            actor_protocol=linked.PROTOCOL,
            hypothesis=linked.HYPOTHESIS,
            expected_results=linked.EXPECTED,
        )
    if manifest.get("concept_sets"):
        from . import websearch_sets as sets

        if manifest.get("relational_sets"):
            from . import websearch_relations as sets
        manifest.update(
            case="Progressive Web Search · Frozen finals · "
            + (
                "Relational intersections"
                if manifest.get("relational_sets")
                else "Concept sets"
            ),
            actor_protocol=sets.PROTOCOL,
            hypothesis=sets.HYPOTHESIS,
            expected_results=sets.EXPECTED,
        )
    if multihop:
        from . import websearch_multihop as chains

        manifest.update(
            case="Progressive Web Search · Frozen finals · Multi-hop discovery",
            actor_protocol=chains.PROTOCOL,
            hypothesis=chains.HYPOTHESIS,
            expected_results=chains.EXPECTED,
        )
    if working:
        from . import websearch_working as memory

        manifest.update(
            case="Progressive Web Search · Frozen finals · Candidate memory",
            actor_protocol=memory.PROTOCOL,
            hypothesis=memory.HYPOTHESIS,
            expected_results=memory.EXPECTED,
        )
    if independent:
        from . import websearch_clues as clues

        manifest.update(
            case="Progressive Web Search · Frozen finals · Independent clues",
            actor_protocol=clues.PROTOCOL,
            hypothesis=clues.HYPOTHESIS,
            expected_results=clues.EXPECTED,
        )
    if epistemic:
        from . import websearch_epistemic as states

        manifest.update(
            case="Progressive Web Search · Frozen finals · Epistemic memory",
            actor_protocol=states.PROTOCOL,
            hypothesis=states.HYPOTHESIS,
            expected_results=states.EXPECTED,
        )
    if reviewing:
        from . import contradictions

        manifest.update(
            case="Progressive Web Search · Frozen finals · Contradiction review",
            actor_protocol=contradictions.PROTOCOL,
            hypothesis=contradictions.HYPOTHESIS,
            expected_results=contradictions.EXPECTED,
        )


def record_novelty(state, hits):
    """Compare delivered content, independent of query spelling, rank and hit IDs."""
    seen = set(state.get("delivered_evidence", []))
    added = []
    for key, item in hits.items():
        # Match the text the adapter actually exposes to the actor.
        text = item["text"] if item["kind"] == "source" else item["text"][:400]
        signature = sha256((item["kind"] + "\n" + query_key(text)).encode()).hexdigest()
        if signature not in seen:
            added.append(key)
            seen.add(signature)
    state["delivered_evidence"] = sorted(seen)
    return added


class ProgressReader(HistoryReader):
    def prepare(self, state, menu, schema, evidence):
        super().prepare(state, menu, schema, evidence)
        choices = menu["choices"]
        required = menu.get("check_stage") == "inspect"
        stalled = state.get("recall_stalled", False)
        if "recall" in choices and (required or stalled):
            choices.remove("recall")
            if stalled and not required:
                menu["strategy"] = (
                    "The last recall added no new evidence. Check another possibility, "
                    "open an unread source or answer from existing support if allowed."
                )
        if not choices:
            raise ValueError("No progress action available")
        schema["properties"]["choice"]["enum"] = choices

    def execute(self, env, state, action, step, act):
        name = action["action"]
        if name == "recall" and state.get("recall_stalled"):
            raise ValueError("Recall cannot bypass an outstanding progress action")
        observation = super().execute(env, state, action, step, act)
        if isinstance(observation, dict) and observation.get("error"):
            return observation
        state["recall_stalled"] = False
        if name in ("search", "recall") and state.get("history_focus"):
            key = state["history_focus"]
            hits = self.cache[key]["hits"]
            added = record_novelty(state, hits)
            state["recall_stalled"] = name == "recall" and not added
            action["recall_progress"] = {
                "new": added,
                "returned": len(hits),
                "stalled": state["recall_stalled"],
            }
            self.trace.emit(
                "memory",
                "Recall progress",
                turn=0,
                step=step,
                focus=key,
                operation=name,
                **action["recall_progress"],
            )
        return observation
