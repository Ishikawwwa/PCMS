"""Replay a frozen history with full concept memberships before source selection."""

from .lab_trace import atomic_json, read_json
from .linked_recall import routing_input
from .memberships import build_index, prioritize
from .overlap import ABOUT, classify
from .semantic_discovery import diverse, scan, sources
from .websearch_actor import BUDGET
from .websearch_overlap import EVENT, build, checkpoints
from .websearch_replay import records, snapshot_hash
from .websearch_semantic import PROTOCOL as INDEX_PROTOCOL
from .websearch_semantic import SemanticReader

PROTOCOL = "historical-memberships-first-v1"
HYPOTHESIS = (
    "The 6/11 overlap run filtered sources before assigning memberships. "
    "Some relevant archived passages never reached the concept index. "
    "Index all sources first and prioritize the strongest matches per query "
    "concept and across a shared label before applying the same shortlist."
)
EXPECTED = (
    "Score at least 7/11, retain all six overlap passes, and check that at "
    "least one recovered answer cites a newly promoted source excerpt visible "
    "in the first actor prompt. Require the passage to be absent from both "
    "the previous shortlist and the whole-query-only shortlist on the same scan. "
    "Verify complete membership coverage, frozen histories, actor and evaluator. "
    "Report exact matches, cost, unknown charges and time separately. "
    "A cited excerpt is evidence of use, not a causal estimate."
)


def catalogs(source, archive_root, manifest, *, write=False):
    """Regenerate the original catalog from committed pre-final records only."""
    from .concept_identity import linked_catalog

    hashes = {}
    for i in manifest["task_ids"]:
        directory = archive_root / f"task-{i}"
        archive = read_json(directory / "archive.json")
        catalog = linked_catalog(
            records(source / directory.name / "pcms_memory.jsonl"), archive
        )
        hashes[str(i)] = snapshot_hash(catalog)
        if write:
            path = directory / "concept-catalog.json"
            if path.exists() and read_json(path) != catalog:
                raise ValueError("Historical concept catalog changed")
            if not path.exists():
                atomic_json(path, catalog)
    return hashes


def get_catalog(folder):
    catalog = read_json(folder / "concept-catalog.json")
    if not isinstance(catalog, dict):
        raise TypeError("Missing historical concept catalog")
    manifest = read_json(folder.parent / "manifest.json", {})
    if manifest.get("entity_subspaces"):
        digest = manifest["catalog_sha256"][folder.name.removeprefix("task-")]
        if digest != snapshot_hash(catalog):
            raise ValueError("Different historical concept catalog")
    return catalog


def request_plan(query, catalog, call):
    from .concept_identity import resolve
    from .entity_subspaces import extract

    return resolve(extract(query, call, catalog), catalog, call)


def key_for(index, previous, entity_mode=False, catalog=None):
    protocol = PROTOCOL
    if entity_mode:
        from .entity_subspaces import PROTOCOL as protocol

        index = snapshot_hash([index, catalog])
    return snapshot_hash([protocol, index, previous, BUDGET])


def label_calls(folder, router=None):
    """Use only the current task's recorded replies for identical label prompts."""
    path = folder / "memory-router" / "author_calls.jsonl"
    cache = {}
    for row in records(path) if path.exists() else ():
        digest = snapshot_hash(row["messages"])
        if digest in cache and cache[digest] != row["response"].strip():
            raise ValueError("Inconsistent label checkpoint")
        cache[digest] = row["response"].strip()
    unused = set(cache)

    def call(prompt, instruction, *, response_schema):
        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": prompt},
        ]
        digest = snapshot_hash(messages)
        if digest not in cache:
            if router is None:
                raise ValueError("Missing membership label response")
            cache[digest] = router.run(
                prompt, instruction, response_schema=response_schema
            ).strip()
        unused.discard(digest)
        return cache[digest]

    return call, unused


def project_all(
    key,
    query,
    previous,
    rows,
    entries,
    discovery,
    call,
    judge,
    measure,
    progress,
    request=None,
):
    if request is not None:
        from .entity_subspaces import memberships, target_ids

        index = memberships(query, rows, request, judge, progress)
    else:
        index = build_index(query, rows, call, judge, progress)
    plan = prioritize(rows, index, discovery)
    if request is not None:
        first = [
            plan["individual"][eid]
            for eid in target_ids(request)
            if eid in plan["individual"]
        ]
        # A historical pointer is a candidate. Only reuse it if the
        # corresponding passage also matches this request in the full scan.
        linked = {}
        for eid in index["focus"]:
            eligible = set(request["entities"][eid]["source_ids"]).intersection(
                plan["matches"][eid]
            )
            if eligible:
                linked[eid] = min(
                    eligible, key=lambda k: (-index["scores"][eid][k], -discovery[k], k)
                )
        plan["direct"] = linked
        plan["order"] = list(dict.fromkeys([*first, *linked.values(), *plan["order"]]))
    # routing_input consumes only the order of its scores. Keep the original
    # document diversity and preview logic, then restore real discovery scores.
    priority = {k: -i for i, k in enumerate(plan["order"])}
    pool = routing_input(query, rows, entries, priority, judge)
    original = diverse(sorted(rows, key=lambda k: (-discovery[k], k)), rows, [], 12)
    chosen = [k for k in pool if k in rows]
    extra = {k: r for k, r in pool.items() if k not in rows}
    tags = {"focus": index["focus"], "labels": {k: index["labels"][k] for k in chosen}}
    if extra and request is not None:
        preview = memberships(query, extra, request, judge, lambda *_: None)
        tags["labels"].update(preview["labels"])
    elif extra:
        preview = classify(query, extra, call)
        if preview["focus"] != tags["focus"]:
            raise ValueError("Different query concepts for previews")
        tags["labels"].update(preview["labels"])

    def reuse(q, concept, items, *, question):
        if question != ABOUT:
            return judge(q, concept, items, question=question)
        pending = {k: t for k, t in items.items() if k not in rows}
        if pending and request is not None:
            supplement = preview["scores"][concept]
        else:
            supplement = (
                judge(q, concept, pending, question=question) if pending else {}
            )
        return {
            k: index["scores"][concept][k] if k in rows else supplement[k]
            for k in items
        }

    labels = {"identity": key, "ids": list(pool), "tags": tags}
    result = build(key, query, previous, pool, labels, discovery, reuse, measure)
    if request is not None:
        from .overlap import pack

        # Reserve one matching source per requested subject, within the same
        # memory budget. Neither a preview nor an unrelated clue fills its slot.
        promoted = []
        for eid in target_ids(request):
            eligible = [k for k in chosen if eid in tags["labels"][k]]
            if eligible:
                winner = max(eligible, key=lambda k: index["scores"][eid][k])
                if winner not in promoted:
                    promoted.append(winner)
        view = result["view"]
        view["order"] = [[k] for k in promoted] + [
            g for g in view["order"] if len(g) != 1 or g[0] not in promoted
        ]
        context, selected = pack(previous, pool, view, measure, BUDGET)
        if measure(context) > BUDGET:
            raise ValueError("Exceeded memory allowance")
        result.update(
            context=context, selected=selected, tokens=measure(context), request=request
        )
    summary = {
        "sources": len(rows),
        "labeled": sum(bool(v) for v in index["labels"].values()),
        "checks": sum(len(r) for r in index["scores"].values()),
        "matches": {c: len(m) for c, m in plan["matches"].items()},
        "individual": plan["individual"],
        "shared": plan["shared"],
        "witnesses": plan["witnesses"],
        "whole_query": original,
        "chosen": chosen,
        "promoted": [k for k in chosen if k not in original],
    }
    result["memberships"] = summary
    files = {
        "source-memberships.json": {"identity": key, "index": index, "plan": plan},
        "overlap-labels.json": labels,
        "overlap-recall.json": result,
    }
    return files, pool


class MembershipReader(SemanticReader):
    entity_mode = False

    def project(self, previous, router, measure):
        folder = self.path.parent
        idx = self.index
        catalog = get_catalog(folder) if self.entity_mode else None
        key = key_for(idx.identity, previous, self.entity_mode, catalog)
        checked = checkpoints(folder, key, self.judge)
        call, unused = label_calls(folder, router)
        request = None
        if self.entity_mode:
            self.trace.before("Extract original request entities", category="memory")
            request = request_plan(self.query, catalog, call)
            path = folder / "request-entities.json"
            if path.exists() and read_json(path) != request:
                raise ValueError("Different request entity checkpoint")
            if not path.exists():
                atomic_json(path, request)
            self.trace.emit("memory", "Request entity subspaces", **request)
        scan(self.query, idx.rows, self.judge, idx.scores, idx.checkpoint)

        def progress(stage, completed, total):
            self.trace.emit(
                "retrieval",
                "Membership coverage",
                stage=stage,
                completed=completed,
                total=total,
            )

        files, pool = project_all(
            key,
            self.query,
            previous,
            idx.rows,
            idx.entries,
            idx.scores,
            call,
            checked,
            measure,
            progress,
            request,
        )
        if unused:
            raise ValueError("Unmatched membership prompts")
        for name, value in files.items():
            path = folder / name
            if path.exists() and read_json(path) != value:
                raise ValueError("Different membership checkpoint: " + name)
            if not path.exists():
                atomic_json(path, value)
        result = files["overlap-recall.json"]
        self.trace.emit("memory", EVENT, **result, observations=pool)
        return result["context"]


class EntityReader(MembershipReader):
    entity_mode = True


def audit_entities(folder, snapshot, archive):
    return audit(folder, snapshot, archive, entity_mode=True)


def audit(folder, snapshot, archive, *, entity_mode=False):
    """Rebuild the entire index and shortlist from model calls and original inputs."""
    from tokenizers import Tokenizer

    from constraint_memory.config import verify_tokenizer

    from .run_live import ROOT

    query, previous = snapshot["query"], snapshot["context"]
    rows = sources(archive["entries"])
    identity = snapshot_hash([INDEX_PROTOCOL, snapshot_hash(archive), query])
    catalog = get_catalog(folder) if entity_mode else None
    key = key_for(identity, previous, entity_mode, catalog)
    recorded = {}
    pending = None
    request_event = None
    for event in records(folder / "timeline.jsonl"):
        if event["title"] == "Request entity subspaces":
            request_event = event["data"]
        if event["title"] == EVENT:
            projected = event["data"]
            break
        if event["title"] == "Jev relevance request":
            pending = event["data"]["payload"]
        if event["title"] == "Jev relevance response":
            state = pending["state"]
            for idx, answer in event["data"]["result"]["answers"].items():
                recorded[
                    (
                        state["query"],
                        state["concept"],
                        idx,
                        state["evidence"][idx],
                        pending["questions"][idx]["instructions"],
                    )
                ] = answer["noul"]
    else:
        raise ValueError("Missing full membership projection event")

    def replay(q, concept, items, *, question):
        try:
            return {
                k: recorded[(q, concept, k, v, question.format(id=k))]
                for k, v in items.items()
            }
        except KeyError:
            raise ValueError("Untraceable membership judgment") from None

    discovery = {}
    scan(query, rows, replay, discovery, lambda *_: None)
    if read_json(folder / "semantic-index.json") != {
        "identity": identity,
        "scores": discovery,
    }:
        raise ValueError("Different full source scan")
    call, unused = label_calls(folder)
    request = None
    if entity_mode:
        request = request_plan(query, catalog, call)
        if (
            request != request_event
            or read_json(folder / "request-entities.json") != request
        ):
            raise ValueError("Different request entity extraction")
    tokenizer = Tokenizer.from_file(str(verify_tokenizer(ROOT)[0]))
    files, pool = project_all(
        key,
        query,
        previous,
        rows,
        archive["entries"],
        discovery,
        call,
        replay,
        lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids),
        lambda *_: None,
        request,
    )
    if unused or any(
        read_json(folder / name) != value for name, value in files.items()
    ):
        raise ValueError("Different full membership checkpoint")
    result = files["overlap-recall.json"]
    if projected["observations"] != pool or any(
        projected[k] != v for k, v in result.items()
    ):
        raise ValueError("Different full membership projection")
    return result["context"]
