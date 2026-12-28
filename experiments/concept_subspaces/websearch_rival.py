"""Keep a search opportunity after evidence is opened. No new model requests to plan it."""

from . import evidence_challenge as ec
from .candidate_matrix import contains
from .websearch_actor import MAX_STEPS, normalize, query_key
from .websearch_challenge import next_move, probes
from .websearch_stability import StabilityReader


def restored_candidates(entries, scores):
    """Reuse an evaluated span only where the document's preview lost its score.

    Preserve the original pool, heading and search provenance. Score a document
    once per pool. Do not mix the restored ordering into the actor's context.
    """
    sources, previews = {}, set()
    for key, score in scores.items():
        entry = entries[key]
        if entry["kind"] == "lead":
            previews.add(entry["docid"])
        elif entry["kind"] == "source":
            doc = entry["docid"]
            if doc not in sources or score > scores[sources[doc]]:
                sources[doc] = key

    annotated = dict(scores)
    for key, entry in entries.items():
        if entry["kind"] == "lead":
            doc = entry["docid"]
            if doc in sources and doc not in previews:
                annotated[key] = scores[sources[doc]]
    candidates = probes(entries, annotated)
    for item in candidates:
        doc = item["origin"]
        if doc in sources and doc not in previews:
            item["restored_from"] = sources[doc]
    return candidates


def cited_rivals(entries, earlier_docs, probe, subjects):
    """Nominate only for discovery. A prior answer carries no vote or score."""
    origin = probe["restored_from"]
    doc = probe["origin"]
    source = entries.get(origin, {})
    text = earlier_docs.get(doc)
    if source.get("kind") != "source" or source.get("docid") != doc or not text:
        return
    opened = normalize(text)
    passage = normalize(source["text"])
    if not passage or passage not in opened:
        return
    # Never use an earlier response to bypass a conflict or to reassign a
    # discovered name to a different source. Only consider absent subjects.
    known = {ec.norm(row["name"]) for row in subjects.values()}
    for key, entry in entries.items():
        if entry["kind"] != "decision":
            continue
        _, separator, value = entry["text"].partition("\nPrior response (unverified): ")
        name = normalize(value)
        label = ec.norm(name)
        if (
            not separator
            or not label
            or label == "unanswered"
            or label in known
            or not contains(passage, name)
        ):
            continue
        for i, ref in enumerate(entry.get("references", [])):
            if ref.get("docid") != doc:
                continue
            quote = normalize(ref.get("quote", ""))
            if quote and quote in opened and contains(quote, name):
                known.add(label)
                yield {
                    "name": name,
                    "origin": origin,
                    "source_link": {"decision": key, "citation": i, "docid": doc},
                }
                break


def _nominations(board, entries, earlier_docs, probe, include_cited):
    for key, subject in board["subjects"].items():
        if not board["checks"]["rows"].get(key, {}).get("conflicts"):
            yield subject
    if include_cited:
        yield from cited_rivals(entries, earlier_docs, probe, board["subjects"])


def reserve(state, entries, earlier_docs, step, *, include_cited=False, eligible_rival=False):
    """Spend one existing slot. Ineligible candidates consume no actions."""
    review = state["challenge"]
    ordinary = review["probes"]
    if (
        len(ordinary) < 2
        or step != review["first_step"]
        or not review["original"]
        or len({c["docid"] for c in review["original"]["citations"]}) != 1
    ):
        return None
    remaining = MAX_STEPS - step + 1
    pool = state["restored_candidates"]
    if not eligible_rival:
        # Preserve the first-only rule for previously registered protocols.
        ranked = ec.plan(pool, state["queries"], remaining)
        if not ranked or "restored_from" not in ranked[0]:
            return None
        pool = ranked[:1]
    elif remaining < 2 * (ec.DEPTH + 1) + 1:
        return None

    planned_docs = {p["origin"] for p in ordinary}
    planned_queries = {query_key(p["query"]) for p in ordinary}
    if eligible_rival:
        review["rival_scan"] = []
    for rank, candidate in enumerate(pool, 1):
        doc = candidate["origin"]
        key = query_key(candidate["query"])
        choice = None
        if "restored_from" not in candidate:
            reason = "no restored passage"
        elif doc in state["docs"]:
            reason = "already opened"
        elif doc in planned_docs or key in planned_queries:
            reason = "already planned"
        elif not key or key in state["queries"]:
            reason = "empty or previous query"
        else:
            # Only a selected probe costs a slot. Do not truncate the ranking
            # to the number of executable searches before filtering it.
            probe = {**candidate, "hits": None}
            choice = _nominate(state, entries, earlier_docs, probe, include_cited)
            reason = "selected" if choice else "no eligible nomination"
        if eligible_rival:
            review["rival_scan"].append({"rank": rank, "docid": doc, "reason": reason})
        if choice:
            return choice
    return None


def _nominate(state, entries, earlier_docs, probe, include_cited):
    review = state["challenge"]
    ordinary = review["probes"]
    doc = probe["origin"]
    board = state["competition"]
    for subject in _nominations(board, entries, earlier_docs, probe, include_cited):
        name = ec.norm(subject["name"])
        if (
            not name
            or name == ec.norm(review["subject"])
            or entries.get(subject["origin"], {}).get("docid") != doc
        ):
            continue
        previous = next(
            (
                hit
                for hit in reversed(state.get("discovery_searches", []))
                if f" {name} " in f" {ec.norm(hit['query'])} "
            ),
            None,
        )
        if previous:
            hits = previous["hits"]
            if not hits or any(
                d not in state["seen"] or d in earlier_docs or d in state["docs"]
                for d in hits
            ):
                continue
            probe["hits"] = list(hits)
        slot = len(ordinary) - 2
        choice = {
            "slot": slot,
            "subject": subject["name"],
            "subject_origin": subject["origin"],
            "replaced": ordinary[slot]["query"],
            "probe": probe,
            "reuse": previous,
        }
        if "source_link" in subject:
            choice["source_link"] = subject["source_link"]
        return choice
    return None


class RivalReader(StabilityReader):
    include_cited = False
    eligible_rival = False

    def initialize(self, state):
        super().initialize(state)
        # Keep this with the question checkpoint so a resumed read never needs
        # to reconstruct the scores from a prior process or another session.
        state["restored_candidates"] = restored_candidates(
            self.index.entries, self.origin_scores
        )

    def reroute(self, state, move, step):
        review = state.get("challenge")
        if (
            move
            and move.get("choice") == "test_lead"
            and review
            and step == review["first_step"]
            and "rival_check" not in review
        ):
            choice = reserve(
                state,
                self.index.entries,
                self.docs,
                step,
                include_cited=self.include_cited,
                eligible_rival=self.eligible_rival,
            )
            review["rival_check"] = choice
            if "rival_scan" in review:
                self.event("Rival eligibility scan", step=step, candidates=review["rival_scan"])
            if choice:
                slot = choice["slot"]
                review["probes"][slot] = dict(choice["probe"])
                self.event("Rival follow-up reserved", step=step, **choice)
                # With two probes the reserved slot is the very next move.
                move = next_move(state, step)
        return super().reroute(state, move, step)

    def execute(self, env, state, action, step, act):
        result = super().execute(env, state, action, step, act)
        if (
            "challenge" not in state
            and action["action"] == "search"
            and isinstance(result, list)
        ):
            ids = list(dict.fromkeys(str(row["docid"]) for row in result))
            state.setdefault("discovery_searches", []).append(
                {"step": step, "query": action["argument"], "hits": ids[: ec.DEPTH]}
            )
        review = state.get("challenge", {})
        choice = review.get("rival_check")
        if choice and action.get("branch") == choice["slot"]:
            branch = review["probes"][choice["slot"]]
            self.event(
                "Rival follow-up action",
                step=step,
                subject=choice["subject"],
                operation=action["action"],
                argument=action["argument"],
                hits=branch["hits"],
                reused=bool(choice["reuse"]),
            )
        return result


class CitedRivalReader(RivalReader):
    """Allow a verified earlier citation to supply a missing search candidate."""

    include_cited = True
