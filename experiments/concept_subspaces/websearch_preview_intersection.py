"""Use agreement between two existing rankings to spend a weak follow-up on a source."""

from .constraint_leads import unread
from .constraint_pairs import heading
from .websearch_actor import MAX_STEPS, query_key
from .websearch_constraint_evidence import ConstraintEvidenceReader


def intersect(local, scores, supported, available):
    """Best remaining previews per unsatisfied clue ∩ previous search-group winners.

    Compare full-request scores only within the intersection. Scores for
    different conditions are not calibrated against one another.
    """
    if len(set(supported)) >= 2:
        return None
    winners = {p["origin"]: p["score"] for p in local}
    matches = {}
    for key, row in scores.items():
        if key == "field" or key in supported:
            continue
        pool = row.keys() & available
        if not pool:
            continue
        best = max(row[doc] for doc in pool)
        for doc in sorted(pool & winners.keys()):
            if row[doc] == best:
                matches.setdefault(doc, {"score": winners[doc], "clues": {}})
                matches[doc]["clues"][key] = best
    if matches:
        doc = min(matches, key=lambda d: (-matches[d]["score"], d))
        return {"source": doc, "matches": matches}


class PreviewIntersectionReader(ConstraintEvidenceReader):
    """Change only the heading follow-up. Keep the existing evidence and finish rules."""

    def next_pair(self, state, step):
        move = super().next_pair(state, step)
        run = state["pair_search"]
        if (
            move.get("pair_index") != "follow"
            or move["action"] != "search"
            or "intersection" in run
            or "lead_review" not in state
            or step >= MAX_STEPS
        ):
            return move
        winner = run["initial"]["review"]["winner"]
        if winner is None:
            return move
        supported = state["challenge"]["ranking"][winner]["supported_conditions"]
        pool = unread(
            self.index.entries, state["seen"], self.docs.keys() | state["docs"].keys()
        )
        choice = intersect(
            state["local_winners"],
            state["lead_review"]["scores"],
            supported,
            pool.keys(),
        )
        if not choice:
            return move
        doc = choice["source"]
        run["intersection"] = {
            **choice,
            "step": step,
            "replaced_query": move["argument"],
            "supported": supported,
        }
        self.event("Unread preview intersection", **run["intersection"])
        # A previous turn may be the only place the preview was observed.
        # Make it available to the regular tool validator, never to the scorer.
        state["seen"].setdefault(doc, pool[doc])
        run["follow"] = {"lead": doc, "hits": [doc], "query": ""}
        return super().next_pair(state, step)

    def execute(self, env, state, action, step, act):
        result = super().execute(env, state, action, step, act)
        run = state.get("pair_search", {})
        if action.get("pair_index") != "follow" or "intersection" not in run:
            return result
        chosen = run["intersection"]
        remaining = MAX_STEPS - step - 1  # Reserve submission.
        if step == chosen["step"]:
            doc = chosen["source"]
            if action["action"] != "get_document" or action["argument"] != doc:
                raise ValueError("Unexpected intersection opening")
            # Give the newly opened document its own normal independent read.
            # Reuse the existing heading search for corroboration if it fits.
            run["pairs"].append({"hits": [doc], "intersection": True})
            query = heading(state["docs"][doc])
            search = (
                remaining >= 2 and query and query_key(query) not in state["queries"]
            )
            run["follow"] = {
                "lead": doc,
                "query": query,
                "hits": None if search else [],
            }
            self.event(
                "Intersection source opened",
                step=step,
                source=doc,
                follow_up=query if search else None,
            )
        elif action["action"] == "search":
            # The normal heading branch can schedule two opens. This branch
            # already spent one on the direct source. Never review an unopened hit.
            run["follow"]["hits"] = run["follow"]["hits"][:remaining]
        return result
