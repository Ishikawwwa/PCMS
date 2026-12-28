"""Opt into per-clue ranking of observed, unopened sources in the final challenge."""

from . import constraint_leads as leads
from . import evidence_challenge as ec
from .websearch_actor import MAX_STEPS
from .websearch_challenge import next_move
from .websearch_linked_fields import LinkedFieldsReader


class ConstraintLeadReader(LinkedFieldsReader):
    def select_previews(self, state, pool, scores, remaining):
        return leads.select(scores, min(3, ec.DEPTH + 1, remaining)), {}

    def reroute(self, state, move, step):
        # Enter only at the last planned challenge search. In either variant
        # the ordinary actor loop reserves the final action for submission.
        if not move or move.get("choice") != "test_lead" or "lead_review" in state:
            return move
        review = state["challenge"]
        branches = review["probes"]
        if move["branch"] != len(branches) - 1 or step >= MAX_STEPS:
            return move
        pool = leads.unread(
            self.index.entries, state["seen"], self.docs.keys() | state["docs"].keys()
        )
        if not pool:
            return move
        board = state["competition"]
        request = review.get("request") or self.request_parts()
        review["request"] = request
        needs = leads.gaps(request, board, review["subject"])
        focus = self.query
        scores = {}
        ids = sorted(pool)
        for pos, (key, text) in enumerate(needs.items()):
            scores[key] = {}
            for offset in range(0, len(ids), 12):
                batch = {doc: pool[doc] for doc in ids[offset : offset + 12]}
                scores[key].update(
                    self.checked(
                        text,
                        focus if key == "field" else "One unresolved condition",
                        batch,
                        question=leads.FIELD if key == "field" else leads.CLUE,
                    )
                )
                self.progress(
                    "Jev unread sources",
                    pos * len(ids) + len(scores[key]),
                    len(needs) * len(ids),
                )
        selected, details = self.select_previews(state, pool, scores, MAX_STEPS - step)
        state["lead_review"] = {
            "step": step,
            "conditions": needs,
            "pool_size": len(pool),
            "scores": scores,
            "selected": selected,
            "replaced_query": move["argument"] if selected else None,
            **details,
        }
        self.event("Unread sources ranked by constraint", **state["lead_review"])
        if not selected:
            return move
        for doc in selected:
            state["seen"].setdefault(doc, pool[doc])
        branches[-1] = {**branches[-1], "hits": list(selected), "direct": True}
        return next_move(state, step)

    def review(self, state, action, step):
        super().review(state, action, step)
        planned = self.reroute(state, action, step)
        if planned is not action:
            action.clear()
            action.update(planned)

    def continuation(self, state, step):
        return self.reroute(state, super().continuation(state, step), step)


class CoverageReader(ConstraintLeadReader):
    """A + B. Reuse the same scoring calls and verifier as the prior trial."""

    def select_previews(self, state, pool, scores, remaining):
        from .constraint_coverage import nominate

        opened = self.docs.keys() | state["docs"].keys()
        names = {
            key: row["name"]
            for key, row in state["competition"]["subjects"].items()
            if row["origin"].partition(":")[0] in opened
        }
        return nominate(names, pool, scores, remaining)
