"""Apply a single evidence comparison after all ordinary and pair searches."""

from .supported_constraints import compare
from .websearch_actor import validate
from .websearch_challenge import replacement
from .websearch_constraint_pairs import PairSearchReader


class SupportedConstraintsReader(PairSearchReader):
    def review(self, state, action, step):
        super().review(state, action, step)
        # The parent can defer a decision for a probe or a round of pair searches.
        if action.get("action") != "finish" or "review" not in action:
            return
        self.compare_submission(state, action, step)

    def compare_submission(self, state, action, step):
        report = action["review"]
        challenge = state["challenge"]
        rows = challenge["ranking"]
        result = compare(rows, report["winner"])
        before = action["argument"]
        if result["changed"]:
            row = rows[result["winner"]]
            original = row["origin"] == "provisional"
            if original:
                selected = dict(challenge["original"])
            else:
                evidence = self.observations(state)
                refs = {pid: evidence[pid] for pid in row["passages"]}
                selected = replacement({"action": "finish"}, row["answer"], refs)
            if validate(selected, {**state, "docs": {**self.docs, **state["docs"]}}):
                raise ValueError("Stronger answer failed citation validation")
            action.clear()
            action.update(selected)
            action["note"] = result["reason"]
            action["review"] = {
                **report,
                "selected": "first" if original else "independent",
                "reason": result["reason"],
                "winner": result["winner"],
                "submitted": selected["argument"],
            }
        challenge["supported_constraints"] = result
        self.event(
            "Supported constraints decision",
            step=step,
            before=before,
            after=action["argument"],
            conditions=challenge["request"]["conditions"],
            **result,
        )
