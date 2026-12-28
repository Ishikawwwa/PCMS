"""Last decision on a single question. Preserve the supported-constraints trajectory."""

from . import linked_fields as fields
from .websearch_actor import MAX_STEPS, passages, query_key, validate
from .websearch_challenge import replacement
from .websearch_supported_constraints import SupportedConstraintsReader


class LinkedFieldsReader(SupportedConstraintsReader):
    def review(self, state, action, step):
        super().review(state, action, step)
        if action.get("action") == "finish" and "review" in action:
            self.plan_fields(state, action, step)

    def plan_fields(self, state, action, step):
        review = state["challenge"]
        field = review["request"]["field"]
        before = action["argument"]
        evidence = self.observations(state)
        quotes = fields.quoted_values(review["ranking"], field, before, evidence)
        prior = fields.previous(self.index.entries, self.docs, field, before)
        source = fields.witness(prior, self.query, evidence)
        query = ""
        if prior and prior["names"] and MAX_STEPS - step >= 2:
            probe = f"{prior['value']} {prior['names'][0]} {field}".strip()
            if query_key(probe) not in state["queries"]:
                query = probe
        # The pending submission, query and document queue are part of the ordinary
        # actor checkpoint. Resuming a lookup never calls the ranking model again.
        state["linked_fields"] = {
            "initial": dict(action),
            "field": field,
            "prior": prior,
            "witness": source,
            "quotes": quotes,
            "query": query,
            "hits": None if query else [],
            "start": step,
            "done": False,
        }
        self.event(
            "Linked field plan",
            step=step,
            before=before,
            field=field,
            prior=prior,
            witness=source,
            quotes=quotes,
            query=query,
            extra_actions_available=MAX_STEPS - step,
        )
        action.clear()
        action.update(self.next_field_action(state, step))

    def continuation(self, state, step):
        plan = state.get("linked_fields")
        if plan and not plan["done"]:
            return self.next_field_action(state, step)
        return super().continuation(state, step)

    def lookup(self, state, step):
        plan = state["linked_fields"]
        if plan["hits"] is None:
            if MAX_STEPS - step < 2:
                raise ValueError("Insufficient actions for a saved source lookup")
            return {"action": "search", "argument": plan["query"], "link_probe": True}
        for doc in plan["hits"]:
            if doc not in state["docs"]:
                if step >= MAX_STEPS:
                    raise ValueError("Invalid source lookup budget")
                return {"action": "get_document", "argument": doc, "link_probe": True}
        return None

    def execute(self, env, state, action, step, act):
        if not action.get("link_probe"):
            return super().execute(env, state, action, step, act)
        plan = state["linked_fields"]
        if plan["done"] or action != self.lookup(state, step):
            raise ValueError("Invalid pending source lookup")
        result = act(env, state, action)
        if action["action"] == "search":
            if not isinstance(result, list):
                raise ValueError("Expected search results for source lookup")
            # Standard hybrid search returns the six lexical hits first. Keep
            # the ordinary embedding request and charge the full action.
            prefix = dict.fromkeys(str(row["docid"]) for row in result[:6])
            unread = [
                doc
                for doc in prefix
                if doc not in self.docs and doc not in state["docs"]
            ]
            plan["hits"] = unread[: min(2, MAX_STEPS - step - 1)]
            self.event(
                "Linked field search",
                step=step,
                query=plan["query"],
                considered=list(prefix),
                opens=plan["hits"],
            )
        elif action["argument"] not in state["docs"]:
            raise ValueError("Linked source was not opened")
        return result

    def next_field_action(self, state, step):
        planned = self.lookup(state, step)
        if planned:
            return planned
        plan = state["linked_fields"]
        selected = dict(plan["initial"])
        before = selected["argument"]
        evidence = self.observations(state)
        link = None
        if plan["witness"]:
            fresh = {
                pid: item
                for doc in plan["hits"]
                for pid, item in passages(doc, state["docs"][doc]).items()
            }
            link = fields.corroborate(plan["prior"], plan["field"], fresh)
        rule, chosen, ids = "unchanged", None, []
        if link:
            rule, chosen, ids = "prior bridge", link, [plan["witness"], link["pid"]]
        elif len(plan["quotes"]) == 1:
            chosen = plan["quotes"][0]
            rule, ids = "quoted field", [chosen["pid"]]
        if chosen:
            refs = {pid: evidence[pid] for pid in ids}
            selected = replacement({"action": "finish"}, chosen["proposal"], refs)
            report = plan["initial"]["review"]
            selected["note"] = "Linked field decision · " + rule
            selected["review"] = {
                **report,
                "previous_winner": report["winner"],
                "winner": None,
                "selected": rule,
                "reason": selected["note"],
                "submitted": selected["argument"],
            }
            if validate(selected, {**state, "docs": {**self.docs, **state["docs"]}}):
                raise ValueError("Invalid linked source citation")
        decision = {
            "before": before,
            "after": selected["argument"],
            "rule": rule,
            "evidence_ids": ids,
            "support": chosen,
            "extra_actions": step - plan["start"],
        }
        plan.update(done=True, decision=decision)
        self.event("Linked field decision", step=step, **decision)
        return selected
