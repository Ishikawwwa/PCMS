"""An optional, single round of pair searches after the two-source reader."""

from . import constraint_pairs as pairs
from . import evidence_challenge as ec
from . import independent_answers as ia
from .websearch_actor import MAX_STEPS, passages, query_key
from .websearch_corroborated import CorroboratedReader


def candidate(row, evidence):
    return {
        "subject": row["subject"],
        "answer": row["answer"],
        "value_ids": row["values"],
        "refs": {k: evidence[k] for k in row["passages"]},
    }


class PairSearchReader(CorroboratedReader):
    def event(self, title, **fields):
        self.trace.emit("memory", title, turn=self.turn, **fields)

    def decide(self, state, action, step):
        # Replay the existing decision in full before checking any pair.
        super().decide(state, action, step)
        review = state["challenge"]
        winner = action["review"]["winner"]
        available = MAX_STEPS - step  # always reserve one submission
        strong = False
        if winner is not None:
            row = review["ranking"][winner]
            strong = pairs.protected(candidate(row, self.observations(state)), row)
        plan = (
            []
            if strong or available < 5
            else pairs.plan(
                self.query,
                review["request"]["conditions"],
                state["queries"],
                available - 3,
            )
        )
        self.event(
            "Constraint pair plan",
            step=step,
            answer=action["argument"],
            protected=strong,
            extra_actions_available=available,
            queries=plan,
        )
        if not plan:
            return
        state["pair_search"] = {
            "initial": dict(action),
            "start": step,
            "pairs": plan,
            "done": False,
        }
        action.clear()
        action.update(self.next_pair(state, step))

    def continuation(self, state, step):
        if "pair_search" in state and not state["pair_search"]["done"]:
            return self.next_pair(state, step)
        return super().continuation(state, step)

    def next_pair(self, state, step):
        run = state["pair_search"]
        remaining = MAX_STEPS - step
        for index, branch in enumerate(run["pairs"]):
            if branch["hits"] is None:
                # One search and open, then allow one heading search and two opens.
                if remaining < 5:
                    break
                return {
                    "action": "search",
                    "argument": branch["query"],
                    "pair_index": index,
                }
            for doc in branch["hits"]:
                if remaining and doc not in state["docs"]:
                    return {
                        "action": "get_document",
                        "argument": doc,
                        "pair_index": index,
                    }
        if "follow" not in run:
            fresh = {
                doc: state["docs"][doc] for b in run["pairs"] for doc in b["hits"] or []
            }
            scores = pairs.coverage(
                {
                    doc: [s["quote"] for s in passages(doc, text).values()]
                    for doc, text in fresh.items()
                },
                state["challenge"]["request"]["conditions"],
            )
            lead = max(scores, key=scores.get, default=None)
            query = pairs.heading(fresh[lead]) if lead else ""
            useful = bool(
                remaining >= 2 and query and query_key(query) not in state["queries"]
            )
            run["follow"] = {
                "lead": lead,
                "query": query,
                "hits": None if useful else [],
            }
            self.event(
                "Pair search follow-up",
                step=step,
                coverage=scores,
                lead=lead,
                query=query,
                scheduled=useful,
            )
        follow = run["follow"]
        if follow["hits"] is None:
            return {
                "action": "search",
                "argument": follow["query"],
                "pair_index": "follow",
            }
        for doc in follow["hits"]:
            if remaining and doc not in state["docs"]:
                return {
                    "action": "get_document",
                    "argument": doc,
                    "pair_index": "follow",
                }
        return {
            "review_input": {},
            "pair_review": True,
            "review_stage": "Checking sources from constraint pairs",
        }

    def execute(self, env, state, action, step, act):
        if "pair_index" not in action:
            return super().execute(env, state, action, step, act)
        run = state["pair_search"]
        idx = action["pair_index"]
        branch = run["follow"] if idx == "follow" else run["pairs"][idx]
        if step >= MAX_STEPS or action != self.next_pair(state, step):
            raise ValueError("Invalid pending pair action")
        # Use the same hybrid search and opened-document validation as ordinary actions.
        result = act(env, state, action)
        if action["action"] == "search":
            if not isinstance(result, list):
                raise ValueError("Pair search did not return a list of results")
            unread = dict.fromkeys(str(x["docid"]) for x in result)
            branch["hits"] = [
                d for d in unread if d not in self.docs and d not in state["docs"]
            ][: 2 if idx == "follow" else 1]
            self.event("Constraint pair search", step=step, branch=idx, **branch)
        elif action["argument"] not in state["docs"]:
            raise ValueError("Pair search document was not opened")
        return result

    def review(self, state, action, step):
        if not action.get("pair_review"):
            return super().review(state, action, step)
        run = state["pair_search"]
        review = state["challenge"]
        request = review["request"]
        spaces = self.new_spaces(run, state, request)
        additions, positions = self.read_spaces(request, spaces)
        action.clear()
        action.update(run["initial"])
        if additions:
            # Keep all existing proposals. The original submit action remains the
            # incumbent. Old Jev checks are read from this task's checkpoint.
            evidence = self.observations(state)
            prior = []
            origins = []
            cited = {}
            for row in review["ranking"]:
                old = candidate(row, evidence)
                if row["origin"] == "provisional":
                    cited = old["refs"]
                else:
                    prior.append(old)
                    origins.append(row["origin"])
            origins.extend(f"pair:{pos}" for pos in positions)
            self.rank_answers(
                state, action, step, request, prior + additions, origins, cited
            )
        run["done"] = True
        before = run["initial"]["argument"]
        self.event(
            "Pair search decision",
            step=step,
            before=before,
            after=action["argument"],
            changed=before != action["argument"],
            new_proposals=len(additions),
            extra_actions=step - run["start"],
        )

    def new_spaces(self, run, state, request):
        docs = [doc for b in run["pairs"] for doc in b["hits"] or []]
        if not docs:
            return []
        follow = run["follow"]
        groups = [{"docs": [doc], "dates": {}} for doc in docs]
        if follow["hits"]:
            linked = [follow["lead"], *follow["hits"]]
            groups.append(
                {
                    "docs": linked,
                    "dates": ec.consensus(
                        self.query, {d: state["docs"][d] for d in linked}
                    ),
                }
            )
        fresh = {}
        for doc in docs + follow["hits"]:
            fresh.update(passages(doc, state["docs"][doc]))
        field = self.rank(
            request["field"],
            "Find explicit values for this attribute only.",
            fresh,
            ia.LOCATE,
            "Jev pair attribute search",
        )
        relevance = self.rank(
            self.query,
            "Distinguishing facts or requested attribute.",
            fresh,
            ec.PASSAGE,
            "Jev pair source relevance",
        )
        spaces = ia.subspaces(fresh, {}, field, relevance, [], groups, {})
        self.event(
            "Pair evidence",
            field=field,
            relevance=relevance,
            spaces=[list(x["passages"]) for x in spaces],
        )
        return spaces
