"""Budgeted, checkpointed independent discovery before the first actor proposal."""

from . import adaptive_intersections as ai
from . import candidate_matrix as cm
from . import independent_entities as ie
from .websearch_actor import MAX_STEPS, normalize
from .websearch_adaptive import AdaptiveReader
from .websearch_challenge import probes
from .websearch_independent import FORMAT_ERROR


class IndependentEntityReader(AdaptiveReader):
    def isolated(self, policy, data, schema):
        try:
            return self.ask(policy, data, schema)
        except ValueError as exc:
            if str(exc) != FORMAT_ERROR:
                raise
            self.emit("Unresolved discovery output", stage=policy.splitlines()[0])
            return {
                ie.ORDER: {"ids": []},
                ie.FORM: {"query": ""},
                ie.NAMES: {"names": []},
            }[policy]

    def continuation(self, state, step):
        discovery = state.get("discovery")
        if discovery is None:
            if step != 1:
                raise ValueError("Missing discovery checkpoint")
            request = ai.plan(self.query, self.request_parts(), self.optional)
            plan = ie.branches(request, self.isolated)
            discovery = {"request": request, "plan": plan}
            state["discovery"] = discovery
            self.emit("Independent entity plan", request=request, branches=plan)
        if "grounded" in discovery:
            return super().continuation(state, step)
        if step >= MAX_STEPS:
            raise ValueError("Discovery exceeded its action allowance")
        for index, branch in enumerate(discovery["plan"]):
            if branch["hits"] is None:
                return {
                    "action": "search",
                    "argument": branch["query"],
                    "discovery_branch": index,
                }
        if "groups" not in discovery:
            self.enumerate_entities(state, discovery)
        for doc in discovery["opens"]:
            if doc not in state["docs"] and doc not in discovery.get("unavailable", []):
                return {
                    "action": "get_document",
                    "argument": doc,
                    "discovery_open": True,
                }
        grounded = ie.ground(
            discovery["groups"], discovery["chosen"], self.observations(state)
        )
        discovery["grounded"] = grounded
        self.emit("Source linked entities", grounded=grounded, step=step)
        return super().continuation(state, step)

    def enumerate_entities(self, state, discovery):
        saved = ie.previews(self.index.entries)
        groups = []
        for i, branch in enumerate(discovery["plan"], 1):

            def progress(n, total, i=i):
                self.progress(f"Independent clue {i}", n, total)

            proposals, scores = ie.discover(
                branch, saved, self.checked, self.isolated, progress
            )
            group = {"key": branch["key"], "scores": scores, "proposals": proposals}
            groups.append(group)
            self.emit("Independent entity candidates", **group)
        chosen, opens = ie.schedule(groups, self.docs)
        for doc in opens:
            # Historical result previews use the existing lead interface. The open
            # still spends one action and must return the exact requested source.
            if doc not in state["seen"]:
                state["seen"][doc] = saved[doc]
        discovery.update(groups=groups, chosen=chosen, opens=opens)
        self.emit("Independent source selection", chosen=chosen, opens=opens)

    def execute(self, env, state, action, step, act):
        if "discovery_branch" in action:
            branch = state["discovery"]["plan"][action["discovery_branch"]]
            if branch["hits"] is not None or branch["query"] != action["argument"]:
                raise ValueError("Changed independent search action")
            result = act(env, state, action)
            branch["hits"] = {
                str(row["docid"]): normalize(row["snippet"])[:600]
                for row in (result if isinstance(result, list) else [])
            }
            return result
        if action.get("discovery_open"):
            result = act(env, state, action)
            if isinstance(result, dict) and result.get("error"):
                state["discovery"].setdefault("unavailable", []).append(
                    action["argument"]
                )
            return result
        return super().execute(env, state, action, step, act)

    def initialize(self, state):
        discovery = state["discovery"]
        grounded = discovery["grounded"]
        request = discovery["request"]
        records = self.observations(state)
        anchors = [x["origin"] for x in grounded]
        items = list(
            dict.fromkeys(
                anchors
                + sorted(self.index.scores, key=lambda k: -self.index.scores[k])[:10]
            )
        )
        sources = {pid: records[pid]["quote"] for pid in items}
        board = cm.plan(
            self.query,
            sources,
            {
                "requirements": list(request["conditions"].values()),
                "candidates": [
                    {
                        "name": x["name"],
                        "origin": x["origin"],
                        "probe": request["conditions"].get(x["key"], ""),
                    }
                    for x in grounded
                ],
            },
        )
        board.update(sources=sources, leads={})
        board["checks"] = (
            cm.assess(self.query, board, sources, self.ask, self.checked)
            if sources and board["subjects"]
            else {"rows": {}, "issue": "", "probe": ""}
        )
        # The remaining actor and reviewer still have their ordinary local leads.
        lead_scores = {}
        for group in discovery["groups"]:
            for doc, score in group["scores"].items():
                lead_scores[doc] = max(score, lead_scores.get(doc, 0))
        ranks = {
            k: lead_scores[v["docid"]]
            for k, v in self.index.entries.items()
            if v["kind"] == "lead" and v["docid"] in lead_scores
        }
        state["local_winners"] = probes(self.index.entries, ranks)
        state["competition"] = board
        self.emit("Competing candidate subspaces", board=board, origin_scores=ranks)

    def begin(self, state, action, step):
        review = super().begin(state, action, step)
        if review is None:
            return None
        # A name alone is not a vote. ed.intersect must still verify membership
        # for the original clue against the linked passage.
        for item in state["discovery"]["grounded"]:
            if item["key"] in review["request"]["conditions"]:
                row = {"name": item["name"], "pid": item["origin"]}
                group = review["evidence"].setdefault(item["key"], [])
                if row not in group:
                    group.append(row)
        return review
