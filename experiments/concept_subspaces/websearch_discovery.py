"""Adapter for the coverage trigger, independent clue pairs and entity intersections."""

import json

from . import entity_discovery as ed
from .websearch_actor import MAX_STEPS, query_key, validate
from .websearch_challenge import next_move
from .websearch_independent import FORMAT_ERROR, IndependentReader


class DiscoveryReader(IndependentReader):
    def structured(self, policy, data, schema):
        """Malformed optional proposals cannot terminate a question or invent support."""
        try:
            return self.ask(policy, data, schema)
        except ValueError as exc:
            if str(exc) != FORMAT_ERROR:
                raise
            if policy == ed.PLAN:
                result = {"role": "", "pairs": []}
            elif policy == ed.EXTRACT:
                result = {"entities": []}
            elif policy == ed.VALUE:
                result = {"verdict": "unknown", "sources": []}
            else:
                raise
            self.trace.emit(
                "error",
                "Unresolved structured evidence",
                turn=self.turn,
                stage=policy.splitlines()[0],
            )
            return result

    def start(self, state, action, step):
        original = None
        subject = ""
        if action.get("action") == "finish":
            if validate(action, {**state, "docs": {**self.docs, **state["docs"]}}):
                action.pop("review_input", None)
                return None
            original = dict(action)
            subject = original.pop("review_input")["subject"]
        request = self.request_parts()
        role, order = ed.investigation(request, self.query, self.structured)
        request["role"] = role
        grade = {"supported_conditions": [], "conflicts": []}
        if original:
            observed = self.observations(state)
            refs = {(v["docid"], v["quote"]): k for k, v in observed.items()}
            cited = {refs[x["docid"], x["quote"]]: x for x in original["citations"]}
            grade = ed.identity(request, subject, cited, self.checked)
        weak = ed.triggers(
            request["conditions"], grade["supported_conditions"], grade["conflicts"]
        )
        probes = (
            ed.plan_searches(
                request,
                order,
                state["local_winners"],
                state["queries"],
                MAX_STEPS - step + 1,
            )
            if weak
            else []
        )
        review = {
            "first_step": step,
            "subject": subject,
            "original": original,
            "request": request,
            "roles": {},
            "weak": weak,
            "initial_grade": grade,
            "probes": probes,
            "done": False,
        }
        state["challenge"] = review
        self.trace.emit(
            "memory",
            "Identity coverage",
            turn=self.turn,
            step=step,
            request=request,
            subject=subject,
            grade=grade,
            triggered=weak,
            probes=probes,
            proposed=original["argument"] if original else "",
        )
        return review

    def discover(self, state, review):
        req = review["request"]
        conditions = req["conditions"]
        records = self.observations(state)
        groups = ed.windows(records) if conditions else []
        scores = []
        for j, keys in enumerate(groups):
            context = json.dumps(
                {k: records[k]["quote"] for k in keys}, ensure_ascii=False
            )
            scores.append(
                self.checked(req["role"], context, conditions, question=ed.CLUE)
            )
            self.progress("Jev identifying clues", j + 1, len(groups))
        observations = {}
        shortlists = {}
        if groups:
            for j, (key, criterion) in enumerate(conditions.items(), 1):
                items = ed.excerpts(groups, scores, key, records)
                self.progress("Independent entity lists", j, len(conditions))
                observations[key] = ed.proposals(
                    criterion, req["role"], items, self.structured
                )
                shortlists[key] = list(items)
        rows, joins = ed.intersect(
            req["role"], conditions, observations, records, self.checked
        )
        review["intersections"] = rows[: ed.LIMIT]
        self.trace.emit(
            "memory",
            "Entity intersection",
            turn=self.turn,
            request=req,
            blocks=groups,
            scores=scores,
            shortlists=shortlists,
            observations=observations,
            joins=joins,
            rows=rows,
            selected=review["intersections"],
        )

    def review(self, state, action, step):
        review = state.get("challenge")
        if not review or "weak" not in review:
            review = self.start(state, action, step)
            if review is None:
                return
        planned = next_move(state, step)
        if "branch" not in planned and "intersections" not in review:
            self.discover(state, review)
            # A separate, bounded lookup can follow a source-linked subject.
            # It never feeds its name into the independent pair searches.
            if review["weak"] and step + 2 <= MAX_STEPS:
                for row in review["intersections"]:
                    if not row["supported"]:
                        continue
                    q = row["name"] + " " + review["request"]["field"]
                    if query_key(q) not in state["queries"]:
                        lookup = {
                            "kind": "entity",
                            "query": q,
                            "sources": row["sources"],
                            "hits": None,
                        }
                        review["probes"].append(lookup)
                        self.trace.emit(
                            "memory",
                            "Entity attribute lookup",
                            turn=self.turn,
                            probe=lookup,
                        )
                        planned = next_move(state, step)
                        break
        if "branch" in planned:
            action.clear()
            action.update(planned)
            return
        self.decide(state, action, step)

    def field_links(self, spaces, records, scores, request):
        # A value and its subject's identifying facts may be in different documents.
        top = sorted(scores, key=lambda k: -scores[k])[:24]
        for space in spaces:
            if "intersection" not in space["origins"]:
                continue
            pool = {k: records[k]["quote"] for k in top if k not in space["passages"]}
            if not pool:
                continue
            subject = space["focus"]
            links = self.checked(
                request["field"], subject, pool, question=ed.FIELD_LINK
            )
            extra = sorted(links, key=lambda k: -links[k])[:2]
            space["passages"].update({k: records[k] for k in extra})
            self.trace.emit(
                "memory",
                "Entity field candidates",
                turn=self.turn,
                subject=subject,
                scores=links,
                selected=extra,
            )

    def evaluate(self, request, candidates, incumbent):
        grades = []
        for i, candidate in enumerate(candidates, 1):
            self.progress("Subject and value checks", i, len(candidates))
            grades.append(ed.verify(request, candidate, self.checked, self.structured))
        # Unknown value evidence for the incumbent is not permission to switch
        # on equally weak identity support. Explicit conflicts do remove protection.
        if incumbent is not None:
            first = grades[incumbent]
            floor = 0
            if (
                not first["conflicts"]
                and first["value_check"]["verdict"] != "contradicted"
            ):
                floor = len(first["supported_conditions"])
            for i, g in enumerate(grades):
                if i != incumbent and 0 <= g["grade"] <= floor:
                    g["blocked_by_first"] = True
                    g["grade"] = -1
        return grades
