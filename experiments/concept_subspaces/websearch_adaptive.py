"""Progressive search adapter for the adaptive, backward intersection trial."""

import json

from . import adaptive_intersections as ai
from . import entity_discovery as ed
from . import evidence_challenge as ec
from . import independent_answers as ia
from .websearch_actor import MAX_STEPS, query_key, validate
from .websearch_challenge import next_move
from .websearch_discovery import DiscoveryReader
from .websearch_independent import FORMAT_ERROR


class AdaptiveReader(DiscoveryReader):
    def optional(self, policy, data, schema):
        try:
            return self.ask(policy, data, schema)
        except ValueError as exc:
            if str(exc) != FORMAT_ERROR:
                raise
            self.emit("Unresolved interpretation", stage=policy.splitlines()[0])
            return {
                ai.ROUTE: {"owners": [], "subject": ""},
                ai.NEXT: {},
                ai.INTERPRET: {"values": []},
                ia.TIE: {"choice": "unresolved"},
            }[policy]

    def emit(self, title, **data):
        self.trace.emit("memory", title, turn=self.turn, **data)

    def continuation(self, state, step):
        review = state.get("challenge")
        if review and not review["done"]:
            return next_move(state, step)
        # Repeated rejections still consume actions. Hand the remaining budget to
        # investigation instead of waiting until only the submission slot remains.
        failures = sum(bool(x.get("error")) for x in state["history"])
        if (
            not review
            and "competition" in state
            and (failures >= 3 or step >= MAX_STEPS - 9)
        ):
            return {"review_input": {}, "review_stage": "Investigating missing facts"}
        return None

    def begin(self, state, action, step):
        first, subject = None, ""
        if action.get("action") == "finish":
            if validate(action, {**state, "docs": {**self.docs, **state["docs"]}}):
                action.pop("review_input", None)
                return None
            first = dict(action)
            subject = first.pop("review_input")["subject"]
        request = ai.plan(self.query, self.request_parts(), self.optional)
        grade = None
        if first:
            refs = {
                (r["docid"], r["quote"]): k for k, r in self.observations(state).items()
            }
            cited = {refs[x["docid"], x["quote"]]: x for x in first["citations"]}
            grade = {
                "name": subject,
                **ed.identity(request, subject, cited, self.checked),
            }
        review = {
            "first_step": step,
            "request": request,
            "original": first,
            "subject": subject,
            "initial_grade": grade,
            "done": False,
            "probes": [],
            "evidence": {},
            "windows": [],
            "scores": [],
            "rounds": [],
        }
        self.emit(
            "Backward plan",
            request=request,
            step=step,
            initial=grade,
            provisional=first["argument"] if first else "",
        )
        state["challenge"] = review
        return review

    def update_spaces(self, records, review):
        request = review["request"]
        tests = ai.criteria(request)
        groups, scores = review["windows"], review["scores"]
        seen = {pid for group in groups for pid in group}
        new = {pid: item for pid, item in records.items() if pid not in seen}
        added = ed.windows(new) if tests else []
        for i, block in enumerate(added, 1):
            text = json.dumps(
                {k: records[k]["quote"] for k in block}, ensure_ascii=False
            )
            scores.append(self.checked(request["role"], text, tests, question=ed.CLUE))
            groups.append(block)
            self.progress("Indexing new evidence", i, len(added))
        evidence = review["evidence"]
        layers = {}
        for key, criterion in tests.items():
            items = ed.excerpts(groups, scores, key, records)
            role = (
                f"{criterion} in the request for {request['field']}"
                if key.startswith("owner")
                else request["role"]
            )
            found = (
                ed.proposals(criterion, role, items, self.structured) if items else []
            )
            if key.startswith("owner"):
                layers[key] = found
                continue
            # Keep older grounded names even when a new source displaces the
            # previous window from a clue's top three. Each clue votes once.
            keep = evidence.setdefault(key, [])
            keep.extend(x for x in found if x not in keep)
        rows, links = ed.intersect(
            request["role"], request["conditions"], evidence, records, self.checked
        )
        paths, edges = ai.backward_paths(
            self.query, request, layers, records, self.checked
        )
        report = ai.gap_report(request, rows, paths, review["initial_grade"])
        review.update(paths=paths, intersections=rows[: ed.LIMIT])
        review["rounds"].append(report)
        self.emit(
            "Intersection update",
            round=len(review["rounds"]),
            added=added,
            scores=scores[-len(added) :] if added else [],
            observations=evidence,
            rows=rows,
            joins=links,
            owner_spaces=layers,
            edges=edges,
            paths=paths,
            **report,
        )
        return report

    def leads(self, state):
        snippets = {}
        for entry in self.index.entries.values():
            if entry["kind"] == "lead":
                parts = snippets.setdefault(entry["docid"], [])
                if entry["text"] not in parts:
                    parts.append(entry["text"])
        result = []
        for item in state["local_winners"]:
            doc = item["origin"]
            if doc in state["docs"] or doc in self.docs:
                continue
            clips = snippets.get(doc, [])
            preview = (
                " ".join(dict.fromkeys([clips[0][:400], clips[-1][-260:]]))
                if clips
                else item["query"]
            )
            result.append({"origin": doc, "query": item["query"], "preview": preview})
            if len(result) == 24:
                break
        return result

    def investigate(self, state, review, report, step):
        previous = state["queries"]
        probes = review["probes"]
        if step + 2 > MAX_STEPS or len(probes) >= ec.MAX_PROBES:
            return None
        request = review["request"]
        if not report["weak"] and report["depth"] == len(request["owners"]):
            if probes and probes[-1]["kind"] == "entity":
                return None
            if (
                not probes
                and review["initial_grade"]
                and not review["initial_grade"]["conflicts"]
                and len(review["initial_grade"]["supported_conditions"]) >= 2
            ):
                return None
            name = report["subject"]
            text = name + " " + request["field"]
            if name and query_key(text) not in previous:
                return {
                    "kind": "entity",
                    "target": "field",
                    "query": text,
                    "hits": None,
                }
            return None
        return ai.next_probe(
            self.query,
            request,
            report,
            review["paths"],
            review["intersections"],
            self.leads(state),
            previous,
            self.optional,
        )

    def review(self, state, action, step):
        review = state.get("challenge") or self.begin(state, action, step)
        if review is None:
            return
        planned = next_move(state, step)
        if "branch" not in planned:
            records = self.observations(state)
            report = self.update_spaces(records, review)
            probe = self.investigate(state, review, report, step)
            if probe:
                review["probes"].append(probe)
                self.emit(
                    "Adaptive search", step=step, missing=report["gaps"], probe=probe
                )
                planned = next_move(state, step)
        if "branch" in planned:
            action.clear()
            action.update(planned)
            return
        self.decide(state, action, step)

    def execute(self, env, state, action, step, act):
        result = super().execute(env, state, action, step, act)
        if (
            "branch" in action
            and action["action"] == "search"
            and isinstance(result, list)
        ):
            # Leave one action for submission. Do not pay again to open archived documents.
            probe = state["challenge"]["probes"][action["branch"]]
            ids = dict.fromkeys(str(x["docid"]) for x in result)
            unopened = [d for d in ids if d not in self.docs and d not in state["docs"]]
            probe["hits"] = unopened[: min(ec.DEPTH, max(0, MAX_STEPS - step - 1))]
        return result

    def collect(self, state, request, review):
        self.paths = review["paths"]
        self.records = self.observations(state)
        spaces, cited = super().collect(state, request, review)
        for path in self.paths:
            keys = list(dict.fromkeys(x["pid"] for x in path))
            focus = path[0]["name"]
            linked = {k: self.records[k] for k in keys}
            for other in spaces:
                if (
                    "intersection" in other["origins"]
                    and other["focus"] == focus
                    and keys[0] in other["passages"]
                ):
                    linked.update(other["passages"])
            spaces.append(
                {
                    "origins": ["backward"],
                    "focus": focus,
                    "passages": linked,
                }
            )
        self.emit("Backward evidence", paths=self.paths)
        return spaces, cited

    def refine(self, request, candidates, grades, origins, winner, reason):
        original = winner
        start = len(candidates)
        for candidate in ai.alternatives(
            self.records,
            candidates[:],
            self.paths,
            request["field"],
            self.optional,
            self.emit,
        ):
            grade = ed.verify(request, candidate, self.checked, self.structured)
            grade["role"] = candidate["role"]
            candidates.append(candidate)
            grades.append(grade)
            origins.append("interpretation")
        # A first answer remains protected on equally strong identity evidence.
        # Only a verified field can replace it. A contradicted value loses this protection.
        floor = -1
        if winner is not None:
            first = grades[winner]
            if (
                not first["conflicts"]
                and first["value_check"]["verdict"] != "contradicted"
            ):
                floor = len(first["supported_conditions"])
        eligible = [i for i in range(start, len(grades)) if grades[i]["grade"] > floor]
        if eligible:
            pick, why = ia.select(
                self.query,
                [candidates[i] for i in eligible],
                [grades[i] for i in eligible],
                None,
                self.optional,
            )
            if pick is not None:
                winner, reason = eligible[pick], "Verified alternative. " + why
        self.emit(
            "Interpretation review",
            prior=original,
            checked=len(grades) - start,
            floor=floor,
            eligible=eligible,
            winner=winner,
        )
        return winner, reason
