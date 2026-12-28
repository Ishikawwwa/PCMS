"""A bounded, checkpointed challenge to the first evidence-backed submission."""

import json
import re
from collections import defaultdict

from . import evidence_challenge as ec
from .websearch_actor import MAX_STEPS, passages, validate
from .websearch_matrix import MatrixReader


def probes(entries, origins):
    scores = {
        entries[k]["docid"]: v
        for k, v in origins.items()
        if entries[k]["kind"] == "lead"
    }
    leads = []
    for item in entries.values():
        if item["kind"] != "lead":
            continue
        text = item["text"]
        match = re.search(r"(?im)^title:\s*([^\n]+)", text)
        heading = match[1] if match else text.split("\n")[0][:100]
        leads.append((item["docid"], item["turn"], item["step"], heading, text))
    return ec.pivots(leads, scores)


def next_move(state, step):
    review = state["challenge"]
    if step < MAX_STEPS:
        for index, probe in enumerate(review["probes"]):
            if probe["hits"] is None:
                return {
                    "action": "search",
                    "argument": probe["query"],
                    "branch": index,
                    "choice": "test_lead",
                }
            for doc in probe["hits"]:
                if doc not in state["docs"] and doc not in probe.get("unavailable", []):
                    return {
                        "action": "get_document",
                        "argument": doc,
                        "branch": index,
                        "choice": "test_source",
                    }
    return {
        "review_stage": "Comparing evidence for the requested role",
        "review_input": {},
    }


def replacement(original, answer, refs):
    first = next(iter(refs))
    return {
        **original,
        "argument": answer,
        "choice": "finish:" + first,
        "keep": refs,
        "citations": list(refs.values()),
        "note": "Replaced after checking stronger evidence",
        "next_query": "",
    }


class ChallengeReader(MatrixReader):
    resolve_quoted_roles = True

    def initialize(self, state):
        super().initialize(state)
        state["local_winners"] = probes(self.index.entries, self.origin_scores)

    def continuation(self, state, step):
        if "challenge" in state and not state["challenge"]["done"]:
            return next_move(state, step)
        return None

    def execute(self, env, state, action, step, act):
        if "branch" not in action:
            return super().execute(env, state, action, step, act)
        probe = state["challenge"]["probes"][action["branch"]]
        result = act(env, state, action)
        if action["action"] == "search":
            hits = (
                list(dict.fromkeys(str(h["docid"]) for h in result))
                if isinstance(result, list)
                else []
            )
            probe["hits"] = hits[: ec.DEPTH]
        elif isinstance(result, dict) and result.get("error"):
            probe.setdefault("unavailable", []).append(action["argument"])
        return result

    def review(self, state, action, step):
        if "challenge" not in state or state["challenge"]["done"]:
            data = action.pop("review_input")
            if validate(action, {**state, "docs": {**self.docs, **state["docs"]}}):
                return
            single = len({c["docid"] for c in action["citations"]}) == 1
            targets = (
                ec.plan(state["local_winners"], state["queries"], MAX_STEPS - step + 1)
                if single
                else []
            )
            choices = (
                ec.roles(self.query, action["argument"], data["passages"])
                if self.resolve_quoted_roles
                else {}
            )
            state["challenge"] = {
                "original": dict(action),
                "subject": data["subject"],
                "roles": choices,
                "probes": targets,
                "first_step": step,
                "done": False,
            }
            self.trace.emit(
                "memory",
                "Provisional submission",
                turn=self.turn,
                step=step,
                subject=data["subject"],
                answer=action["argument"],
                citations=action["citations"],
                single_source=single,
                probes=targets,
                roles=choices,
            )
            move = next_move(state, step)
            if "branch" in move:
                action.clear()
                action.update(move)
                return
        self.decide(state, action, step)

    def decide(self, state, action, step):
        review = state["challenge"]
        original = review["original"]
        report = {
            "subject": review["subject"],
            "answer": original["argument"],
            "first_step": review["first_step"],
            "blocked": False,
            "selected": "first",
        }
        selected = original
        try:
            if review["roles"]:
                selected = self.check_role(review, report)
            if review["probes"]:
                selected = self.compare(review, state, selected, report)
        except ValueError as exc:
            if str(exc) != "Invalid candidate analysis after format repair":
                raise
            report["unresolved"] = str(exc)
        if validate(selected, {**state, "docs": {**self.docs, **state["docs"]}}):
            raise ValueError("Unverified evidence in provisional decision")
        report["submitted"] = selected["argument"]
        review["done"] = True
        action.clear()
        action.update(selected, review=report)
        self.trace.emit(
            "memory",
            "Provisional evidence decision",
            turn=self.turn,
            step=step,
            **report,
        )

    def check_role(self, review, report):
        original = review["original"]
        options = review["roles"]
        data = {
            "request": self.query,
            "first": original["argument"],
            "alternatives": options,
        }
        decision = self.ask(
            ec.ROLE, data, ec.obj(choice=ec.choice("keep", *options), reason=ec.TEXT)
        )
        report["role"] = dict(decision)
        if decision["choice"] == "keep":
            return original
        option = options[decision["choice"]]
        pid, answer = option["pid"], option["value"]
        evidence = {pid: option["context"]}
        score = self.checked(
            self.query,
            f"Original: {original['argument']}. Proposed replacement: {answer}.",
            evidence,
            question=ec.ROLE_JUDGE,
        )[pid]
        report["role"]["score"] = score
        if score < ec.THRESHOLD:
            return original
        report["selected"] = "role"
        return replacement(
            original,
            answer,
            {pid: {"docid": pid.split(":", 1)[0], "quote": option["context"]}},
        )

    def groups(self, review, state):
        candidates = []
        seen = set()
        parts = {}
        for probe in review["probes"]:
            docs = {
                d: state["docs"][d] for d in probe["hits"] or [] if d in state["docs"]
            }
            if len(docs) < 2 or frozenset(docs) in seen:
                continue
            seen.add(frozenset(docs))
            shared = ec.consensus(self.query, docs)
            candidates.append(
                {"query": probe["query"], "dates": shared, "docs": list(docs)}
            )
            for doc, text in docs.items():
                if doc not in parts:
                    parts[doc] = {k: v["quote"] for k, v in passages(doc, text).items()}
        all_parts = {k: text for p in parts.values() for k, text in p.items()}
        scores = {}
        ids = list(all_parts)
        for offset in range(0, len(ids), 12):
            batch = {k: all_parts[k] for k in ids[offset : offset + 12]}
            scores.update(
                self.checked(
                    self.query,
                    "Distinguishing facts or requested attribute.",
                    batch,
                    question=ec.PASSAGE,
                )
            )
        for group in candidates:
            group["passages"] = {
                k: {"docid": doc, "quote": text}
                for doc in group["docs"]
                for k, text in ec.shortlist(parts[doc], scores, group["dates"]).items()
            }
        candidates.sort(key=lambda g: -len(g["dates"]))
        self.trace.emit(
            "memory",
            "Independent source comparisons",
            turn=self.turn,
            scores=scores,
            groups=candidates,
        )
        return candidates

    def compare(self, review, state, first, report):
        groups = self.groups(review, state)
        if not groups:
            report["unresolved"] = "No complete source pair"
            return first
        data = {
            "request": self.query,
            "first": {
                "subject": review["subject"],
                "answer": first["argument"],
                "evidence": first["citations"],
            },
            "branches": [
                {
                    "shared_dates": g["dates"],
                    "passages": {k: p["quote"] for k, p in g["passages"].items()},
                }
                for g in groups
            ],
        }
        decision = self.ask(ec.COMPARE, data, ec.DECISION)
        report["comparison"] = dict(decision)
        refs = ec.proposed_citations(decision, groups)
        if not refs or ec.norm(decision["answer"]) == ec.norm(first["argument"]):
            if decision["decision"] == "replace":
                report["unresolved"] = "Unchanged answer or invalid evidence links"
            return first
        docs = defaultdict(list)
        for pid in sorted(
            refs, key=lambda k: (refs[k]["docid"], int(k.rsplit(":", 1)[1]))
        ):
            docs[refs[pid]["docid"]].append(refs[pid]["quote"])
        evidence = {
            d: {
                "subject": decision["subject"],
                "answer": decision["answer"],
                "text": " ".join(lines),
            }
            for d, lines in docs.items()
        }
        evidence["first"] = {
            "subject": review["subject"],
            "answer": first["argument"],
            "text": " ".join(c["quote"] for c in first["citations"]),
        }
        evidence = {k: json.dumps(v, ensure_ascii=False) for k, v in evidence.items()}
        identity = self.checked(
            self.query,
            "Test each subject on the same identifying conditions.",
            evidence,
            question=ec.IDENTITY,
        )
        field = self.checked(
            self.query,
            "Verify each proposed value for its subject.",
            evidence,
            question=ec.VALUE,
        )
        report.update(identity=identity, field=field)
        threshold = ec.THRESHOLD
        if (
            identity[refs[decision["identity"]]["docid"]] < threshold
            or field[refs[decision["value"]]["docid"]] < threshold
            or (
                identity["first"] > max(identity[d] for d in docs)
                and field["first"] > max(field[d] for d in docs)
            )
            or not all(max(identity[d], field[d]) >= threshold for d in docs)
        ):
            report["unresolved"] = (
                "Insufficient evidence for subject, value or second source"
            )
            return first
        report["selected"] = "alternative"
        return replacement(first, decision["answer"].strip(), refs)
