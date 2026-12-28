"""Connect answer review to the existing action budget and immutable archives."""

import json

from .contradictions import INSTRUCTIONS, SCHEMA, adjudicate, prepare_review
from .websearch_actor import MAX_STEPS, normalize, query_key
from .websearch_progress import ProgressReader


def redirect(state, action, verdict, block, step):
    """Spend the proposed finish on a discriminating search or an unread source."""
    action["proposed_answer"] = action["argument"]
    action["citations"] = []
    action["note"] = ("Conflict: " + block["reason"])[:160]
    if step < MAX_STEPS:
        for field in ("search", "backup"):
            text = normalize(verdict.get(field, ""))[:240]
            if text and query_key(text) not in state["queries"]:
                action.update(
                    action="search",
                    argument=text,
                    choice="check_candidate",
                    probe={
                        "candidate": block["subject"],
                        "test": block["requirement"],
                        "fit": "conflict",
                        "next_query": text,
                    },
                )
                return
        for doc in list(state.get("latest_hits", [])) + list(state["seen"]):
            if doc in state["seen"] and doc not in state["docs"]:
                action.update(action="get_document", argument=doc, choice="open:" + doc)
                return
    action.update(action="blocked_finish", argument=block["reason"])


class ReviewReader(ProgressReader):
    def prepare(self, state, menu, schema, evidence):
        super().prepare(state, menu, schema, evidence)
        if state.get("disputes"):
            menu["unresolved_conflicts"] = [
                {k: v for k, v in d.items() if k != "seen"} for d in state["disputes"]
            ]
            menu["conflict_rule"] = (
                "Seek a different subject using the original constraints. Only revisit "
                "a disputed answer with new source evidence directly resolving the "
                "mismatch. Explain the correction and cite that passage."
            )

    def proposal(self, state, move, menu):
        return prepare_review(
            self.query, move, menu["passages"], state.get("disputes", [])
        )

    def review(self, state, action, step):
        data = action["review_input"]
        disputes = state.setdefault("disputes", [])
        error = None
        for attempt in range(2):
            try:
                prompt = json.dumps(data, ensure_ascii=False)
                policy = INSTRUCTIONS
                if error:
                    policy += (
                        "\nRepair the previous output: "
                        + error
                        + ". Quote only supplied text exactly."
                    )
                raw = self.reviewer.run(prompt, policy, response_schema=SCHEMA)
                verdict, block = adjudicate(data, raw, disputes)
                break
            except ValueError as exc:
                error = str(exc)
                self.trace.emit(
                    "error",
                    "Invalid conflict review",
                    turn=0,
                    step=step,
                    attempt=attempt + 1,
                    error=error,
                )
        else:
            verdict = {"status": "invalid", "reason": error}
            block = data["dispute"]
        action.pop("review_input")
        action["review"] = {
            "subject": data["subject"],
            "answer": data["answer"],
            "verdict": verdict,
            "blocked": bool(block),
            "attempts": attempt + 1,
        }
        if block:
            redirect(state, action, verdict, block, step)
        self.trace.emit(
            "memory",
            "Contradiction review",
            turn=0,
            step=step,
            **action["review"],
            next_action=action["action"],
            argument=action["argument"],
        )

    def execute(self, env, state, action, step, act):
        if action["action"] == "blocked_finish":
            return {"error": "Unresolved contradiction: " + action["argument"]}
        return super().execute(env, state, action, step, act)
