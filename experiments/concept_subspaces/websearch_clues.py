"""Spend the first actions on independent clue searches, then resume ProgressReader."""

from . import clues
from .lab_trace import atomic_json, read_json
from .websearch_actor import normalize, query_key
from .websearch_progress import ProgressReader
from .websearch_replay import records

PROTOCOL = "historical-independent-clues-v1"
HYPOTHESIS = (
    "Prior guesses contaminated early searches even when labeled hypothetical. "
    "Plan three different clues from just the request before any retrieval. "
    "Rank each result set independently with Jev, then expose overlaps and "
    "one strong archived source per clue before ordinary progress-aware actions."
)
EXPECTED = (
    "On the same 11 development finals retain five control passes and recover "
    "at least two for 7/11 or better. Check for the target or its identifying "
    "entity in displayed evidence on at least three of the six prior misses. "
    "Audit request-only planner messages, terms, ranks and action counts. "
    "Use at most 30 actions per final including initial searches. Target below "
    "RUB 40 including planner, Jev and embeddings, excluding setup."
)


class ClueReader(ProgressReader):
    def scheduled(self, step):
        if step > len(clues.FIELDS):
            return None
        path = self.path.with_name("clue-plan.json")
        saved = read_json(path)
        if saved is None:
            if step != 1:
                raise ValueError("Missing committed clue plan")
            directory = self.planner.directory
            log = directory / "author_calls.jsonl"
            if log.exists() and (calls := list(records(log))):
                raw = calls[-1]["response"]
            else:
                raw = self.planner.run(
                    self.query, clues.POLICY, response_schema=clues.SCHEMA
                )
            saved = clues.plan(self.query, raw)
            atomic_json(path, saved)
            self.trace.emit(
                "memory", "Independent clue plan", turn=0, step=step, **saved
            )
        if step > len(saved["queries"]):
            return None
        return {
            "action": "search",
            "argument": saved["queries"][step - 1],
            "clue": step,
        }

    def execute(self, env, state, action, step, act):
        result = super().execute(env, state, action, step, act)
        if "clue" not in action:
            return result
        if not isinstance(result, list):
            raise TypeError("A planned search did not return results")
        focus = action["argument"]
        snippets = {
            str(hit["docid"]): normalize(hit["snippet"])[:300] for hit in result
        }
        scores = self.judge(focus, focus, snippets) if snippets else {}
        ranked = [
            {"id": doc, "text": snippets[doc], "score": scores[doc]}
            for doc in sorted(snippets, key=lambda k: -scores[k])
        ]
        groups = state.setdefault("clue_results", [])
        groups.append(ranked)
        self.trace.emit(
            "memory", "Clue ranked", turn=0, step=step, query=focus, ranked=ranked
        )
        plan = read_json(self.path.with_name("clue-plan.json"))
        if step == len(plan["queries"]):
            combined = clues.fuse(groups, self.query)
            state["latest_hits"] = combined["order"]
            state["clue_summary"] = {
                "queries": plan["queries"],
                "top_documents": [[h["id"] for h in group[:3]] for group in groups],
                "shared_phrases": combined["overlap"],
            }
            self.trace.emit(
                "memory",
                "Combined clues",
                turn=0,
                step=step,
                **state["clue_summary"],
                order=combined["order"],
            )
        return result

    def prepare(self, state, menu, schema, evidence):
        summary = state.get("clue_summary")
        if not summary or len(state["history"]) != len(summary["queries"]):
            return super().prepare(state, menu, schema, evidence)
        menu["independent_clues"] = summary
        menu["strategy"] = (
            "Compare the clues. Shared phrases are leads only. Open a promising source to test the match."
        )
        # Restrict the first view to the same three historical source slots.
        # Subsequent actions use the unmodified cache and ordinary reader.
        focus = state.get("history_focus")
        if not focus:
            return super().prepare(state, menu, schema, evidence)
        chosen = {}
        for query in summary["queries"]:
            lookup = self.cache[query_key(query)]
            for pid, item in lookup["hits"].items():
                if item["kind"] == "source" and pid not in chosen:
                    chosen[pid] = item
                    break
        cache = self.cache
        try:
            self.cache = {"independent clues": {"hits": chosen}}
            super().prepare(
                {**state, "history_focus": "independent clues"}, menu, schema, evidence
            )
        finally:
            self.cache = cache
        self.trace.emit(
            "memory",
            "Clue handoff",
            turn=0,
            step=len(state["history"]) + 1,
            archived=list(chosen),
            visible=list(menu["unread"]),
        )


def audit(folder, question, history):
    """Reconstruct the initial plan without accessing the answer key."""
    plan = read_json(folder / "clue-plan.json")
    calls = list(records(folder / "planner" / "author_calls.jsonl"))
    expected = [
        {"role": "system", "content": clues.POLICY},
        {"role": "user", "content": question},
    ]
    if not calls or any(c["messages"] != expected for c in calls):
        raise ValueError("Planner received extra information")
    if plan != clues.plan(question, calls[-1]["response"]):
        raise ValueError("Saved plan differs from planner output")
    queries = plan["queries"]
    if [
        h["argument"]
        for h in history[: len(queries)]
        if h["action"] == "search" and not h.get("error")
    ] != queries:
        raise ValueError("Planned searches must use their original action slots")
    state = read_json(folder / "step-0.json")
    groups = state.get("clue_results", [])
    if len(groups) != len(queries) or any(
        [h["score"] for h in group] != sorted((h["score"] for h in group), reverse=True)
        for group in groups
    ):
        raise ValueError("Missing or unsorted clue ranking")
    return len(queries)
