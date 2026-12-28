"""Adapt candidate working memory to the baseline's action and citation protocol."""

from . import candidate_memory as bank
from .websearch_progress import ProgressReader

PROTOCOL = "historical-candidate-memory-v1"
HYPOTHESIS = (
    "Repeated pins about one candidate evicted a competing passage. Give each "
    "candidate a separate evidence record and reserve one of the existing five "
    "pins for each before filling the remaining slots. Compare the last actor "
    "view with a shadow last-five cache using the same successful selections."
)
EXPECTED = (
    "Same 11 development finals as progress-aware recall. Retain all five "
    "passes and recover at least two for 7/11 or better. At least 90% of "
    "candidates with a linked support passage before the last action should "
    "have support visible in the final prompt. Report multi-candidate cases "
    "and discovery separately. Keep 30 actions, five pins, no extra model "
    "stage, and under 10% cost growth including Jev and embeddings. "
    "Unknown charges make the full cost comparison uncertain."
)
POLICY = """
Use candidate_memory to keep different possible answers or subjects separate.
When passages are visible, add up to two short links for new evidence, including
a competing lead if present. For subject copy a name from the passage. For clue
use a few words. Relation means support, gap or conflict for that clue. Use []
if nothing new. These are working notes, not proof. Only visible passages
can be cited. An empty evidence list means the candidate is stored off screen.
To restore it use recall with just its ID in value. Compare alternatives before
answering. Keep all fields brief."""


class WorkingReader(ProgressReader):
    policy = ProgressReader.policy + POLICY

    def prepare(self, state, menu, schema, evidence):
        super().prepare(state, menu, schema, evidence)
        book = state.get("candidate_memory", {})
        rows = bank.view(book, evidence)
        if rows:
            menu["candidate_memory"] = rows
        if evidence:
            fields = {
                "subject": {"type": "string"},
                "passage": {"type": "string", "enum": list(evidence)},
                "clue": {"type": "string"},
                "relation": {"type": "string", "enum": ["support", "gap", "conflict"]},
            }
            schema["properties"]["links"] = {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": fields,
                    "required": list(fields),
                    "additionalProperties": False,
                },
            }
            schema["required"].append("links")
        self.trace.emit(
            "memory",
            "Candidate working memory",
            turn=0,
            step=len(state["history"]) + 1,
            rows=rows,
            pins=list(state["pinned"]),
        )

    def bind(self, state, move, action, evidence):
        if action["action"] == "finish":
            return
        book = state.get("candidate_memory", {})
        action["bindings"] = bank.links(move.get("links"), evidence, book)
        if action["action"] == "recall":
            for record in book.get("subjects", {}).values():
                if record["id"].casefold() == action["argument"].casefold():
                    action["restore"] = record["id"]
                    break

    def execute(self, env, state, action, step, act):
        if action.get("restore"):
            if state.get("recall_stalled"):
                raise ValueError("Restore requires an available recall action")
            state["recall_stalled"] = True
            state.pop("history_focus", None)
            self.trace.emit(
                "memory",
                "Recall progress",
                turn=0,
                step=step,
                focus=action["restore"],
                operation="recall",
                new=[],
                returned=0,
                stalled=True,
            )
            return {"restored": action["restore"]}
        return super().execute(env, state, action, step, act)

    def commit_pins(self, state, action, step):
        if action["action"] != "finish":
            state["pinned"] = bank.commit(
                state.setdefault("candidate_memory", {}),
                action.get("keep", {}),
                action.get("bindings", []),
                step,
                action.get("restore"),
            )
