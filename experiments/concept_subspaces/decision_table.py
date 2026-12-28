"""A request-local projection of source-linked alternatives and their eligibility."""

from decimal import Decimal
import json

from .live_memory import Evidence


class DecisionTable:
    def __init__(self, memory, scope, count, preference, maximize):
        self.memory = memory
        self.prefix = f"{scope}-comparison-"
        self.preference = preference
        self.maximize = maximize
        self.rows = {i: {"status": "unresolved"} for i in range(1, count + 1)}
        for event in memory.events.values():
            if event.kind == "action" and event.id.startswith(self.prefix):
                entry = json.loads(event.text)
                self.rows[entry["index"]] = entry["row"]

    def update(self, index, step, row):
        if self.rows[index] == row:
            return
        for key in row["sources"]:
            if self.memory.events[key].kind != "tool":
                raise ValueError("A decision row requires observed sources")
        entry = json.dumps({"index": index, "row": row}, ensure_ascii=False)
        self.memory.observe(Evidence(f"{self.prefix}{step}-{index}", "action", entry), verbatim=True)
        self.rows[index] = row

    def unresolved(self):
        return [i for i, row in self.rows.items() if row["status"] == "unresolved"]

    def leaders(self):
        if self.unresolved():
            return []
        scores = {row["entity"]: Decimal(row["value"]) for row in self.rows.values()
                  if row["status"] == "eligible" and row["value"] is not None}
        if not scores:
            return []
        best = (max if self.maximize else min)(scores.values())
        return [entity for entity, value in scores.items() if value == best]

    def render(self):
        lines = [f"Compare {self.preference}, {'higher' if self.maximize else 'lower'} preferred."]
        for i, row in self.rows.items():
            value = row.get("value")
            lines.append(f"{i} | {row.get('entity', '?')} | {row['status']} | "
                         f"{value if value is not None else 'unavailable'} | {row.get('title', '')} "
                         f"{' '.join(row.get('reasons', []))}")
        return "\n".join(lines)
