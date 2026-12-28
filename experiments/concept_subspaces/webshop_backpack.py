"""Expose observed WebShop decisions to the domain-independent backpack."""

import json
import re
from .backpack import Backpack, Source


class WebshopBackpack:
    def __init__(self, events, count, limit):
        self.memory = Backpack()
        self.count, self.limit = count, limit
        self.key = None
        self.context = ""
        for event in events:
            if event.kind == "tool" and event.id.endswith("-receipt"):
                self.memory.commit(Source(event.id, event.text))

    def read(self, context, items):
        key = json.dumps(items, sort_keys=True)
        if self.key != key:
            self.context = self.memory.pack(context, self.count, self.limit)
            self.key = key
        return self.context

    def remember(self, result, clauses):
        rows = {r["id"]: r for r in result.get("listing_decisions", [])}
        for leader in result.get("leaders", []):
            key = leader["id"]
            row = rows.get(key, {})
            text = " ".join(leader.get(k, "") for k in ("title", "rating", "price"))
            sources = [Source(key, text)]
            reason = row.get("reason", "")
            for rule, clause in clauses.items():
                if rule == row.get("rule_id") or re.search(rf"\b{re.escape(rule)}\b", reason) or clause in reason:
                    sources.append(Source(rule, clause))
            for criterion in result.get("criteria", []):
                for rule, clause in clauses.items():
                    if clause == criterion["quote"] and Source(rule, clause) not in sources:
                        sources.append(Source(rule, clause))
            self.memory.consider(key, f"Previously ranked first among observations then available. {reason[:450]}", sources)
