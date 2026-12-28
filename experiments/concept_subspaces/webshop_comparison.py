"""Compare observed alternatives using the actor's interpretation of the current request."""

from decimal import Decimal
from hashlib import sha256
import json
import re


INSTRUCTION = """Interpret the user's comparison using only their request, prior evidence and inspected
listings. Return criteria in explicit priority order. Put the main objective before any secondary
preference. Each criterion needs a verbatim phrase from the request and a measured field and direction.
If the main objective cannot be represented, leave criteria empty. Eligibility is separate: identify
which listings match the requested identities, variants, constraints and available funds. Mark unknown
when the evidence is insufficient. Supply a short reason for each judgement and quote the applicable
eligibility conditions verbatim from the request. Do not rank the listings or invent measurements."""
ROLE_NOTE = """ Use comparison.leaders when choosing among the inspected eligible alternatives.
Follow the user's primary objective before tie-breakers. To return to a leader use its listing ID,
title and observed search. Check any unresolved alternatives and variants before purchase."""


def object_schema(fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def assessment_schema(ids):
    string = {"type": "string"}
    def enum(values):
        return {"type": "string", "enum": list(values)}
    return object_schema({
        "criteria": {"type": "array", "items": object_schema({
            "quote": string, "field": enum(["price", "rating"]), "direction": enum(["min", "max"])})},
        "eligibility_conditions": {"type": "array", "items": string},
        "listings": {"type": "array", "items": object_schema({
            "id": enum(ids), "status": enum(["eligible", "ineligible", "unknown"]), "reason": string})},
    })


def measurement(field, displayed):
    # Accept only a single value in the adapter's displayed unit. Ranges stay unresolved.
    prefix, _, value = displayed.partition(":")
    if prefix.casefold() != field:
        return None
    pattern = r"\$\s*(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?" if field == "price" else r"(\d+)(\.\d+)?"
    match = re.fullmatch(pattern, value.strip())
    return Decimal("".join(match.groups("")).replace(",", "")) if match else None


def rank_observations(request, items, assessment):
    criteria = assessment["criteria"]
    conditions = assessment["eligibility_conditions"]
    rows = assessment["listings"]
    if (not all(isinstance(part, list) for part in (criteria, conditions, rows)) or not criteria
            or any(c["field"] not in ("price", "rating") or c["direction"] not in ("min", "max")
                   or not c["quote"].strip() or c["quote"] not in request for c in criteria)
            or any(not q.strip() or q not in request for q in conditions)
            or len(rows) != len(items) or {r["id"] for r in rows} != set(items)
            or any(r["status"] not in ("eligible", "ineligible", "unknown") or not r["reason"].strip() for r in rows)):
        return {"leaders": [], "status": "incomplete assessment"}
    remaining = sorted(r["id"] for r in rows if r["status"] == "eligible")
    decision = {"criteria": criteria, "eligibility_conditions": conditions,
                "unknown": [r["id"] for r in rows if r["status"] == "unknown"]}
    for criterion in criteria:
        if len(remaining) < 2:
            break
        field = criterion["field"]
        values = {key: measurement(field, items[key].get(field, "")) for key in remaining}
        if None in values.values():
            return {**decision, "leaders": [], "status": f"missing comparable {field}"}
        optimum = (min if criterion["direction"] == "min" else max)(values.values())
        remaining = [key for key, value in values.items() if value == optimum]
    return {**decision, "status": "among inspected eligible listings",
            "leaders": [{"id": k, **{f: items[k].get(f) for f in ("title", "price", "rating", "search")}}
                        for k in remaining]}


def compare_observations(llm, request, context, items, cache, trace, turn, step):
    if len(items) < 2:
        return {"leaders": [], "status": "fewer than two inspected listings"}
    facts = {key: {k: v for k, v in row.items() if k != "search"} for key, row in items.items()}
    payload = {"request": request, "prior_evidence": context, "inspected": facts}
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    key = sha256(encoded.encode()).hexdigest()
    if key not in cache:
        raw = llm.run(encoded, system_prompt=INSTRUCTION, response_schema=assessment_schema(sorted(items)))
        try:
            assessment = json.loads(raw)
            result = rank_observations(request, items, assessment)
        except (ValueError, TypeError, KeyError, AttributeError):
            assessment = None
            result = {"leaders": [], "status": "unusable assessment"}
        trace.emit("action", "Observed alternatives compared", turn=turn, step=step,
                   evidence_hash=key, assessment=assessment, result=result)
        cache[key] = result
    return cache[key]
