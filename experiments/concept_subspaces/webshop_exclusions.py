"""Ground listing-level eligibility decisions in the visible request and storefront."""

import json
import re
from hashlib import sha256

from .webshop_comparison import measurement, object_schema, rank_observations


NOTE = """ Use the per-listing eligibility decisions. An unknown listing has not been ruled out.
Inspect missing evidence when it could change the winner. Avoid a verified ineligible listing."""


def request_clauses(request):
    parts = re.split(r"\n+|(?<=[.!?;])\s+", request)
    return {f"R{i}": value for i, value in enumerate((p.strip() for p in parts if p.strip()), 1)}


def schema(ids, clauses, *, review):
    string = {"type": "string"}
    def enum(values):
        return {"type": "string", "enum": list(values)}
    fields = {"listings": {"type": "array", "items": object_schema({
        "id": enum(ids), "status": enum(["eligible", "ineligible", "unknown"]), "reason": string,
        "rule_id": enum(["", *clauses]), "rule_trigger": string, "listing_quote": string})}}
    if not review:
        fields["criteria"] = {"type": "array", "items": object_schema({
            "rule_id": enum(clauses), "field": enum(["price", "rating"]), "direction": enum(["min", "max"])})}
    return object_schema(fields)


INSTRUCTIONS = """Use only the supplied numbered request clauses, prior evidence and inspected facts.
For each supplied listing decide eligibility for this request, including requested identities, variants,
constraints and funds. To exclude, cite the ID of the actual applicable clause, its exact operative words
in rule_trigger, and the exact attribute text from that listing in listing_quote. The subject, polarity,
and scope must apply; similar words or a prohibition for a different subject are insufficient. Explain
how the observation violates the cited condition. If unclear, use unknown. For eligible and unknown,
the citation fields may be empty. Never invent facts or rank candidates."""


def ask(llm, payload, instruction, response_schema):
    raw = llm.run(json.dumps(payload, ensure_ascii=False), system_prompt=instruction, response_schema=response_schema)
    try:
        value = json.loads(raw)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def resolve_rows(claims, facts, clauses):
    rows = []
    for key, item in facts.items():
        hits = [r for r in claims if isinstance(r, dict) and r.get("id") == key] if isinstance(claims, list) else []
        fallback = {"id": key, "status": "unknown", "reason": "Missing or unsupported listing judgement."}
        row = hits[0] if len(hits) == 1 else {}
        if row.get("status") not in ("eligible", "unknown", "ineligible") or not isinstance(row.get("reason"), str) or not row["reason"].strip():
            rows.append(fallback)
            continue
        if row["status"] == "ineligible":
            clause = clauses.get(row.get("rule_id")) if isinstance(row.get("rule_id"), str) else None
            trigger, quote = row.get("rule_trigger"), row.get("listing_quote")
            sources = [item.get(field, "") for field in ("title", "rating", "price")] + list(item.get("details", {}).values())
            if not (clause and isinstance(trigger, str) and trigger.strip() and trigger in clause
                    and isinstance(quote, str) and quote.strip() and any(quote in s for s in sources)):
                rows.append(fallback)
                continue
        rows.append(row)
    return rows


def could_compete(item, leader, criteria):
    if not leader or not criteria:
        return True
    for criterion in criteria:
        field = criterion["field"]
        value, best = (measurement(field, row.get(field, "")) for row in (item, leader))
        if value is None or best is None:
            return True
        if value != best:
            return value < best if criterion["direction"] == "min" else value > best
    return True


def cited_comparison(llm, request, context, items, cache, trace, turn, step, checkout_ready):
    if not items:
        return {"leaders": [], "status": "no inspected listings"}
    clauses = request_clauses(request)
    facts = {k: {f: v for f, v in item.items() if f != "search"} for k, item in items.items()}
    payload = {"clauses": clauses, "prior_evidence": context, "inspected": facts}
    digest = sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    review_key = digest + "-review"
    if review_key in cache:
        return cache[review_key]

    def save(key, assessment, result):
        trace.emit("action", "Observed alternatives compared", turn=turn, step=step,
                   evidence_hash=key, clauses=clauses, assessment=assessment, result=result)
        cache[key] = result

    def ranked(criteria, rows):
        result = rank_observations(request, items, {"criteria": criteria, "eligibility_conditions": [], "listings": rows})
        return {**result, "criteria": criteria, "listing_decisions": rows}

    if digest not in cache:
        report = ask(llm, payload, INSTRUCTIONS + " Give explicit numeric criteria in priority order, citing each clause ID. "
                     "Use an empty list if no numeric objective applies.", schema(facts, clauses, review=False))
        criteria = []
        supplied = report.get("criteria")
        for c in supplied if isinstance(supplied, list) else []:
            if (not isinstance(c, dict) or not isinstance(c.get("rule_id"), str) or c["rule_id"] not in clauses
                    or c.get("field") not in ("rating", "price") or c.get("direction") not in ("min", "max")):
                break
            criteria.append({"quote": clauses[c["rule_id"]], "field": c["field"], "direction": c["direction"]})
        rows = resolve_rows(report.get("listings"), facts, clauses)
        save(digest, report, ranked(criteria, rows))
    result = cache[digest]
    if not checkout_ready:
        return result
    criteria, rows = result["criteria"], result["listing_decisions"]
    leader = next(iter(result["leaders"]), None)
    review_ids = [r["id"] for r in rows if r["status"] == "ineligible" or
                  (r["status"] == "unknown" and could_compete(items[r["id"]], leader, criteria))]
    if not review_ids:
        return result
    subset = {k: facts[k] for k in review_ids}
    # Independent reading of the source material, without the first pass's rationales.
    report = ask(llm, {**payload, "inspected": subset}, INSTRUCTIONS + " This is the final evidence check. "
                 "Read the actual antecedent and exception of every proposed restriction before applying it.",
                 schema(subset, clauses, review=True))
    verified = {r["id"]: r for r in resolve_rows(report.get("listings"), subset, clauses)}
    final = ranked(criteria, [verified.get(r["id"], r) for r in rows])
    final["rechecked_ids"] = review_ids
    save(review_key, report, final)
    return final
