"""Track which user-named alternatives have actually been investigated."""

import json
from hashlib import sha256

from .webshop_comparison import object_schema
from .webshop_decisions import DecisionEvidence


NOTE = """ Use alternative_coverage to guide exploration. For an unresolved option that could win,
search for that option or open its matching listing. Once the alternatives are accounted for,
return to the best eligible listing using the existing comparison."""


class CoverageEvidence(DecisionEvidence):
    def __init__(self):
        super().__init__()
        self.pages = {}

    def observe(self, state, observation):
        super().observe(state, observation)
        if state["page_type"] == "search":
            query = state["query_string"]
            lines = [line.strip() for line in observation.splitlines()]
            ids = set(state.get("asins", []))
            titles = {line[1:-1]: lines[i + 1] for i, line in enumerate(lines[:-1])
                      if line.startswith("[") and line.endswith("]") and line[1:-1] in ids}
            self.pages.setdefault(query, {})[str(state["page_num"])] = titles


def unresolved(options):
    return [{"option": option, "status": "unresolved"} for option in options]


def verified_rows(options, items, pages, claims):
    rows = unresolved(options)
    if not isinstance(claims, list):
        return rows
    for i, row in enumerate(rows, 1):
        matches = [c for c in claims if isinstance(c, dict) and type(c.get("option")) is int and c["option"] == i]
        if len(matches) != 1:
            continue
        claim = matches[0]
        source, reason = claim.get("source"), claim.get("reason")
        if not isinstance(source, str) or not isinstance(reason, str) or not reason.strip():
            continue
        if ((claim.get("status") == "inspected" and source in items)
                or (claim.get("status") == "unsuccessful search" and source in pages)):
            row.update(status=claim["status"], source=source, reason=reason)
    return rows


def coverage_rows(llm, options, evidence, cache, trace, turn, step):
    items = {key: value["title"] for key, value in evidence.items.items()}
    payload = {"options": options, "opened_titles": items, "observed_search_pages": evidence.pages}
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    digest = sha256(encoded.encode()).hexdigest()
    if digest in cache:
        return cache[digest]
    string = {"type": "string"}
    schema = object_schema({"rows": {"type": "array", "items": object_schema({
        "option": {"type": "integer"}, "status": {"type": "string", "enum": [
            "inspected", "unsuccessful search", "unresolved"]}, "source": string, "reason": string})}})
    raw = llm.run(encoded, system_prompt="""Account for each explicitly named option, numbered from 1.
For inspected, cite the opened listing ID whose title identifies that option and variant.
For unsuccessful search, cite an exact targeted query actually attempted for that specific option
where the observed results lack a plausible match. A broad search or a plausible unopened result
leaves the option unresolved. Unresolved rows may suggest a search. Do not rank, judge eligibility,
or infer that a product does not exist. Use only the supplied observations.""", response_schema=schema)
    try:
        claims = json.loads(raw)
    except ValueError:
        claims = {}
    rows = verified_rows(options, items, evidence.pages, claims.get("rows") if isinstance(claims, dict) else None)
    trace.emit("action", "Alternative coverage updated", turn=turn, step=step, evidence_hash=digest, rows=rows)
    cache[digest] = rows
    return rows


def checkout_menu(allowed, rows, remaining):
    # Leave room to return to a previously inspected listing and buy it through ordinary actions.
    if remaining > 4 and any(row["status"] == "unresolved" for row in rows):
        return [action for action in allowed if action != "click[Buy Now]"]
    return allowed
