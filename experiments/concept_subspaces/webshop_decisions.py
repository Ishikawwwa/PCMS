"""Shopping adapter state built from user requests and visible storefront evidence."""

from decimal import Decimal
import json
import re


ACTION = re.compile(r"(search|click)\[([^\[\]\r\n]+)\]")
MONEY = re.compile(r"\$\s*(\d+(?:,\d{3})*(?:\.\d{1,2})?)(?![\d.])")


def parse_action(raw):
    lines = raw.strip().splitlines()
    if not lines or not ACTION.fullmatch(lines[-1].strip()):
        return None
    final = lines[-1].strip()
    if not ACTION.fullmatch(final)[2].strip():
        return None
    commands = {line.strip() for line in lines if ACTION.fullmatch(line.strip())}
    return final if commands == {final} else None


def json_decision(llm, instruction, data):
    feedback = ""
    for _ in range(2):
        raw = llm.run(json.dumps(data, ensure_ascii=False), system_prompt=instruction + feedback)
        try:
            result = json.loads(raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip())
            if isinstance(result, dict):
                return result
        except ValueError:
            pass
        feedback = " Reply with only one JSON object."
    return {}


def decision_plan(llm, request):
    plan = json_decision(llm, """Extract the explicitly enumerated alternative products for this decision
as an array 'options' of verbatim descriptions, preserving order. For an open choice return [].
Extract a single verbatim clause giving a combined spending ceiling as 'budget_quote', otherwise "".
Return only JSON with these two fields.""", {"request": request})
    options = plan.get("options")
    if not isinstance(options, list):
        options = []
    options = list(dict.fromkeys(x for x in options if isinstance(x, str) and x.strip() and x in request))
    # Preserve the siblings of any extracted option in a user-provided bullet list.
    for group in re.finditer(r"(?m)(?:^[ \t]*[-*•][ \t]+[^\n]+(?:\n|$))+", request):
        block = group[0]
        bullets = [re.sub(r"^\s*[-*•]\s+", "", line).strip() for line in block.splitlines()]
        heading = request[:group.start()].rstrip().splitlines()[-1:]
        explicit = heading and re.search(r"\b(options|alternatives|candidates|choices)\b", heading[0], re.I)
        if explicit or any(option in bullet for option in options for bullet in bullets):
            options = list(dict.fromkeys([*bullets, *(o for o in options if not any(o in b for b in bullets))]))
    quote = plan.get("budget_quote")
    quote = quote if isinstance(quote, str) and quote in request else ""
    if not quote:
        ceilings = [line.strip() for line in request.splitlines()
                    if re.search(r"\b(total|combined|overall)\s+(spending\s+)?budget\b", line, re.I)
                    and len(MONEY.findall(line.rstrip("."))) == 1]
        if len(ceilings) == 1:
            quote = ceilings[0]
    amounts = MONEY.findall(quote.rstrip("."))
    return {"options": options, "budget_quote": quote,
            "ceiling": amounts[0].replace(",", "") if len(amounts) == 1 else None}


def receipt_context(memory, ceiling, query, limit):
    entries = []
    total = Decimal(0)
    exact = True
    for event in memory.events.values():
        if event.kind != "tool" or not event.id.endswith("-receipt"):
            continue
        price = event.text.rpartition("Displayed price ")[2].partition(". Selected options:")[0].strip()
        amount = MONEY.fullmatch(price)
        if amount:
            total += Decimal(amount[1].replace(",", ""))
        else:
            exact = False
        entries.append((event.id, price or "unknown"))
    lines = [f"{source} {price}" for source, price in entries]
    lines.append(f"Confirmed spend: ${total:.2f}." if exact else "Confirmed spend: unknown (non-exact price).")
    if exact and ceiling is not None:
        lines.append(f"Remaining: ${Decimal(ceiling) - total:.2f}.")
    prefix = "\n".join(lines)
    room = limit - memory.count_tokens(prefix + "\n")
    if room < 1:
        raise ValueError("Receipt evidence exceeds the configured memory budget")
    context = memory.recall(query, token_limit=room)["context"] if memory.events else ""
    while context and memory.count_tokens(prefix + "\n" + context) > limit:
        context = context.rpartition("\n")[0]
    return (prefix + "\n" + context).rstrip(), dict(entries)


class DecisionEvidence:
    def __init__(self):
        self.searches = {}
        self.items = {}

    def observe(self, state, observation):
        query = state.get("query_string")
        if state["page_type"] == "search" and query:
            pages = self.searches.setdefault(query, [])
            if state["page_num"] not in pages:
                pages.append(state["page_num"])
        if state["page_type"] == "item" and "Price:" in observation:
            # The item page prints its title immediately above its price and rating.
            lines = [line.strip() for line in observation.splitlines()]
            idx = next((i for i, line in enumerate(lines) if line.startswith("Price:")), None)
            if idx:
                item = self.items.setdefault(state["asin"], {})
                item.update({"title": lines[idx - 1], "price": lines[idx],
                                             "rating": next((s for s in lines if s.startswith("Rating:")), ""),
                                             "search": query})
        if state["page_type"] == "item_sub" and state["asin"] in self.items:
            details = self.items[state["asin"]].setdefault("details", {})
            details[state["subpage"]] = observation[:900]

    def table(self):
        return {"searches_and_pages": self.searches, "inspected_listings": self.items}

    def review(self, llm, request, context, plan, selected):
        evidence = self.table()
        result = json_decision(llm, """Review an intended purchase against the user's actual request.
Use only the supplied evidence. Match brand, identity and variant. Compare every explicit alternative
on the requested criteria. Require an opened listing or a documented unsuccessful targeted search
for each alternative. Reject an unrelated substitute, an uninvestigated alternative, or an
unsupported winner. For an open choice check the user's constraints against the selected listing.
Return JSON {approve: boolean, selected_option: 1-based number or null, reason: short actionable text,
rows: [{option: 1-based number, asin: inspected listing ID or null, search: exact attempted query
if unmatched, finding: concise evidence and relevance}]}. Return one row per explicit option.""",
                               {"request": request, "prior_memory": context, "plan": plan,
                                "decision_evidence": evidence, "proposed_listing": selected})
        rows = result.get("rows")
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            rows = []
        options = plan["options"]
        supported = {}
        for row in rows:
            idx, asin, search = row.get("option"), row.get("asin"), row.get("search")
            if type(idx) is not int or not isinstance(row.get("finding"), str) or not row["finding"].strip():
                continue
            if isinstance(asin, str) and asin in self.items:
                supported[idx] = asin
            elif asin is None and isinstance(search, str) and search in self.searches:
                supported[idx] = None
        coverage = set(supported) == set(range(1, len(options) + 1))
        chosen = result.get("selected_option")
        match = not options or (type(chosen) is int and supported.get(chosen) == selected)
        approved = (selected in self.items and result.get("approve") is True and coverage and match
                    and bool(result.get("reason")))
        return approved, {"approved": approved, "review": result,
                          "unverified_options": [i for i in range(1, len(options) + 1) if i not in supported]}
