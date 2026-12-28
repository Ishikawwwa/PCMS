"""Check explicit spending ceilings and literal exclusions against committed evidence."""

from decimal import Decimal
import re

from .webshop_decisions import DecisionEvidence, MONEY


def exact_price(label):
    match = MONEY.fullmatch(label.strip())
    return Decimal(match[1].replace(",", "")) if match else None


def contains_phrase(text, phrase):
    return re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text, re.I) is not None


class CheckoutConstraints:
    def __init__(self, global_rules, avoid_notes, receipts):
        self.ceiling = None
        self.budget_quote = ""
        for line in global_rules.splitlines():
            if not re.search(r"\b(total|combined|overall)\b", line, re.I):
                continue
            match = re.search(r"\b(?:must not exceed|cannot exceed|at most|no more than|capped at)\s*(\$[\d,.]+)", line, re.I)
            if match:
                amount = exact_price(match[1].rstrip(".,"))
                if amount is not None and (self.ceiling is None or amount < self.ceiling):
                    self.ceiling, self.budget_quote = amount, line.strip()
        self.prices = {}
        self.exclusions = []
        prior = {}
        for receipt in receipts:
            title, _, tail = receipt.text.partition(". ASIN ")
            label = tail.partition("Displayed price ")[2].partition(". Selected options:")[0]
            self.prices[receipt.id] = exact_price(label)
            options = tail.partition(". Selected options: ")[2].removesuffix(".")
            prior[receipt.id] = title.partition(": ")[2] + (" " + options if options != "none" else "")
        # Only compile unambiguous literal binary exclusions. More general prose
        # remains visible to the policy in the original request.
        for clause in re.split(r"[.;\n]+", avoid_notes or ""):
            match = re.fullmatch(r"([\w '-]+?)\s+(?:avoids|excludes|is incompatible with)\s+([\w ,'-]+)", clause.strip(), re.I)
            if not match:
                continue
            trigger, terms = match.groups()
            excluded = [term.strip() for term in re.split(r",\s*(?:or\s+|and\s+)?|\s+(?:or|and)\s+", terms, flags=re.I) if term.strip()]
            for source, evidence in prior.items():
                if contains_phrase(evidence, trigger):
                    self.exclusions.append((source, clause.strip(), excluded))

    def check(self, state, page):
        if state.get("page_type") != "item" or not state.get("asin"):
            return []
        observed = DecisionEvidence()
        observed.observe(state, page)
        item = observed.items.get(state["asin"], {})
        problems = []
        if self.ceiling is not None:
            price = exact_price(item.get("price", "").removeprefix("Price:"))
            if price is None or None in self.prices.values():
                problems.append("Cannot verify the combined spending limit from the displayed prices.")
            else:
                remaining = self.ceiling - sum(self.prices.values())
                if price > remaining:
                    problems.append(f"{self.budget_quote} Remaining ${remaining:.2f}, displayed price ${price:.2f}.")
        attributes = " ".join([item.get("title", ""), *(str(v) for v in state.get("options", {}).values())])
        for source, clause, excluded in self.exclusions:
            for term in excluded:
                if contains_phrase(attributes, term):
                    problems.append(f"[{source}] {clause}. Listing {state['asin']} contains '{term}'.")
        return problems
