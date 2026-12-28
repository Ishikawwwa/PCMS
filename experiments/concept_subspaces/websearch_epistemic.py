"""Read-time provenance for immutable evidence. No changes to the archive or ranking."""

import re

from .epistemic import assessments, classify
from .websearch_progress import ProgressReader

PROTOCOL = "historical-epistemic-v1"
HYPOTHESIS = (
    "An unverified decision and a verbatim quotation shared the same source label. "
    "Separating hypotheses, inferred labels, observations and disputes should "
    "reduce searches conditioned on prior guesses. Audit the packed prompt, "
    "history hits and candidate states on each step. No answer reviewer."
)
EXPECTED = (
    "Same 11 development finals and archives. Keep all five passes and recover "
    "at least two misses for 7/11 or better. No prior decision presented as observed "
    "or verified. Reduce the fraction of successful searches containing an entire "
    "earlier answer (at least six characters, absent from the question), a proxy "
    "for anchoring. No extra inference stage. Target at most RUB 40 for finals "
    "including Jev and embeddings, excluding setup. Keep 30 actions per final."
)
POLICY = """
Memory states: observed means source words only. Inferred labels and notes are
interpretations. Hypothetical answers and snippets are leads. Repetition adds
no support. Disputed means a conflict was reported. Only independent support
can verify a claim. Use the request's clues as search premises. Test a lead
before assuming its identity or category. Never treat a label as evidence."""


def project(context, docs):
    """Keep original spans and links. Separate generated headings from quotes."""
    rendered = []
    for row in context.splitlines():
        text = re.sub(r"^\[(?:confirmed|source)\] ", "", row)
        body = re.sub(r" \(evidence: [^()]+\)$", "", text)
        output = f"[{classify('decision')}] " + text
        if "Prior response (unverified):" not in body:
            for hit in re.finditer(r"Document (\S+?): ", body):
                doc = docs.get(hit[1])
                excerpt = body[hit.end() :].removesuffix("...").strip()
                if doc and excerpt and excerpt in " ".join(doc.split()):
                    prefix = text[: hit.start()]
                    heading = f"[{classify('label')}] {prefix}" if prefix else ""
                    output = heading + f"[{classify('source')}] " + text[hit.start() :]
                    break
        rendered.append(output)
    return "\n".join(rendered)


def annotate(state, menu, docs):
    menu["PCMS"] = project(state["prior"], docs)
    hits = menu.get("history", {}).get("hits", {})
    for hit in hits.values():
        hit["state"] = classify(hit["kind"])
    menu["evidence_scope"] = (
        "Passages observed. Unread snippets hypothetical. Recent notes and "
        "candidate checks inferred. Identity requires separate evidence."
    )
    beliefs = assessments(state["history"])
    if beliefs:
        menu["beliefs"] = beliefs[-3:]
    return {
        "context": menu["PCMS"],
        "states": {k: v["state"] for k, v in hits.items()},
        "beliefs": menu.get("beliefs", []),
    }


class EpistemicReader(ProgressReader):
    policy = ProgressReader.policy + POLICY

    def prepare(self, state, menu, schema, evidence):
        super().prepare(state, menu, schema, evidence)
        snapshot = annotate(state, menu, self.docs)
        self.trace.emit(
            "memory",
            "Evidence states",
            turn=0,
            step=len(state["history"]) + 1,
            **snapshot,
        )
