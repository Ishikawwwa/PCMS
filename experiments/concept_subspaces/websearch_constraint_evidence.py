"""Use the current session's opened passages throughout independent review."""

from . import constraint_evidence as evidence
from .websearch_actor import normalize, passages
from .websearch_challenge import replacement
from .websearch_rival import CitedRivalReader


def retained_sources(state, archive, reads, records):
    """Map real source exposures to original passage IDs. No actor prose or previews."""
    links = {}
    lookup = {}
    prior = normalize(state.get("prior", ""))
    board = state.get("competition", {}).get("sources", {})
    pinned = state.get("pinned", {})
    for pid, row in records.items():
        quote = row["quote"]
        lookup.setdefault((row["docid"], normalize(quote)), []).append(pid)
        if quote and normalize(quote) in prior:
            links.setdefault(pid, []).append("packed")
        if pinned.get(pid) == row:
            links.setdefault(pid, []).append("pinned")
        if board.get(pid) == quote:
            links.setdefault(pid, []).append("comparison")
    for result in reads.values():
        for pid, hit in result["hits"].items():
            if hit["kind"] == "source" and records.get(pid) == {
                "docid": hit["docid"], "quote": hit["text"]
            }:
                links.setdefault(pid, []).append("recall")
    for key, entry in archive.items():
        if entry["kind"] == "decision":
            for ref in entry.get("references", ()):
                for pid in lookup.get((ref["docid"], normalize(ref["quote"])), ()):
                    links.setdefault(pid, []).append(key)
    return {pid: list(dict.fromkeys(tags)) for pid, tags in links.items()}


class ConstraintEvidenceReader(CitedRivalReader):
    def evidence_pool(self, state):
        # Reconstruct in source order even when resuming from the pair-search
        # checkpoint. The full documents have already been opened in this task.
        records = {}
        for doc, text in {**self.docs, **state["docs"]}.items():
            records.update(passages(doc, text))
        if records != self.observations(state):
            raise ValueError("Inconsistent opened source evidence")
        links = retained_sources(state, self.index.entries, self.cache, records)
        return records, links

    def preserve(self, state, spaces):
        records, links = self.evidence_pool(state)
        additions = evidence.preserve(spaces, records, links)
        self.event("Preserved source passages", links=links, additions=additions)
        return spaces

    def collect(self, state, request, review):
        spaces, cited = super().collect(state, request, review)
        return self.preserve(state, spaces), cited

    def new_spaces(self, run, state, request):
        return self.preserve(state, super().new_spaces(run, state, request))

    def rank_answers(self, state, action, step, request, candidates, origins, cited):
        # Construct again on entry because a delayed search can resume with a
        # new reader instance. The Jev judgments themselves are checkpointed.
        self.review_records, self.retained = self.evidence_pool(state)
        super().rank_answers(state, action, step, request, candidates, origins, cited)
        if action["review"]["selected"] == "first":
            # The base reader copies the provisional submission verbatim. Keep
            # its original value and attach the observations used to verify it.
            chosen = candidates[action["review"]["winner"]]
            if chosen["refs"].keys() != cited.keys():
                updated = replacement(action, action["argument"], chosen["refs"])
                action.update(updated, note="Reviewed with additional source passages")

    def evaluate(self, request, candidates, incumbent):
        grades = super().evaluate(request, candidates, incumbent)
        for i, (candidate, base) in enumerate(zip(candidates, grades, strict=True)):
            self.progress("Checking each identifying constraint", i + 1, len(grades))
            if not base["grounded"] or not request["conditions"]:
                continue
            refs = candidate["refs"]
            if any(self.review_records.get(pid) != row for pid, row in refs.items()):
                raise ValueError("Candidate evidence is not an opened passage")
            subject = candidate["subject"]
            pool = evidence.windows(subject, refs, self.review_records, self.retained)
            matches = evidence.retrieve(subject, request["conditions"], pool, self.checked)
            grade, selected = evidence.integrate(base, matches)
            added = [pid for pid in selected if pid not in refs]
            # Keep value IDs unchanged. Include the exact supporting text when
            # a newly supported answer is submitted by either comparison.
            candidate["refs"] = {
                **refs, **{pid: self.review_records[pid] for pid in added}
            }
            summary = {
                "before": base["supported_conditions"],
                "after": grade["supported_conditions"],
                "prior_conflicts": base["conflicts"],
                "conflicts": grade["conflicts"],
                "carried_into_proposal": [pid for pid in refs if pid in self.retained],
                "added": added,
                "preserved": [pid for pid in added if pid in self.retained],
            }
            grades[i] = {**grade, "constraint_evidence": summary}
            self.event(
                "Independent constraint evidence",
                candidate=i,
                subject=subject,
                conditions=request["conditions"],
                windows={k: list(w[0]) for k, w in pool.items()},
                strongest=matches,
                **summary,
            )
        return grades
