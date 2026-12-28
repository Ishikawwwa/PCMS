"""Evidence checks and query allocation. No corpus, task IDs or evaluator access."""

from .constraint_coverage import boundary_text
from .corroborated_answers import normalize
from .evidence_challenge import norm
from .linked_fields import terms


def named_subject(query, subjects):
    key = boundary_text(query)
    if key.strip():
        return next(
            (k for k, s in subjects.items() if key == boundary_text(s["name"])), None
        )
    return None


def role_evidence(current, ranking, field, evidence):
    """Only break an unsupported tie. Never displace a supported incumbent."""
    first = normalize(current)
    incumbents = [r for r in ranking if normalize(r["answer"]) == first]
    if (
        not first
        or not incumbents
        or any(r["grounded"] or r["supported_conditions"] for r in incumbents)
    ):
        return None
    candidates = [
        r
        for r in ranking
        if r["grounded"]
        and not r["conflicts"]
        and (r.get("value_check") or {}).get("verdict") != "contradicted"
    ]
    if len({normalize(row["answer"]) for row in candidates}) != 1:
        return None
    wanted = set(terms(field))
    for row in candidates:
        needle = norm(row["answer"])
        if not needle:
            continue
        for key in row["values"]:
            text = evidence.get(key, {}).get("quote", "")
            before, hit, after = (" " + norm(text) + " ").partition(" " + needle + " ")
            nearby = before.split()[-1:] + after.split()[:1]
            if hit and wanted.intersection(nearby):
                return {
                    "proposal": row["answer"],
                    "pid": key,
                    "field_terms": sorted(wanted.intersection(nearby)),
                }
    return None


def repeated_source(original, entries):
    if not original or not normalize(original.get("argument", "")):
        return None
    docs = {x["docid"] for x in original["citations"]}
    if len(docs) != 1:
        return None
    doc = next(iter(docs))
    turns = set()
    for row in entries.values():
        if row["kind"] != "decision":
            continue
        _, sep, answer = row["text"].partition("Prior response (unverified): ")
        if (
            sep
            and normalize(answer) == normalize(original["argument"])
            and any(v["docid"] == doc for v in row["references"])
        ):
            turns.add(row["turn"])
    if len(turns) >= 2:
        return {"source": doc, "turns": sorted(turns)}
    return None


def rival(board, exclude, entries):
    """Expose one independent, observed lead with its source, never the first answer."""
    ignored = {normalize(v) for v in exclude}
    checks = board["checks"]["rows"]
    options = []
    for key, subject in board["subjects"].items():
        if normalize(subject["name"]) in ignored:
            continue
        mark = checks.get(key, {})
        if mark.get("conflicts"):
            continue
        source = entries.get(subject["origin"], {})
        if source.get("kind") not in {"source", "lead"}:
            continue
        doc = source["docid"]
        texts = [source["text"]]
        texts.extend(
            e["text"]
            for e in entries.values()
            if e.get("docid") == doc
            and e["kind"] == "source"
            and e is not source
            and boundary_text(subject["name"]) in boundary_text(e["text"])
        )
        options.append(
            (
                mark.get("supported", 0),
                {
                    "name": subject["name"],
                    "source": doc,
                    "passages": texts[:5],
                    "unverified_probe": subject["probe"],
                },
            )
        )
    return max(options, key=lambda x: x[0])[1] if options else None


def pick_openings(batches, scores, baseline, limit):
    """Reserve a semantic lead for each query, then cover different gaps.

    The pinned hybrid tool puts six lexical results first. All subsequent
    results are unique dense hits. Clue probabilities are only comparable
    within a clue. A new peak matters even on a low-scoring clue.
    """
    chosen = {}
    if not scores or not limit:
        return chosen
    old = {key: max(baseline.get(key, {}).values(), default=0) for key in scores}

    def priority(doc, key):
        score = scores[key][doc]
        return (score - old[key], score)

    def add(pool, reason):
        options = [
            (d, k) for d in pool if d not in chosen for k in scores if d in scores[k]
        ]
        if options and len(chosen) < limit:
            doc, key = max(options, key=lambda x: priority(*x))
            chosen[doc] = {
                "reason": reason,
                "clue": key,
                "score": scores[key][doc],
                "previous_peak": old[key],
            }

    for batch in batches:
        add(batch[6:], "semantic")
    winners = {}
    for k, row in scores.items():
        if row:
            winners[k] = max(row, key=row.get)
    for k, d in sorted(
        winners.items(), key=lambda x: priority(x[1], x[0]), reverse=True
    ):
        if d not in chosen and len(chosen) < limit:
            chosen[d] = {
                "reason": "clue",
                "clue": k,
                "score": scores[k][d],
                "previous_peak": old[k],
            }
    for batch in batches:
        add(batch, "query")
    return chosen
