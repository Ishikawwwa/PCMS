"""Build overlapping concept memberships before imposing a retrieval budget."""

from .overlap import ABOUT, ObservationIndex, check, classify
from .semantic_discovery import BATCH

# Preserve the overlap reader's labeler input size. Batches partition the
# complete store. They do not determine which observations may compete.
LABEL_BATCH = 18


def build_index(query, records, call, judge, progress):
    """Every observation gets a label list and a score for every query concept."""
    ids = list(records)
    if not ids:
        raise ValueError("No observations to index")
    labels = {}
    focus = None
    for start in range(0, len(ids), LABEL_BATCH):
        batch = {k: records[k] for k in ids[start : start + LABEL_BATCH]}
        # The caller memoizes the identical query-only prompt across batches.
        tags = classify(query, batch, call)
        if focus is not None and focus != tags["focus"]:
            raise ValueError("Query concepts changed during indexing")
        focus = tags["focus"]
        labels.update(tags["labels"])
        progress("Labeling observations", len(labels), len(ids))
    scores = {}
    count = 0
    for concept in focus:
        scores[concept] = {}
        for start in range(0, len(ids), BATCH):
            batch = {k: records[k]["text"] for k in ids[start : start + BATCH]}
            scores[concept].update(check(query, concept, batch, judge, ABOUT))
            count += len(batch)
            progress("Jev memberships", count, len(ids) * len(focus))
    return {"labels": labels, "focus": focus, "scores": scores}


def prioritize(records, index, discovery):
    """Find strong individual matches and a shared concept covering multiple clues."""
    labels, focus, scores = index["labels"], index["focus"], index["scores"]
    keys = records.keys()
    if (
        not focus
        or not keys
        or labels.keys() != keys
        or discovery.keys() != keys
        or scores.keys() != set(focus)
        or any(row.keys() != keys for row in scores.values())
    ):
        raise ValueError("Cannot narrow an incomplete membership index")
    store = ObservationIndex()
    for key, record in records.items():
        store.write(key, record, labels[key])
    matches = {c: {k for k, s in scores[c].items() if s > 0.5} for c in focus}

    def best(c, ids):
        return min(ids, key=lambda k: (-scores[c][k], -discovery[k], k))

    individual = {c: best(c, m) for c, m in matches.items() if m}
    # Intersect each observation label's postings with the semantic match
    # sets. A label alone never confers a verified fact or a positive score.
    candidates = {}
    for label, members in store.spaces.items():
        if len(members) < 2:
            continue
        witnesses = {
            c: best(c, common) for c, m in matches.items() if (common := members & m)
        }
        if len(set(witnesses.values())) > 1:
            candidates[label] = witnesses

    def rank(label):
        hits = candidates[label]
        return (
            -len(hits),
            -sum(scores[c][k] for c, k in hits.items()),
            len(store.spaces[label]),
            label,
        )

    shared = min(candidates, key=rank, default=None)
    witnesses = candidates.get(shared, {})
    # At most two sources per query concept, with the original whole-query
    # ranking filling the remaining places. Resolve all ties deterministically.
    priority = list(dict.fromkeys([*individual.values(), *witnesses.values()]))
    order = sorted(priority, key=lambda k: (-discovery[k], k))
    order.extend(sorted(keys - set(priority), key=lambda k: (-discovery[k], k)))
    return {
        "matches": {c: sorted(m) for c, m in matches.items()},
        "individual": individual,
        "shared": shared,
        "witnesses": witnesses,
        "order": order,
    }
