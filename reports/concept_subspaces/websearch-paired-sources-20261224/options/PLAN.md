# What could recover an additional answer?

This offline check uses the completed two-source development replay only. No model or provider calls, writes to run records, or new benchmark answers. It measures whether available text could support an additional proposal. It cannot predict how a fresh actor would choose.

## Hypotheses

1. A passage can name several objects while the generator repeats a single value. Listing distinct spans before choosing may expose an alternative already in the evidence. Use the existing adjacent-label diagnostic as a limited test of availability. Do not select by punctuation or score unsubmitted text as a recovery.
2. Searching on the initially guessed name can block alternatives. Search the exact request clauses, alone and in pairs, without that guess. Look for mention of a missing answer in a newly opened source. Compare equal budgets and count distinct question coverage.
3. If a target value appears in a list for several owners, the next evidence needs to establish the owner independently. Check whether a literal marker in a saved passage would be sufficient to resolve ownership.

## Expected results and limits

Keep the submitted answer unchanged when it already has two distinct qualifying documents, no conflict, and at least two supported clues. Apply that check before any new work, without identities or labels. From the remaining cases, seek at least one additional plausible answer visible to a reader. Use up to three new searches per policy in request order, with up to two unseen opens each and a total limit of 30 actions including submission. Record a deeper diagnostic of document availability across the other literal clause pairs separately. Only the six lexical results that precede dense results in the pinned search tool are available offline. Freeze proposed lookups and passages before checking references. A literal match can miss aliases or correspond to an unrelated entity.

The target for any future live check is at least three true recoveries, including both current wins, using the released evaluator. The four original v2 successes remain outside this check.

## Exploratory follow-up

The three-search policies found no new literal answer. Inspecting all pairs revealed a first-ranked document containing a missing answer later in request order. This finding motivated a wider search, so it remains a development diagnostic.

Try each pair in request order and open only the first unseen document, reserving three actions for one title search and two additional documents. Keep the 30-action limit. Rank opened documents by total coverage of the original clues, using the best short passage for each clue and giving more weight to uncommon terms. Use the leading document's heading for the follow-up. This text-only check measures reachability. A live test would use the usual model, Jev and hybrid search to judge the evidence, including ownership and contradictions. No title is treated as an answer on the strength of a token match.
