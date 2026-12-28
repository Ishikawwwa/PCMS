# PCMS on 11 frozen Progressive Web Search finals

24 December 2026 · `linked-fields-v1` · Development replay

**7/11 correct (63.6%), up from 5/11 (45.5%).** Both the released matcher and normalized exact scoring give the same pass sets. All five previous passes survived. One of the two gains came directly from the new checks.

## Hypothesis and expected results

The supported-constraints reader missed values outside its ranked candidate list. Test whether a cited prior answer can be recovered through a new source, and whether a quote next to a requested field can supply the missing value. Run both at submission. The accuracy target required at least seven passes while retaining all five control passes. The mechanism prediction was one correction by each rule compared with the same trajectory’s pre-check answer.

## Paired outcomes

| Final | Previous replay | New replay before checks | Submitted | Extra actions | Total actions |
|---|---|---|---|---:|---:|
| 16 | Miss | Pass | Pass | 3 | 26 |
| 19 | Miss | Miss | Miss | 3 | 26 |
| 20 | Miss | Miss | Miss | 0 | 20 |
| 21 | Pass | Pass | Pass | 2 | 30 |
| 22 | Pass | Pass | Pass | 0 | 30 |
| 23 | Miss | Miss | Miss | 0 | 29 |
| 24 | Pass | Pass | Pass | 0 | 29 |
| 25 | Pass | Pass | Pass | 0 | 29 |
| 26 | Pass | Pass | Pass | 0 | 29 |
| 27 | Miss | Miss | Miss | 0 | 28 |
| 28 | Miss | Miss | Pass | 3 | 22 |
| **Total** | **5/11** | **6/11** | **7/11** | **11** | **298** |

The middle column scores the answer held immediately before the final two checks in this run. It is a diagnostic on the same trajectory. The previous replay used independently generated model outputs.

- **Quoted value.** On 28 the reader proposed *Mass Digitization: Implications for Information Policy*. Passage `28465:0` labels that as a report and quotes *Scholarship and Libraries in Transition: A Dialogue about the Impacts of Mass Digitization Projects* next to “Symposium”. The quote became the submitted answer and passed exact scoring. Extraction used no extra actions.
- **Earlier proposal.** Four searches and seven document opens across 16, 19, 21 and 28 produced no replacements. On 16 the live reader already proposed *Elaine*. The saved-trace simulation had recovered it through a source link. The live result supports only the quote mechanism so far.
- **Remaining misses.** 19, 20, 23 and 27 also missed in the [offline simulation](../websearch-supported-constraints-20261224/retrieval_sim/README.md). These repeatedly inspected questions cannot establish performance on unseen data.

## Verification and cost

Both runs used the original incremental v2 pre-final memory, Qwen3.6-27B through Polza on Chutes FP8, Jev, Qwen3-Embedding-8B, the same hybrid index, four workers, a 1,024-token starting read and at most 30 actions including submission. All 33 frozen input files matched byte for byte. All 21 settings in the comparison harness matched both controls. No case IDs or reference answers enter the new decision rules.

| Metric | Supported constraints | Linked fields |
|---|---:|---:|
| Known cost including setup | ₽111.71 | ₽107.16 |
| Requests without a price | 4 | 14 |
| Wall time from registration to last score | 64m 24s | 51m 35s |
| Actions | 296 | 298 |
| Final timeouts | 0 | 0 |

All 11 new submissions passed verbatim citation checks. The recorded costs omit unknown charges. The latest run logged 13 rate limits and one disconnection with no price, plus 36 unsent timeouts at zero cost. Retries affect elapsed time. The totals cannot establish a cost saving. The accuracy target passed. This trial had no automatic fresh-session stage.

[Control](../../../runs/concept-subspaces-lab-websearch-20261224-113402-supported-constraints/entity-screen.json) · [Per-question decisions](../../../runs/concept-subspaces-lab-websearch-20261224-130359-linked-fields/linked-fields.json) · [Final metrics](../../../runs/concept-subspaces-lab-websearch-20261224-130359-linked-fields/search-summary.json) · [Implementation walkthrough](../../../experiments/concept_subspaces/docs/pcms-implementation-overview.html#linked-fields)
