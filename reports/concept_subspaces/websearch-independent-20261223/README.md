# Independent answers on frozen v2 memory

23 December 2026 · [Lab results](http://127.0.0.1:8792/?run=concept-subspaces-lab-websearch-20261223-154859-independent) · [Audit data](audit.json) · [Verification script](audit.py)

**Decision — stop at the frozen replay.** PCMS scored 4/11 (36.4%) on both the released evaluator and exact match. The v2 control scored 4/11. This run retained 21, 23 and 25, lost 16 and gained 28. No fresh run started. These are development results on the same eleven questions.

## Hypothesis and expected results

The previous review saw a provisional answer alongside many sources. Even when the right evidence was opened, it could fail to propose an alternative. We kept A (retain the first valid answer on ties or unresolved comparisons) and B (check local leads on single-source answers). C (the quoted-name trigger) was off. We added D (independent Qwen reads of each subspace), E (Jev scanning of opened evidence for the requested attribute) and F (Jev support and contradiction checks on each proposal and the same request conditions).

The preregistered gate required at least seven official passes and all four v2 passes. The trace targets were two recoveries from independent reads and one from a historical passage found through the field search. A recovery means the answer actually improved at review. Both targets fell short.

## Evidence and decisions

* All 5,399 historical source passages were scanned along with 836 additional passages from opened sources. The reviewer made 75 blind reads. It compared 39 accepted independent proposals and 11 provisional answers. The audit verified the prompt contents, citation links, Jev scores and rankings from saved records. Qwen decided which excerpts to cite. We checked the criteria against the spans copied from the question. This does not establish that the copied criteria fully captured the question.
* The four correct provisional answers remained correct. Review rescued zero errors and spoiled zero correct answers. At least one accepted proposal matched the key in six tasks. Selecting perfectly among those proposals would have yielded 6/11 in this replay. That is a diagnostic upper bound for these candidates only.
* In 22 two independent answers gave “December, Nigeria.” Passage `52135:2` names both. The stronger proposal matched two identifying clues and had no detected conflict. Its value support was 0.58. In 26 two answers gave “Dal Pescatore.” The stronger proposal matched four clues with no detected conflict and scored 0.18 on the name. Both were below the fixed 0.60 value cutoff. Lowering a cutoff to rescue these particular cases would need an independent test.
* In 16, 19, 20, 24 and 27 no accepted proposal was correct. In 16 the replay opened a page about *Girls*, and none of its 632 scanned passages contained “Elaine.” In 19 the field reader actually saw the Idaho row in `90931:5` and still chose the Texas row. A value in a retrieved table is only useful once the correct subject is established.
* On 28, `28465:0` ranked 101st of 300 historical passages on the original whole request and first of 328 on the new field query. The provisional answer already cited it and was correct. The independent readers proposed a different title. The gain over v2 cannot be attributed to the field scan.

## Per-task results

“Any” includes the provisional answer and all accepted independent proposals. All pass columns use the released scorer. Candidate scoring against reference answers occurred only in the offline audit. Charges are in rubles, rounded per task. The preflight is included in the total below.

| Task | v2 | First | Any | Final | Passages | Reads | Known ₽ | Unpriced |
|---|---|---|---|---|---:|---:|---:|---:|
| 16 | Yes | No | No | No | 632 | 5 | 8.94 | 1 |
| 19 | No | No | No | No | 708 | 6 | 7.41 | 1 |
| 20 | No | No | No | No | 851 | 5 | 8.89 | 1 |
| 21 | Yes | Yes | Yes | Yes | 335 | 7 | 7.21 | 1 |
| 22 | No | No | Yes | No | 645 | 9 | 8.16 | 0 |
| 23 | Yes | Yes | Yes | Yes | 299 | 7 | 6.50 | 2 |
| 24 | No | No | No | No | 650 | 5 | 7.26 | 0 |
| 25 | Yes | Yes | Yes | Yes | 202 | 7 | 5.72 | 0 |
| 26 | No | No | Yes | No | 620 | 12 | 8.27 | 1 |
| 27 | No | No | No | No | 965 | 5 | 11.61 | 0 |
| 28 | No | Yes | Yes | Yes | 328 | 7 | 4.24 | 0 |

## Cost and integrity

Recorded cost was **₽84.21** over **30m 02s** wall time, including preflight and network delays. Evaluation took 26m 54s after preflight. The direct costs of the independent reads, field extraction and scan, and candidate checks were ₽4.54, ₽23.00 and ₽2.35 respectively. Shared actor, lookup and other review costs are separate in the audit. The previous A+B+C frozen replay recorded ₽69.16. Both reuse the initial v2 read, so these figures cover the final replay only.

All 11 tasks completed. There were 118 actions, two rejected actor responses and no unanswered finals. Of 1,270 logged attempts, 1,246 completed. The 17 unsent attempts were recorded at zero. Six HTTP 429 responses and one disconnect have unknown charges. Each failed operation was retried before proceeding. No completed question was retried. The 986 Jev responses matched the questions in their requests.

The same three completed model identifiers appeared as in v2 — Qwen3.6-27B on Chutes FP8, Jev 1.14.0 and Qwen3 Embedding 8B via Polza. Temperature, seed, 1,024-token starting memory, the 30-action limit, search environment, index and released evaluator matched the control. Only each task’s own pre-final archive, packed context and existing discovery scores were restored. The new final actions and extra review calls could differ. This is a joint intervention with one replay per question, so individual effects cannot be identified.

Run `.venv/Scripts/python reports/concept_subspaces/websearch-independent-20261223/audit.py` from the repository root with this source revision and the local run data to reproduce the audit. It checks all 43 registered source hashes and both sets of final scores, then verifies that its gate matches the sealed gate.

- Control — `concept-subspaces-lab-websearch-20261222-162203-incremental-v2`
- Replay — `concept-subspaces-lab-websearch-20261223-154859-independent`
- Earlier comparison — `concept-subspaces-lab-websearch-20261223-133635-challenge`
