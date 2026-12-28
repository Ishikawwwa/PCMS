# Two-source comparison on the seven frozen v2 misses

**2/7 recovered (28.6%).** Both answers were exact matches. The rule corrected two choices and kept the other five. The required third recovery never appeared in the proposals. The four previous successes remain untested, and no new session started.

[Trial design and simulations](../websearch-entities-20261224/simulations.md) · [Verification results](audit.json) · [Run record](../../../runs/concept-subspaces-lab-websearch-20261224-101330-paired-sources/entity-screen.json)

## Did the rule work?

The hypothesis predicted that a candidate with stronger evidence for its identity and support in two documents could survive a weak score for the requested value. The predeclared mechanism check required two corrections with no lost passes. Both corrections occurred, though none of the original choices on these seven passed, so this provides no evidence about preserving working answers.

The comparison below holds the entire live search and proposal list fixed. The first column of answers shows the choice immediately before the final two-source check. The previous experiment used a different reader, so the change from its 0/7 alone cannot isolate the effect of this check.

| Case | Before comparison | Submitted | Released answer | Passing entries / ranked | Actions |
|---|---|---|---|---:|---:|
| 19 | Northern mockingbird | Northern mockingbird | Mountain Bluebird | 0/2 | 6 |
| 20 | Steve Makaj | Steve Makaj | Benjamin Whitrow | 0/6 | 6 |
| 22 | February, United States | **December, Nigeria** | December, Nigeria | 2/8 | 26 |
| 24 | Priscilla | Priscilla | Malcolm & Marie | 0/3 | 8 |
| 26 | Schwem's | **Dal Pescatore** | Dal Pescatore | 2/8 | 23 |
| 27 | Garth Brooks | Garth Brooks | Gyedu-Blay Ambolley | 0/11 | 21 |
| 28 | Report title | Report title | Symposium title | 0/3 | 4 |

Repeated proposals count separately. Only two questions had any answer the benchmark would accept. A perfect selector limited to those 41 entries would also score 2/7.

## Where the answers came from

* **22.** Rasheedat Ajibade matched two identifying clues against zero for Kyle Dake. Passage `52135:2` gives her birth date and birthplace. Passage `72814:1` gives the birth date and mentions her national team. The second passage does not independently establish her birthplace.
* **26.** Dal Pescatore matched four clues against two for Schwem's. Passages `92612:0` and `43063:11` name the restaurant and describe its Michelin history. The name is both the subject and the requested answer. Matching it twice does not verify every clue.
* **28.** The previous simulation started with the benchmark answer already selected. In the live trial, three separate actor prompts contained that title, but the actor and both accepted alternatives all chose *Mass Digitization: Implications for Information Policy*. Passage `28465:0` presents that heading as a report from *Scholarship and Libraries in Transition: A Dialogue about the Impacts of Mass Digitization Projects*. The benchmark accepts the latter. The saved version of the citing article, `86435`, ends mid-sentence before a reference list is visible. The question's wording leaves room for confusion. The score uses the released answer unchanged.
* **19.** The expected bird appeared in a stored document and a review prompt. It never reached an actor prompt or a ranked answer. Searches had focused on Texas.
* **20, 24 and 27.** The reference names were absent as complete normalized phrases from the saved documents and actor and review prompts. This check can miss aliases or indirect evidence.

## Execution and integrity

All 94 actions were accepted. No final timed out. The evaluation ran for 19 min 41 s, or about 20 min from protocol registration. All 17 connection or rate-limit failures were followed by Jev responses before the respective questions were scored. Fourteen were unsent and cost zero. Three HTTP 429 responses had no price. The 971 ledger entries include retries and preflight.

Recorded cost was **₽57.56**, including ₽31.96 for Jev, ₽25.60 for Qwen calls and less than ₽0.01 for search embeddings. The missing prices prevent certification of the ₽200 limit.

Run `.venv/Scripts/python -B -X utf8 reports/concept_subspaces/websearch-paired-sources-20261224/audit.py` from the repository root to reproduce the [audit](audit.py). It checks the source hashes, reconstructs the frozen inputs from v2, verifies the split and actor context, reruns the final comparison from cited passages, rescores every proposal and reconciles the recorded charges. It makes no provider calls.
