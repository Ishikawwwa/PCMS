# Which answer should PCMS submit?

**The frozen v2 run scored 1/7.** Only case 22 passed. I checked every submission with the released evaluator. The first seven needed at least three wins including 22 and 26. The original four passes stayed locked. The prior two-source run had scored 2/7 on the same inputs.

## What hypothesis A changed

After a weak decision, the actor searched for pairs of constraints quoted from the request. The reader and acceptance checks remained fixed. Pair searches ran on four questions, used 64 extra actions and produced five proposals. None of the four submissions changed. Case 22 already had two qualifying sources. Cases 26 and 27 had fewer than five actions available for an extra search and verification.

The strongest result came from case 24. Combining runtime and location found the expected film. The actor proposed it twice, citing the same document. The original rule kept its first answer despite five supported clues for the challenger. In case 26, both runs opened the same two relevant documents. This run cited passage 10 of the second document and omitted passage 11, which named the answer. That changed the outcome before A could run.

Across the seven final rankings, only 22, 24 and 26 contained an answer accepted by the evaluator. Three correct is the ceiling for a selector restricted to these lists.

## Offline check of a different decision rule

I held the saved candidates and evidence fixed. Each rule starts from the answer submitted in the live test. A challenger needs a cited answer with no flagged conflict or explicit contradiction. Keep the existing answer on ties between distinct alternatives. The raw-score rule switches to the unique answer with a strictly higher top Jev value score. The clue rule switches to the unique answer with the most distinct supported request conditions if it has at least two and beats the current answer. Repeated proposals for one answer do not add votes. Only after selecting answers does the script apply the released answer matcher.

| Decision | Cases correct | Result |
| --- | --- | --- |
| Submitted in the live run | 22 | 1/7 |
| Highest Jev value score, offline | 24, 26 | 2/7 |
| Most supported clues, offline | 22, 24, 26 | 3/7 |

| Case | Submitted answer | Value score | Supported clues | Strongest alternative by the competing rule | Value score | Supported clues |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| 22 | December, Nigeria | 0.58 | 2 | July, United States | 0.66 | 0 |
| 24 | Priscilla | 0.14 | 0 | Malcolm & Marie | 0.35 | 5 |
| 26 | Bloch & Guggenheimer | 0.02 | 0 | Dal Pescatore | 0.17 | 4 |

For the other four cases both alternatives kept the submitted answer. The Jev value score is a support signal for one check. It has no demonstrated calibration as the probability of a correct final answer.

The clue rule also preserved all six recorded successes and corrected two misses across six earlier sets of rankings for the same seven questions. These are repeated development examples from different reader variants. The findings are exploratory. Candidate generation can change in another run. A single source can also support several correlated clues.

## Proposed next test

**Hypothesis.** The current verifier lets a weak first guess survive even when a cited alternative matches more conditions. Apply the same evidence checks to every answer and allow a unique leader with at least two supported conditions and no conflict to replace a weaker answer. Leave retrieval, input snapshots, models and action limits fixed.

**Expected results.** Require at least 3/7 including 22 and 26 in a new model run, with a logged replacement that corrects a wrong first decision. Only a qualifying live run can unlock the original four passes. This analysis made no new model calls and did not trigger that check.

## Audit trail

The [run](http://127.0.0.1:8797/?run=concept-subspaces-lab-websearch-20261224-110031-constraint-pairs) took 27 minutes 3 seconds between its first and last trace events. Recorded cost was ₽76.77. Eight rate limits and one timeout had unknown charges. Twelve connection failures were recorded at zero. All seven finals have a submitted answer and a verified score.

Run `.venv/Scripts/python -B -X utf8 reports/concept_subspaces/websearch-constraint-pairs-20261224/selection.py` from the repository root to reproduce the [saved rankings and choices](selection.json). The script reads only the seven screen tasks from the recorded candidate lists. It cannot change a lab score or unlock further tests. The lab [evaluation receipt](../../../runs/concept-subspaces-lab-websearch-20261224-110031-constraint-pairs/entity-screen.json) records the measured result.
