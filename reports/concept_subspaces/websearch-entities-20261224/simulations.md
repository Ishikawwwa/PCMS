# Can PCMS recover three of the seven missed finals?

**One earlier set of seven decisions improved from 1/7 to 3/7 in replay.** It contained all three answers in its own proposals. Two other versions reached one or two correct answers, and the most recent version stayed at zero. The live test uses the reader that generated the three proposals. [Watch the trial](http://127.0.0.1:8796/?run=concept-subspaces-lab-websearch-20261224-101330-paired-sources).

## Hypothesis

The [previous experiment](README.md) rarely proposed the right answer. Its review searches often left the most promising subject behind. An earlier reader followed leads from Jev and proposed three correct answers, but a score comparing each value with the whole question rejected two of them. Separate the decision about the subject from the decision about its requested value.

Restore that reader and let a challenger replace its first choice only when the challenger satisfies all of the following.

* The citations are grounded and the existing checks report no conflict.
* At least two distinct identifying clues are supported, strictly more than for the original choice.
* Two different passages from different documents each contain the words of both the subject and the answer. At least one is a citation for the requested value.
* One answer leads on supported clues. If the lead is tied, the original choice stays.

The [comparison](../../../experiments/concept_subspaces/corroborated_answers.py) adds no model call. Two documents can repeat one source. Words in the same passage can also describe different relationships. In case 26, the subject and answer are the same name, so the identifying clues do most of the work.

## Expected results

Score all seven frozen v2 misses once with the released evaluator. At least three recoveries unlock a check of the four original v2 successes. Retain all four to reach at least 7/11. To support this specific explanation, the live traces should also show at least two corrections under **Two-source comparison** and no loss of a correct original answer. A higher score without those corrections would leave the explanation open.

The trial keeps 30 actions per final, 1,024 memory tokens, Qwen3.6-27B on Chutes FP8, Jev and Qwen3 Embedding 8B on Polza. No fresh session starts automatically. Cost qualification requires complete pricing and a recorded total below ₽200.

## The simulations

Three subagents tested different parts of the decision. I then replayed the exact selector used in the live test. The simulations used saved data and local search. No answers were combined across runs, and the four retention cases were left out.

| Test | Result | What it establishes |
|---|---|---|
| [Retrieval](retrieval_sim/README.md) | The earlier top two Jev title queries with two opens each exposed supporting passages for 22 and 26. The latest title queries exposed neither. | The evidence was reachable within the existing action budget. The actor still has to use it. |
| [Stricter verification](selector_sim/README.md) | At most 2/7 on any ranked run. One previously correct answer was lost. | Rejecting more weak answers cannot repair a missing candidate. |
| [Sensitivity to retrieval and selection](robustness_sim/README.md) | Three recoveries in 8.3% of the partial-repair scenario and 31.9% of the optimistic scenario using three earlier search profiles. | The outcome depends strongly on which leads return. These assumptions include possible new title generation. They are illustrative scenarios, not a measured success probability for the new rule. |
| [Exact live rule](binding_sim/live-results.json) | 3/7 on one of five ranked runs. No previously correct answers in these seven were lost. | A single realistic saved path reached the goal. The broader robustness target of repeating that result on multiple paths was missed. |

### What changed on each saved path

| Previous reader | Previously correct | Correct with the live rule |
|---|---|---|
| Independent | 28 | **22, 26, 28** |
| Discovery | 22, 26 | 22, 26 |
| Roles | 26 | 26 |
| Adaptive | None | None |
| Entity discovery | None | None |

Two older runs had no comparable candidate lists. Both remained at zero and provide no test of the rule. A separate [exploratory quotation rule](binding_sim/PLAN.md) could recover a missing title on Discovery. The live trial excludes it.

In the successful simulation, 22 cited passages 52135:2 and 72814:0 with two identifying clues. Case 26 cited 92612:0 and 43063:11 with four. Case 28 was already correct. No replay demonstrated a new path for 19, 20, 24 or 27.

The result stayed at three for 26 of 31 clue cutoffs from 0.50 to 0.80 and dropped to two for five cutoffs. The original decision and explicit vetoes stayed fixed. Reversing the proposal order preserved every answer. Withholding either required document prevented the corresponding correction. These are perturbations of saved inputs, not independent trials.

## Interpretation and reproduction

This is a development test on repeatedly inspected failures. The best replay demonstrates feasibility. It does not estimate overall accuracy or the probability of reproducing the same searches. The live experiment changes both the reader and the comparison relative to the last run. Compare the original and revised choices within each live trace to isolate what the final comparison actually changed.

From the project root, run `.venv/Scripts/python -B -X utf8 reports/concept_subspaces/websearch-entities-20261224/binding_sim/live_rule.py`. The [script](binding_sim/live_rule.py) writes [predictions](binding_sim/live-predictions.json) before loading reference answers for scoring. The selector digest in the results matches the [live manifest](../../../runs/concept-subspaces-lab-websearch-20261224-101330-paired-sources/manifest.json).
