# PCMS Web Search • A + B + C • 24 December 2026

**4/11 correct (36.4%), unchanged from v2.** All four v2 passes survived. None of the seven misses became a pass. The fresh run stayed blocked.

[Lab replay](http://127.0.0.1:8794/?run=concept-subspaces-lab-websearch-20261224-073753-adaptive) · [Per-question audit](audit.json) · [Offline verification code](audit.py)

## Hypothesis

Previous searches often settled on a subject supported by only one identifying clue. The reader also confused the requested value with nearby details. We tested three changes together.

- **A** chooses the next search from the gaps remaining after each evidence update.
- **B** follows source-linked names backward from the requested value to the entity it belongs to.
- **C** checks competing interpretations of the evidence independently before replacing the initial choice.

## Expected results and decision

| Test | Required | Observed |
|---|---|---|
| Released final score | At least 7/11 | 4/11, also 4/11 normalized exact |
| Retain v2 successes | All four | All four, tasks 16, 21, 23 and 25 |
| Replay including setup | Confirmed below ₽200 | ₽158.97 recorded, 13 requests unpriced |
| Diagnostic goal for selected subjects with fewer than two supported clues | At most three | Six |
| Diagnostic goal for recoveries | Two backed by owner evidence, one by a new interpretation | Zero recoveries |

The accuracy requirement alone rules out a fresh run. The recorded charges also cannot establish the spending condition. Unpriced requests were left unknown.

## Where the correct answers were lost

The released evaluator scored the submitted answers first. A separate offline pass scored every entry in each saved final ranking. The 179 entries include repeated values. Choosing a passing entry whenever one was available would have yielded **5/11**. This measures the limit of replacing the selector while keeping these exact lists fixed. It is not a prediction for another run.

| Task | v2 → trial | Ranked entries | Passing entries | Supported clues for winner | Trial observation |
|---|---|---:|---:|---:|---|
| 16 | Pass → pass | 9 | 1 | 2 | Retained |
| 19 | Miss → miss | 13 | 0 | 1 | Document 81336 contained Idaho and Mountain Bluebird. Searches pursued Texas. |
| 20 | Miss → miss | 12 | 0 | 0 | The working hypothesis used a video game adaptation despite the novel clue. |
| 21 | Pass → pass | 16 | 15 | 3 | Retained |
| 22 | Miss → miss | 27 | 0 | 0 | Follow-up searches focused on a wrestler. The required birth month and country never reached the ranking. |
| 23 | Pass → pass | 9 | 2 | 3 | Retained |
| 24 | Miss → miss | 15 | 0 | 1 | Four rounds tracked the same lead. The requested film never reached the ranking. |
| 25 | Pass → pass | 20 | 16 | 4 | Retained |
| 26 | Miss → miss | 26 | 0 | 2 | The reviewer replaced one wrong business with another. |
| 27 | Miss → miss | 22 | 0 | 0 | Searches focused on Garth Brooks. The final choice was The Beatles. |
| 28 | Miss → miss | 10 | 1 | 1 | The symposium title was verified in passage 28465:0. The submitted answer was the citing article's title. |

**The main limitation was finding and proposing a viable answer.** On six of seven misses no ranked entry passed. Missing from the ranking does not establish that the answer was absent from all memory. Task 19 directly demonstrates that distinction.

**The interpretation check also had a structural limitation.** It examined 94 alternatives. Of these, 77 scored below the threshold set by the current choice and 17 tied it. The rule required a strictly higher grade, so zero went forward. On task 28 the verifier supported the exact symposium title. Its passage earned zero points against clues describing the citing article. The incumbent required more than one. The correct title could not win even though its local evidence passed. Changing this comparison alone could recover at most one answer on these lists.

## Cost, duration and controls

| Operation | Recorded charge |
|---|---:|
| Qwen actor and structured judgments | ₽76.0141 |
| Jev relevance | ₽82.9531 |
| Search embeddings | ₽0.0060 |
| **Total** | **₽158.9732** |

The run took **1 h 04 min 24 s** including setup and connection waits. Evaluation took 58 min 57 s. All 11 finals were scored. There were 164 actions, four rejected actions and zero unanswered finals. The ledger contains 34 failures before sending a request at ₽0, 12 unpriced rate-limit responses and one unpriced timeout where delivery was uncertain.

The audit matched 21 settings and checked 47 source hashes. Each final started from the original frozen v2 context, archive and indexed recall. The actor used Qwen3.6-27B through Polza on Chutes FP8, Jev and Qwen3 Embedding 8B, with four workers, a 1,024-token memory budget and 30 actions per final. Scoring used the pinned MAGE evaluator. The cohort has been inspected repeatedly for development. This combined test cannot establish which change caused the result or estimate held-out performance.

To reproduce the audit from the repository root with the local run data and environment present, run `.venv/Scripts/python -X utf8 reports/concept_subspaces/websearch-adaptive-20261224/audit.py`. It reads the sealed trial and baseline, checks citations, recomputes the gate and writes only the local audit JSON. It makes no provider calls.
