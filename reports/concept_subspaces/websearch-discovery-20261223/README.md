# PCMS Web Search • 23 December 2026

**The H1 + H2 + H4 replay scored 5/11 (45.5%).** The released scorer and exact match agreed on every final. PCMS gained 22 and 26 over v2 and lost 16. The predeclared conditions were at least 7/11 and retention of 16, 21, 23 and 25. Neither condition passed. No fresh run started.

[Trial dashboard](http://127.0.0.1:8793/?run=concept-subspaces-lab-websearch-20261223-163555-discovery) · [Implementation walkthrough](../../../experiments/concept_subspaces/docs/pcms-implementation-overview.html#entity-discovery) · [Recorded gate](../../../runs/concept-subspaces-lab-websearch-20261223-163555-discovery/gate.json) · [All submitted answers](comparison.json) · [Candidate scores and citations](audit.json)

## What changed

**Hypothesis.** The previous replay produced a correct alternative on two misses but rejected both. On five other misses a correct answer never reached the reviewer. Separate the check of an entity's identity from the check of its requested value. Trigger search from the strength of the evidence, including when several documents all point weakly to the same guess.

**Expected results.** Besides the two launch conditions, look for a correct proposal on at least two of the five previously uncovered questions, a new entity from a pair of request clues, and at least one recovery through independent value verification.

1. H4 requests exploration when half or fewer of the identifying clues have support, when evidence contradicts a clue, or when there are no usable clues. Search shares the actor's 30 actions and reserves the final submission.
2. H2 combines pairs of original request spans, up to four pairs. Local leads and an optional follow-up on an entity remain available. No gold answer or benchmark-specific term enters the decision rules.
3. H1 retrieves observed passages separately by clue. It groups named subjects by source, checks same-name links between passages and counts distinct supported clues. The reader can inspect up to four leading subjects alongside the existing evidence routes.
4. Jev checks identity against the identifying clues. Qwen checks the requested value against local citations. A challenger needs a grounded value and stronger evidence to replace a supported first answer.

## Matched trials

All four replays used the same 11 final questions, starting contexts, v2 archives and saved retrieval scores. The original v2 sessions included 85 questions in total. Only their 11 finals count below. Expenses and time for full v2 include building the histories. Evaluation time excludes setup and includes waiting during the evaluation.

| Trial | Finals | Passed IDs | Recorded ₽ | Requests without a price | Evaluation |
|---|---:|---|---:|---:|---:|
| v2 full sessions | 4/11 | 16, 21, 23, 25 | 1,208.07 | 11 | 3h 34m 43s |
| A + B | 3/11 | 21, 23, 25 | 112.60 | 0 | 38m 20s |
| A + B + C | 4/11 | 16, 21, 23, 25 | 69.16 | 0 | 47m 39s |
| A + B + D + E + F | 4/11 | 21, 23, 25, 28 | 84.21 | 7 | 26m 54s |
| H1 + H2, H4 trigger and split verifier | **5/11** | **21, 22, 23, 25, 26** | **158.33** | **21** | **1h 11m 19s** |

The four final-only replays cost ₽424.30 in recorded charges, with 28 requests of unknown cost. The latest one cost 1.88 times as much as its predecessor. Its wall time was 1h 23m 37s including startup and connection delays. Provider instability makes elapsed time a poor measure of algorithm speed here.

## What the evidence says

The first answers got three questions right. The review recovered 22 and 26 without discarding a correct first answer. Both winning values came from local lead searches. On 26 an H1 subject supplied the winning reading, and a separate reader also proposed the same answer. These traces cannot isolate how much each change contributed.

The new run made **87 scored proposals across 11 questions**. All five questions with a passing proposal also got a passing submission. The previous replay had a correct proposal on six questions and selected four. In this replay **zero of the five previously uncovered cases** gained a correct proposal. H4 triggered on all 11. The actor executed 35 clue-pair searches, 18 local searches and six entity follow-ups. A pair surfaced a new supported subject on 24, but its runtime alone did not identify the right film. No resulting gain can be assigned to pairing from this evidence.

| ID | v2 | Previous replay | Latest | Observation |
|---|:---:|:---:|:---:|---|
| 16 | ✓ | × | × | The first answer was Fanny. The plan focused on an article author. The needed path ran through a TV show to its character. Elaine appeared in a past decision and note, outside the verified source passages. |
| 19 | × | × | × | The actor incurred 23 rejected actions, including 19 repetitions of one rejected search. Review started at step 30. Two reader calls contained Mountain Bluebird, but the actor chose New Hampshire and submitted Purple Finch. |
| 20 | × | × | × | The archive mentioned Pride and Prejudice. The four leading subjects omitted it. No inspected document contained the full name Benjamin Whitrow. Ralph Waite survived review. |
| 21 | ✓ | ✓ | ✓ | Both the Romanian and English journal titles are accepted. The initial Romanian title survived. |
| 22 | × | × | ✓ | The initial July, United States had zero supported clues. Evidence for Rasheedat Ajibade supported two clues and the local sources verified December, Nigeria. |
| 23 | ✓ | ✓ | ✓ | The first album title was correct. No verified challenger replaced it. |
| 24 | × | × | × | A pair surfaced Cars 2. Priscilla survived. The title Malcolm & Marie was absent from the archived and newly opened documents in the text check. |
| 25 | ✓ | ✓ | ✓ | A second reading supported the same venue as the first answer, Kigali Arena, Kigali, Rwanda. |
| 26 | × | × | ✓ | The first answer Ferrero had zero supported clues. The reading focused on Nadia Santini supported four, and local sources verified Dal Pescatore. |
| 27 | × | × | × | Ten rejected actions left room for one clue pair at step 27. The actor stayed with Garth Brooks. No checked document contained Gyedu-Blay Ambolley. |
| 28 | × | ✓ | × | Document 28465 names both a report and a symposium. Two reader calls included the symposium title. Every proposal missed it. The previous replay selected it directly from the same passage. |

The text diagnostic checks normalized literal occurrences after scoring. An absent string can still have a paraphrase or alias. A present string does not establish that the surrounding evidence answers the question. The two cases with repeated rejected actions account for all 33 rejected actions. All 11 finals were scored, with zero task timeouts.

## Can the runs be combined?

| Offline analysis | Result | Interpretation |
|---|---:|---|
| Plurality of the five saved predictions per question | 4/11 | Empty predictions abstain. Ties prefer v2, then earlier trials. Common wrong guesses defeated the two new wins. |
| Keep the saved v2 answer unless the latest review chose an independent answer as its strongest verified answer | **6/11** | Retains all four v2 passes and gains 22 and 26. The rule reads no labels when choosing. It was designed after observing these outcomes and uses two completed trajectories. |
| Count each question that any trial solved | 7/11 | Label-assisted coverage only. Reaching seven this way requires knowing which run was right. The additional case is 28. |

**Next hypothesis.** Preserve the initial supported answer while retaining distinct values associated with different roles in the same source. Only switch after an independent check links the requested role to the new value. The current reader can discard one role before comparison. This can be tested within one trajectory, with no imported predictions.

**Expected results.** Freeze the rule before testing. Require at least 7/11 and retention of all four v2 passes in one replay. Look for an independent proposal grounded in a second role that the current reader missed. Track cost and the remaining action budget. Use unseen questions for any claim about generalization. The eleven repeatedly inspected questions are development data.

## Reproducibility

The trial used Qwen3.6-27B through Polza on Chutes FP8 with fallback disabled, Jev (returned as 1.14.0) and Qwen3 Embedding 8B. The input memory budget was 1,024 tokens and the limit was 30 actions. The archived source set contained 5,399 passages. Model calls and the documents opened during each final can differ even with the same starting state.

The recorded cost includes ₽88.42 for Jev, ₽69.91 for the actor and other Qwen checks, and under ₽0.01 for search embeddings. Line items are rounded. Of 3,271 logged attempts, 3,205 completed, 45 failed before sending and 21 failed with an unknown cost. All pending operations eventually succeeded. The audit checked retry order, 45 source hashes, frozen inputs, actor prompts, citations, cached model decisions, scores, launch conditions and absence of an unqualified fresh run.

Run these checks from the repository root with the archived runs available. They make no provider calls.

```powershell
.venv/Scripts/python -X utf8 reports/concept_subspaces/websearch-discovery-20261223/audit.py
.venv/Scripts/python -X utf8 reports/concept_subspaces/websearch-discovery-20261223/compare.py
```

[Trial checks](audit.py) · [Cross-run comparison](compare.py) · [Recorded experiment](../../../runs/concept-subspaces-lab-websearch-20261223-163555-discovery/manifest.json)
