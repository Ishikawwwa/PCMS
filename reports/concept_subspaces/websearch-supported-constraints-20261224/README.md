# Can PCMS reach seven correct answers together?

**The model replay finished at 5/11. One offline policy reached 7/11 under the existing 30-action limit.** It preserved all five passes. The two additional answers match the released key, although the available passages leave gaps in the reasoning. The seven-answer result still needs a new model run.

## What the actual run established

[Open the lab](http://127.0.0.1:8798/?run=concept-subspaces-lab-websearch-20261224-113402-supported-constraints) · [Verified decisions and charges](live-audit.json) · [Implementation walkthrough](../../../experiments/concept_subspaces/docs/pcms-implementation-overview.html#supported-constraints)

| Stage | Passed | Cases correct | Known charges | Unpriced requests |
|---|---:|---|---:|---:|
| Seven v2 misses | 3/7 | 22, 24, 26 | ₽76.07 | 2 |
| Four original v2 successes | 2/4 | 21, 25 | ₽35.64 | 2 |
| Combined | 5/11 | 21, 22, 24, 25, 26 | ₽111.71 | 4 |

The two required cases passed. The evaluator verified all seven scores before the other four started. All five correct submissions also matched exactly. The live test used Qwen3.6-27B through Chutes FP8, Jev and Qwen3 Embedding 8B on Polza. I verified the 50 source hashes and all pre-final v2 inputs. The wall time between first and last trace events was 64 minutes 24 seconds including setup and connection delays. Twenty connection failures were logged with zero cost. Four requests have unknown charges. All 11 finals had a scorable submission.

The supported-constraints rule made one substitution, correcting 24 from *Priscilla* with zero supported clues to *Malcolm & Marie* with four. This time the preceding two-source comparison had already chosen the correct answer for 26. The rankings for all six remaining misses lacked a passing proposal. Choosing among those same proposals alone has a ceiling of 5/11. On 16 and 23 the old direct actor had supplied correct values, but those answers never reached the new final rankings.

## What the simulations found

| Offline test | Result | Interpretation |
|---|---:|---|
| [Recheck a previous proposal through a linked source](retrieval_sim/README.md) | 6/11 | Recovers 16 |
| [Read the unique quotation next to a requested field](retrieval_sim/README.md) | 6/11 | Recovers 28 |
| [Both checks, unchanged fallback](retrieval_sim/verification.json) | **7/11** | Preserves all five passes. 307 total actions, up from 296. Each case stays within 30. |
| [Choose between two complete recorded answers](selector_sim/README.md) | 7/11 | Computing both costs more than 30 actions on ten cases. Strict early routing reached six. |
| [Direct answer plus recorded review actions](robustness_sim/README.md) | 7/11 | Assumes the same review after a different start. Three extra actions reduce it to six. |
| [Replan the searches with the remaining budget](budget_sim/PLAN.md) | [5–6/11](budget_sim/assessment.json) | A new retrieval schedule missed some of the documents needed to reproduce the recorded corrections. |

These are retrospective simulations. No additional Polza requests were made. The retrieval test used the six local lexical results at the front of hybrid search, the saved final rankings and the original source text. All simulated extra actions and final quotations passed the tool validators. The same two checks improved eight of 65 comparable entries from older runs and lost none of 20 previously correct entries. Those eight gains were two repeats of case 16 and six of 28. No new questions were tested. Four different query formulations gave the same seven correct answers on the latest records.

## The two additional answers

**16.** A prior answer mentioned Elaine. Its cited tennis article referred to Seinfeld. A new search identified Elaine Benes as a female character on Seinfeld. The years given in the question differ, and the passages do not resolve the date discrepancy or establish lead status.

**28.** The current actor had access to a report that named the symposium in quotation marks. The second check extracted the symposium title, which the scorer accepted. The excerpt of the citing article ended before the reference list. Whether it cites this particular paper remains unverified. Requiring that link would leave the simulation at 6/11 if the other correction stands.

## Recommended next experiment

**Hypothesis.** Some correct values remain outside the final board even after the right sources have been found. Before accepting a final answer, recheck a prior proposal for the requested field when a new passage links that proposal to a name from its earlier citation. Also examine a unique quoted value beside the requested field in existing evidence. Use the same rule across tasks, with no case IDs, subject names or reference answers. Keep the current decision when the evidence is ambiguous. Log unresolved relationships separately from answer matching.

**Expected results.** Replay all 11 frozen finals from the same pre-final memory, without changing the model route or limits. Require at least seven matches, preserve the current five, and verify at least two correct substitutions from the new checks. Report exact and released matches, lost answers, source completeness, extra actions, latency and all charges. Use different, untouched cases for generalization evidence. No new paid trial was started by these simulations.
