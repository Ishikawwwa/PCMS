# Where PCMS lost 23 Web Search finals

28 December 2026 · Offline trace audit · No new model requests

**Recommendation.** Keep PCMS’s concept identities, stored passages and Jev scores. At submission, preserve the current value when a citation explicitly supports the field the question asks about. Otherwise let a better supported alternative win. When the actor is stuck and about to submit nothing, keep a previously verified answer and its evidence available. For retrieval, spend the same document budget on complementary clues. The first two changes reached two unique correct decisions in the saved traces. The retrieval change surfaced one additional biography. Only a fresh model run can test how the actor uses it.

## Observed results

| Group | Correct finals | Misses | Accuracy |
|---|---:|---:|---:|
| Original development tasks | 7/11 | 4 | 63.64% |
| First additional group | 6/11 | 5 | 54.55% |
| Latest group, including 65 | 8/22 | 14 | 36.36% |
| Additional groups together | 14/33 | 19 | 42.42% |
| All three groups | **21/44** | **23** | **47.73%** |

The 11 development tasks were used during prior iterations. Treat 14/33 as the more informative baseline for generalization. All 44 scores were checked against the released scorer and dashboard. Only the final question counts. The audit froze 43 tasks (21 passes, 22 misses) before Task 65 completed. It is included in the observed results and classified separately from the fixed simulation sample.

## Where the chain broke

| Primary failure | Tasks | Count | Observable symptom |
|---|---|---:|---|
| Discovery | 37, 38, 41, 43, 46, 55, 57, 59, 61 | 9 | No released supporting reference surfaced and the specific target remained unidentified. |
| Unopened lead | 26, 42, 48, 50, 51, 65 | 6 | A relevant result was available but its body went unread. In 26, 42, 51 and 65 the body contained the answer text. In 48 and 50 it supplied context only. |
| Repeated or invalid actions | 20, 47, 52, 54, 66 | 5 | Of 150 available steps, 55 repeated queries and 41 empty arguments were rejected. Four finals were blank. |
| Wrong selection with evidence | 19, 27, 49 | 3 | Evidence for the right answer or its subject was already open, but the actor returned a different value. |

The [case notes](cases.py) cover all 23 misses. With the original traces, the scripts below also produce `misses.csv`, `audit.csv` and `late-65.json` locally.

These are mutually exclusive primary diagnoses, with severe action failures classified first. Several tasks have multiple problems. Task 54 also had the right answer in memory. Task 65 also timed out. Missing a reference from the released explanation is an imperfect signal because other documents may also answer the question. A literal name in a list is weaker than a passage establishing the relevant relationship. The audit used only the first 10,000 characters available through the benchmark tool.

### Four instructive paths

- **27 · Evidence ignored.** Multiple opened sources named Gyedu-Blay Ambolley. The actor chose Garth Brooks. A supported rival could have been submitted with source 85355 at step 29.
- **54 · Evidence stranded.** The actor had Ek Tha Tiger in prior and current documents. It generated the title four times in incomplete responses but never submitted it. E can cite 78580. D can cite 4444. These are two routes to the same recovery at step 30.
- **51 · Poor allocation.** The original six opens missed 44116, a first-person bio. A plain Jev intersection ranked it seventh. Preserving the first lead and maximizing coverage moved the bio to fifth, at the same opening budget. The model still needs to connect the clues and submit the right name.
- **65 · A late lead.** On final step 28, result 11 was document 15715. Its visible title mentioned a pugilist. The body gave the nickname around character 565. The actor continued looking for a different person on step 29. Step 30 ended without a submission. No measured policy reached this answer. The released intermediate labels repeat the final nickname even when asking for other facts. No intermediate score was used to predict failure.

## Experiments and results

Three subagents ran separate local simulations. No strategy read the gold answer to choose a move. The [staged protocol](protocol.md) explains which changes followed observations on the same cases. Each experiment used the saved question history up to its intervention, with at most 30 actions. Changing a source changes the subsequent model context, so those branches receive evidence credit only. For direct substitutions the audit checked the benchmark action validator, the submitted quote, the document opened in the final, and the original scorer. This does not certify that the live model would have made the same choice.

| ID | Hypothesis and intervention | Diagnostic threshold | Result on the 43 |
|---|---|---|---|
| A | Store an unread result for each concept and open up to three late in the task. | 3 misses with new evidence | 0 from 99 opens. |
| B | Search separately for the least supported clue after step 20. | 4 with new evidence | 0 from 108 searches and 108 opens. |
| C | Compare proposed alternatives using corroborating documents and clues. | 2 supported corrections | 27 and 54 recovered, but 28 regressed. Net +1. |
| D | After three rejected actions in five steps, preserve a legal answer in case the last step would be empty. | 4 stalls detected, 2 legal backups, at most 1 existing pass touched | 5 stalls detected. Three blanks received legal backups. Only 54 was correct. No lost passes. |
| E | Protect a cited value for the requested field before accepting another entity or title. | 1 correction with no lost passes | 27 and 54 recovered, 28 protected. Net +2. |
| F | Combine a new entity from a search result with a different clue. | 2 with new evidence | 0 from 108 searches and 108 opens. |
| G | Rank documents by joint above-median Jev support across clues. | 2 misses with new evidence | New references on 19, 27 and 48. No new answer text. Displaced evidence in two passes. |
| H | Check whether truncated action responses already contain a complete usable choice. | 2 misses with recoverable actions and 1 complete correct finish | Recoverable opens in 1 miss. No verified finish. |
| I | Preserve the first lead, then choose each source for the extra coverage it gives weaker concepts. | 1 new answer document, no citation displaced on passes | Reached 44116 on 51. No citations displaced. |
| J | Combine I, D and E. Use D for blanks after stalls, E for other decisions. Count only document access on changed histories. | 3 distinct opportunities, 2 scorable | 2 scorable corrections and 1 new answer-bearing source. |

**Why the safeguard matters.** On 28, the unguarded comparison replaced a correct symposium title with the title of a related report. E protected the cited field instead. On 46, even the replacement was wrong. On 66 the proposed quote came from a document missing from the final question's opened set, so the [independent check](summarize.py) rejected it.

**Reliability.** In the 43 frozen finals, 42 of 399 action-model responses were malformed. All 42 reached the 768-token output limit, 37 while writing a note. These failures differ from HTTP blocks. The audit found no complete verified answer in those partial outputs. Sending required action fields before free text merits a separate live test. The 399 calls are a subset of model traffic, and the 1,118 final steps also include automated actions.

## How to read the estimates

[Distribution tables](distributions.json) · [Scenario calculation](summarize.py) · [Late case checks](late.py)

There are two distinct questions. First, what could a deterministic change rescore on the same evidence? E gives 23/43 in that limited test versus 21/43 recorded. One gain came from development and one from the additional groups. Second, what if a future run only sometimes reproduces these opportunities? For the latter, each script records an explicit assumed probability of conversion or regression. The calculation combines independent Bernoulli outcomes for distinct tasks by exact convolution. Multiple routes to the same answer do not count twice. The probabilities are sensitivity assumptions. We have no repeated fresh runs that could calibrate them.

The separate resample_same_mix entries for C, D and E draw 22 misses and 21 passes with replacement from their respective observed strata. They describe empirical variability if these frequencies held, including the possibility of repeatedly drawing one of the known recoveries. They cannot detect unseen regressions or remove selection bias. The other entries model one opportunity per actual task.

### Estimated fixes on the locked 22 misses

These are illustrative scenario masses in percent before losses. Zero credit means the probe found no qualifying evidence, not that improvement on a live run is impossible. The expected losses column is a separate sensitivity estimate on the 21 passes. It is not a measured error count.

| Method | 0 | 1 | 2 | 3 | Mean fixes | Mean lost passes | Mean net |
|---|---:|---:|---:|---:|---:|---:|---:|
| J · coverage, backup and safeguard | 4.95 | 29.90 | 45.35 | 19.80 | 1.80 | 0.20 | +1.60 |
| E · protect supported fields | 20.25 | 49.50 | 30.25 | 0 | 1.10 | 0.10 | +1.00 |
| D · legal fallback | 20 | 80 | 0 | 0 | 0.80 | 0.05 | +0.75 |
| I · complementary coverage | 55 | 45 | 0 | 0 | 0.45 | 0.10 | +0.35 |
| C · compare alternatives | 20.25 | 49.50 | 30.25 | 0 | 1.10 | 1.05 | +0.05 |
| H · incomplete action audit | 100 | 0 | 0 | 0 | 0 | 0 | 0 |
| G · Jev intersection | 72.9 | 24.3 | 2.7 | 0.1 | 0.30 | 0.37 | −0.07 |
| A · unread pointers | 100 | 0 | 0 | 0 | 0 | 0.77 | −0.77 |
| F · search using a new entity | 100 | 0 | 0 | 0 | 0 | 2.21 | −2.21 |
| B · weakest clue search | 100 | 0 | 0 | 0 | 0 | 2.26 | −2.26 |

**J, the combined test.** On 34 unchanged histories we can rescore the proposed final decision, moving from 19 to 21 correct. Nine histories would change, including successes 22 and 40. They have no replayable final answer under J. We cannot report a measured 43-task score for J. For comparison, E alone never changes the opened set and kept all 21 previous passes.

The base scenario assigns 55% to reproducing the supported swap on 27, 80% to the saved fallback on 54, and 45% to converting the new biography into a correct answer on 51. The three loss assumptions are 5%, 10% and 5% on 22, 24 and 40 respectively. The resulting net changes are −1 or worse at 1.3%, no change at 9.8%, +1 at 32.5%, +2 at 40.3%, and +3 at 16.1%. Holding all else fixed while varying biography conversion from 0% to 75% moves the chance of +3 net from 0% to 26.8%. Even this interval is conditional on the other assumptions. Model randomness could affect tasks outside the observed signals.

**Decision.** Test E first for the lowest-risk direct change or J for broader coverage. The proposed live bar is at least three net additional finals on the locked group with at least 20 of the 21 prior passes retained, no more than 30 actions and at most 10% extra average cost. No offline test demonstrated that full result. If spending is limited, compare the variants on the logged decision points first, then validate the selected rule from empty memory on a fresh group. Avoid tuning on the held-out results.

### Reproduction

Follow the [Web Search handoff](../../experiments/concept_subspaces/docs/websearch.md#continue-on-a-new-windows-laptop) to prepare the environment. Exact replay needs the three original folders listed under [prior graphs and results](../../experiments/concept_subspaces/docs/websearch.md#prior-graphs-and-results), including question states, action and usage logs, timelines and memory checkpoints. These are private local inputs. A new batch needs only the supplied reference configuration. No model credentials are needed for the offline audit.

Run from the repository root in PowerShell. The first summary produces the independent citation checks used by the combination. The second includes J. The scripts write report outputs only. They leave the scores in the lab unchanged.

```powershell
.venv/Scripts/python.exe -B -X utf8 -m experiments.concept_subspaces.lab_websearch_gold
if ($LASTEXITCODE) { throw "Could not rebuild the local scorer cache" }
$folder = 'reports/websearch-diagnosis-20261228'
$scripts = 'audit','a_sim','b_sim','c_sim','d_sim','e_sim','f_sim','g_sim','h_sim','i_sim','late','cases','summarize','j_sim','summarize'
foreach ($name in $scripts) {
    .venv/Scripts/python.exe -B -X utf8 "$folder/$name.py"
    if ($LASTEXITCODE) { throw "Check $name before continuing" }
}
```

Generated case details, answers, and document excerpts stay local. The aggregate scenario file is included for inspection without traces.

The original trajectories used the same Qwen model, PCMS configuration and 30-action limit. B and F can use only the local BM25 part of hybrid retrieval. G and I reuse the recorded Jev matrices available on 15 tasks. Missing matrices are left untouched. Scores and evidence are from the existing experiments. Cost and runtime impact on live inference remain unmeasured.
