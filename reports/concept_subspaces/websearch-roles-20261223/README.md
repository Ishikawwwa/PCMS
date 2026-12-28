# Progressive Web Search • Competing source roles

**24 December 2026 — 4/11 finals correct (36.4%).** The released scorer and exact match agreed on every final. PCMS retained three of four v2 passes. The requirement for a fresh run was at least seven passes including all four original successes. The lab kept the fresh run locked.

[Dashboard](http://127.0.0.1:8794/?run=concept-subspaces-lab-websearch-20261223-181203-roles) · [Trial configuration](../../../runs/concept-subspaces-lab-websearch-20261223-181203-roles/manifest.json) · [Gate](../../../runs/concept-subspaces-lab-websearch-20261223-181203-roles/gate.json) · [Detailed audit](audit.json) · [Previous replay](../websearch-discovery-20261223/README.md)

## What changed in the results

| Evaluation | Correct finals | Passed IDs |
|---|---:|---|
| Original incremental v2 | 4/11 | 16, 21, 23, 25 |
| Previous entity discovery replay | 5/11 | 21, 22, 23, 25, 26 |
| Current trajectory immediately before the role check | 4/11 | 21, 23, 25, 26 |
| Current final submissions | 4/11 | 21, 23, 25, 26 |

The previous replay solved 22. This time none of the six initial proposals on 22 contained the correct month and country. The role check saw no passage containing a complete proposed answer. The difference between the two runs therefore arose upstream. Their frozen inputs match, but they performed new searches and model calls.

## Hypothesis and outcome

**Hypothesis.** A reader can see the right source and commit to the wrong field. A second reading that keeps multiple literal values and distinguishes their roles should recover a missed answer without discarding a correct decision.

**Expected result.** At least one correction due to a role distinction, zero new losses, and 7/11 with all four v2 passes for a fresh run.

**Observed result.** The role check changed zero answers. It scanned 57 distinct value passages counted within each task. Of these, 23 yielded multiple labels. There were 22 comparison calls, 19 explicit distinctions and three alternative proposals. All three failed value verification. Across all 83 ranked proposals, the only questions with a passing proposal were the four that passed.

Two incorrect finals contained a correct intermediate label. These were checked against the released answers after submission.

* **19.** Source `90931:5` explicitly linked Idaho to Mountain bluebird. The comparison selected Iowa's row and rejected Idaho's. Later checks retained Northern Mockingbird. The error concerns which owner the clues identify.
* **28.** Source `28465:0` produced the complete correct symposium title. It was the only value returned for that passage. The comparison requires at least two distinct labeled roles, so the value never reached the verifier. The actor kept a different work's title.

Even correcting both cases in isolation would give 6/11 and still leave 16 unsolved. On 16, the actor made 13 rejected actions and reached step 30 with no provisional answer. The review chose Fanny. Elaine never appeared in the ranked proposals. On 26, the existing independent review had already changed The Party Shop to Dal Pescatore before the role check.

## Per-question trace

| Final | Submitted answer | Result | Steps | Passages checked | Multiple labels | New alternatives |
|---|---|---|---:|---:|---:|---:|
| 16 | Fanny | Miss | 30 | 4 | 2 | 1 |
| 19 | Northern Mockingbird | Miss | 25 | 5 | 4 | 2 |
| 20 | Ralph Waite | Miss | 30 | 4 | 1 | 0 |
| 21 | Revista Română de Statistică | Pass | 5 | 4 | 0 | 0 |
| 22 | February United States | Miss | 25 | 0 | 0 | 0 |
| 23 | The World Of The Dream Merchants | Pass | 23 | 4 | 0 | 0 |
| 24 | Costa Brava, Lebanon | Miss | 27 | 8 | 1 | 0 |
| 25 | Kigali Arena, Kigali, Rwanda | Pass | 27 | 0 | 0 | 0 |
| 26 | Dal Pescatore | Pass | 30 | 12 | 7 | 0 |
| 27 | Garth Brooks | Miss | 25 | 14 | 7 | 0 |
| 28 | Digitization of the Timbuktu Manuscripts: A Case Study | Miss | 21 | 2 | 1 | 0 |

## Cost and integrity

The run cost **₽160.75 in recorded charges** and took **1h 08m 49s after resuming**, including setup and retries. Evaluation alone took 1h 08m 06s. The previous day's stopped interval is excluded. The previous replay cost ₽158.33 with 21 unpriced attempts.

The new check used 57 labeling calls, 22 role comparisons and three local verification calls, totaling ₽2.44 within the recorded cost. Across the whole trial, 3,269 of 3,335 attempts completed. Of the 66 unsuccessful attempts, 47 were unsent, including the nine before the stop. Costs are unknown for 18 rate limits and one other network failure. The affected operations subsequently succeeded. There were no task timeouts or missing scores.

The audit reproduced the decisions from saved calls, verified all 47 source hashes and checked the 11 frozen contexts, archives, retrieval scores, source links, model identifiers and scorer outputs. The run used Qwen3.6-27B on Chutes FP8, Jev 1.14.0 and Qwen3 Embedding 8B through Polza. No previous final predictions were used for selection. This is a repeatedly inspected development set.

To reproduce the checks locally without provider calls, run this from the repository root with the archived runs present.

```powershell
.venv/Scripts/python -X utf8 reports/concept_subspaces/websearch-roles-20261223/audit.py
```
