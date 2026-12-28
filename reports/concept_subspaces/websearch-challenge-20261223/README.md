# PCMS · Frozen v2 evidence challenge

23 December 2026 · Progressive Web Search · [Lab results](http://127.0.0.1:8791/?run=concept-subspaces-lab-websearch-20261223-133635-challenge) · [Audit data](audit.json) · [Verification script](audit.py)

**4 of 11 finals passed (36.4%).** The same four passed by normalized exact agreement. The released evaluator confirmed zero gains and zero losses against incremental v2. Retention passed at 4/4. The requirement of seven correct answers failed, so no fresh sessions ran.

## What we tested

**Hypothesis.** Repeated reviews had displaced a correct first submission. Protect the provisional answer, look for a different subject when only one source supports it, and verify competing names in context. The expected mechanism was two new successes through alternative subjects and one through better role identification. The preregistered metric required all four previous passes and at least seven successes on the same 11 finals.

The runner verified each pre-final journal, source archive, starting context and saved Jev discovery scores. It created a new final action history for each task. Qwen 3.6-27B ran on Chutes FP8 through Polza, Jev returned 1.14.0, and hybrid search used Qwen3 Embedding 8B. The initial memory limit was 1,024 tokens and the action limit was 30. The review used the current request, its archived leads and opened text. No task IDs or answer keys governed its decisions.

## What happened

| Task | Result | Submission | Search probes | Steps | Recorded ₽ |
|---|---|---|---:|---:|---:|
| 16 | Retained | Elaine | 0 | 22 | 10.01 |
| 19 | Miss | Cactus Wren | 0 | 4 | 2.55 |
| 20 | Miss | Ralph Waite | 0 | 8 | 7.91 |
| 21 | Retained | Revista Română de Statistică | 0 | 5 | 3.08 |
| 22 | Miss | February, United States | 5 | 20 | 4.04 |
| 23 | Retained | The World Of The Dream Merchants | 0 | 13 | 6.18 |
| 24 | Miss | Priscilla | 0 | 8 | 4.54 |
| 25 | Retained | Kigali Arena, Kigali, Rwanda | 0 | 8 | 5.22 |
| 26 | Miss | Ferrero | 5 | 26 | 6.10 |
| 27 | No submission | Action limit | 0 | 30 | 16.30 |
| 28 | Miss | Digitization of the Timbuktu Manuscripts: A Case Study | 5 | 16 | 3.23 |

1. **First answer.** All ten submitted answers matched the first proposal. Task 16 kept Elaine. Earlier A + B had changed Elaine to Yentl. This is compatible with the safeguard working. The paths differed even under the same model configuration, so the comparison cannot isolate its causal contribution.
2. **Alternative subjects.** Three single-source submissions triggered 15 searches and 27 opens. All three reviews returned `keep` with empty reasons. The schema permitted this. The additional Jev check comparing subject and requested value happens after a proposed switch and never ran. On 22 the first branch in the actual comparison prompt included Ajibade’s December birth, Nigeria, consecutive competition wins and a contract extension (52135 and 72814). On 26 the first branch included Dal Pescatore, the spouse, 1974 and 1996 (43063 and 92612). The review retained the original in both cases. This locates the failed decision. It does not show that the model understood every clue.
3. **Name and role.** No proposal matched the trigger requiring a quoted alternative beside a request term in a passage containing the original answer. On 28 no pre-submission actor prompt contained the symposium passage that appeared in the earlier A + B replay. These results leave the effect of the role check unmeasured.
4. **No submission.** Task 27 spent 15 actions searching, 10 opening sources and five on invalid outputs. Its last actor response hit the 768-token output limit. The review never had a provisional answer to protect.

## Accounting and reproducibility

| Run | Final passes | Recorded ₽ | Requests without a known charge |
|---|---:|---:|---:|
| Incremental v2 final stages | 4/11 | 105.61 | 1 |
| A + B frozen replay | 3/11 | 112.60 | 0 |
| Combined frozen replay | 4/11 | 69.16 | 0 |

The combined replay used 160 actions with 18 rejections. Its 622 ledger entries include 582 completed model requests and 40 unsent connection timeouts recorded at zero charge. Charges comprised ₽53.213 for Qwen, ₽15.942 for Jev and ₽0.004 for embeddings. Two setup calls together cost less than ₽0.001. Elapsed wall time was 49m 40s including startup and recovery. The lab counted 47m 39s of evaluation. V2’s final-stage cost includes the original memory read. The two replays reuse the frozen read and exclude rebuilding earlier sessions. This comparison cannot establish lower full-session cost.

Two planning responses on 20 hit the output cap and interrupted the replay. The same run resumed with the same configuration. The eight completed result files retained their original hashes. Task 26 resumed with 25 actions complete. No scored question was repeated. All charges, including unsuccessful planning attempts, remain in the ledger.

The audit checks all 40 source hashes, the frozen inputs, actual actor contexts, local lead rankings, source quotations and action limits. It replays the released scorer and reconciles usage. From the repository root, run `.venv/Scripts/python -X utf8 reports/concept_subspaces/websearch-challenge-20261223/audit.py` with the original local run folders and source snapshot present.

**Interpretation.** These 11 tasks were used during development. A future test could require an independent prediction from the competing evidence before showing the first answer. The clearest observable outcome would be a candidate and source IDs for every comparison, including the ones that keep the original. No such test has been launched.
