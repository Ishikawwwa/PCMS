# Finding a third answer on the frozen development cases

**The best lead is a search that combines two independent clues without naming a guessed entity.** The search produced a new document for case 24. Whether the reader can use it remains untested. This is a retrospective diagnostic on known failures.

## What stays fixed

Run the existing two-source comparison first. Leave a grounded winner alone if two documents contain its subject and proposed answer, at least two identifying clues have support, and no conflict was flagged. This protected 22 and 26 on the saved trace. It could also protect a wrong answer in another task. The gate never sees a reference answer, score or task ID.

## Evidence for each proposal

| Hypothesis | Offline result | Remaining uncertainty |
|---|---|---|
| Search pairs of clues before committing to a name | Three searches each for single and paired clues uncovered no new literal answer. A wider search returned a first-ranked document containing the missing title for 24. | The wider policy was explored after seeing the initial results. A fresh reader must identify the relevant facts and pass verification. |
| Ask for distinct values and what each names | In 28 the existing adjacent-label check could expose the full benchmark title from the submitted citation. | The report title and the symposium title are different. The saved article ends before the reference list, so matching words alone cannot resolve the intended citation. |
| Establish the owner independently of the requested value | In 19 the same bird appears beside Idaho and Nevada in passages 90931:5 and 90931:7. The reader had focused on Texas. | The table alone cannot establish the state. The other clues need independent support. |

## Cost and scope

The broader diagnostic tries pairs in their original order, opens the first unseen document per pair, then uses a title search for the strongest lead. It reserves a final submission and stays within the 30-action limit. The highest-ranked document across the nine pair searches for 24 was 45793. It names *Malcolm & Marie* and includes a 106-minute runtime, 35 mm film and the two leads. Neither follow-up document contained the same normalized title. That leaves the ordinary evidence check available, without enough support for the two-document override.

| Case | Saved actions | Additional actions in the broader policy | New literal answer in opened evidence |
|---|---:|---:|---|
| 19 | 6 | 15 | None |
| 20 | 6 | 15 | None |
| 22 | 26 | 0 | Existing answer protected |
| 24 | 8 | 21 | Yes |
| 26 | 23 | 0 | Existing answer protected |
| 27 | 21 | 9 | None |
| 28 | 4 | 15 | None |

This would raise the action count from 94 to 169 across seven if applied throughout. It says little about actual charges, which depend on how much new text is scored. A cost-conscious trial can start on the frozen failures and evaluate the unchanged two successes separately. Require one new evaluator pass, both existing passes preserved and a trace showing that the new evidence caused the correction.

## Limits and reproduction

No provider calls or model resampling took place. Only the six lexical results at the front of the benchmark's hybrid search were available. The broader diagnostic uses word coverage to estimate which source to inspect. PCMS would still need Jev and the actor to verify it. Literal matching can miss aliases or count unrelated text. These observations provide no calibrated probability or evidence on unseen cases.

Read the [plan](PLAN.md), [first search results](availability.json), [broader search and actions](wider-lookups.json) and [answer coverage](wider-availability.json). From the repository root, run `.venv/Scripts/python -B -X utf8 reports/concept_subspaces/websearch-paired-sources-20261224/options/check.py` and then `.venv/Scripts/python -B -X utf8 reports/concept_subspaces/websearch-paired-sources-20261224/options/wider.py`. Each script saves its retrieval choices before checking the answer key.
