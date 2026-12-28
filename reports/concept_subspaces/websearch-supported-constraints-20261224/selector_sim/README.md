# Selecting between direct v2 and the supported-constraints reader

**The saved two-answer selector reached 7/11. Under the original 30-action limit, the best tested strict route reached 6/11.** A separate simulation reached 7/11 by serving repeat document opens from an internal cache without charging an action. This changes action accounting. None of these simulations is a new actor run.

All 11 cases were already exposed. The assignment disclosed the two arms' pass sets in advance. The [initial plan](plan.md) fixed a leader rule and revision controls before detailed trace review. Combining them was motivated by the traces. All 11 decisions for each policy were [saved](decisions.json) and hashed before [official scoring](evaluate.py). These are development results. No generalization probability follows from them.

## Selection with both paths available

Use direct v2 unless the second reader revised its own provisional answer and the revision uniquely leads on at least two supported conditions. Require grounding, no conflicting conditions and a strict improvement over the best eligible direct-answer row on the reader's board. Count distinct conditions in one proposal. Duplicate proposals do not add support. An unassessed direct answer gets zero observed support, a consequential asymmetry on case 26.

| Rule | Passes | Gains vs direct | Losses vs direct | Gains vs reader | Losses vs reader |
|---|---:|---|---|---|---|
| Direct v2 | 4 | — | — | 16, 23 | 22, 24, 26 |
| Supported reader | 5 | 22, 24, 26 | 16, 23 | — | — |
| Leader alone | 6 | 22, 24, 26 | 16 | 23 | — |
| Revision alone | 6 | 22, 24, 26 | 23 | 16 | — |
| Revised leader | 7 | 22, 24, 26 | — | 16, 23 | — |

Official and normalized exact results agreed. The oracle union was also seven. The selector chose the reader on 22, 24, 26 **and 28**, where both were wrong. The reader's board contained no accepted answer on 16 or 23. Both recoveries required the separate direct path.

Changing the clue floor to one or permitting tied leaders preserved seven. A floor of three lost 22. Requiring two documents lost 24. Requiring the direct answer on the board lost 26. Requiring numeric field support of 0.60 lost all three reader gains. Giving the reader priority when direct citations lacked answer tokens lost 16 and 23. See [all policies](evaluation.json).

## Action budget

The direct actor used 109 actions across the 11 finals and the reader used 296. Running both with one submission per case costs 394 actions. Even crediting identical successful searches and document opens leaves 383. Ten cases exceed 30 under both conventions. Capping a serial two-path attempt and defaulting to the first finished path yields four or five. Recorded final-turn ledger entries total 105.6140 RUB for v2 plus one unpriced request and 111.7118 RUB for the reader plus four unpriced. The summed 217.3259 RUB excludes unpriced charges and is not a forecast for the adaptive route.

[Exploratory routing](routing.py) uses the first saved ranking before optional pair searches. Continue the reader if its choice lacks a grounded, conflict-free identifying clue or if a unique revision already leads with two or more clues. Otherwise use the remaining budget to consult direct v2 from the same prior, reserving a submission. Fall back to the early choice if the direct path times out. The gate never consults future path length or scores.

* Counting every saved action gave **6/11**, 263 total, +3/−1 against direct and +1/−0 against the reader. Case 16 still failed.
* Serving already opened, byte-identical same-case documents internally gave **7/11**, 261 charged actions, +3/−0 against direct and +2/−0 against the reader. Three opens were reused. Case 16 needed 11 reader actions and 20 direct actions. Reusing document 16153 brought 31 down to 30. The current runner counts recorded opens. Skipping the charge requires a changed implementation and verification under the intended protocol.
* With caching, also diverting zero-clue boards lost 24. A one-clue floor lost 23. A three-clue floor preserved seven. See [route decisions](routing.json) and [scores](routing_scores.json).

## What was available

In 16 both main actors saw the prior unverified response in the second call at `history.hits.d7.text`. The reader discarded it. Its opened document 29511 mentioned an unrelated person with the same first name. In 23 the direct actor saw the exact title in unopened previews 86385 and 15340 at call four. It was absent from the reader's main actor prompts. Neither correct v2 submission cited the full answer tokens. Answer acceptance therefore does not establish source verification. [Literal exposure audit](visibility.json) covers all cases and cannot detect aliases.

## Reproduce

From the repository root in PowerShell, run the following local scripts. [Decision generation](decide.py) checks matching snapshots, archives, indexed recall and context, then reproduces the reader's saved comparison. The evaluator checks the decision hash, released scorer and dataset, and both saved arms' scores.

```powershell
$folder = 'reports/concept_subspaces/websearch-supported-constraints-20261224/selector_sim'
& .venv/Scripts/python.exe -B "$folder/decide.py"
& .venv/Scripts/python.exe -B "$folder/evaluate.py"
& .venv/Scripts/python.exe -B "$folder/routing.py"
& .venv/Scripts/python.exe -B "$folder/inspect_visibility.py"
```
