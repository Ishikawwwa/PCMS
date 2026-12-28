# Can a selector alone recover three of seven misses?

**No on the latest saved choices.** Only one of seven cases has an accepted whole answer anywhere among 112 ranked proposals or 67 literal local readings. A selector restricted to those choices has a hard ceiling of 1/7. This says nothing about a new retrieval or extraction run. The same seven development cases recur throughout, so a numerical probability for future runs is unsupported.

I scored each run independently with the pinned MAGE evaluator. The selector required a grounded, verified field, no conflict and at least one supported identifying clue in the same proposal. It broke ties by overlap between the requested field and the recorded local role, then by the eligible saved choice. An unresolved tie or no eligible choice counts as a failure. The selector never received a reference answer, a task ID or evidence from another run.

| Frozen replay | Saved passes | Any ranked match | Including literal readings | Selector passes | Gains / losses | Abstained |
|---|---:|---:|---:|---:|---:|---:|
| Independent | 1 | 3 | 3 | 0 | 0 / 1 | 6 |
| Discovery | 2 | 2 | 2 | 2 | 0 / 0 | 3 |
| Roles | 1 | 1 | 3 | 1 | 0 / 0 | 2 |
| Adaptive | 0 | 1 | 1 | 0 | 0 / 0 | 4 |
| Entities | 0 | 1 | 1 | 0 | 0 / 0 | 3 |

Each row covers seven cases. Matrix and Challenge each scored 0/7 and had no saved candidate ranking. They are outside the selector comparison. The two coverage columns use the key **after** selection to count cases with at least one matching value. Literal readings are copied from source passages but may be rejected or unresolved. Only readings linked to verified ranked fields can affect selection. Official and normalized exact results agreed throughout.

Across 35 ranked decisions, the rule eliminated all three explicitly contradicted provisional submissions by abstaining. It gained zero passes and lost one of four prior passes. The 18 abstentions include the lost pass. In the latest run, the selected month alone displaced a compound month-and-country answer in case 22. Neither passed. Role vocabulary overlap can reward an incomplete answer.

## Why the ceiling matters

* In Entities and Adaptive, the sole accepted proposal was for case 28. Passage `28465:0` named the symposium. The verified field lacked any supported identifying condition connecting it to the requested article. Requiring an identity clue also lost Independent's correct case 28.
* In Independent, case 22 had field scores of 0.58 and 0.56. Case 26 had scores of 0.18 and 0.10 despite four and three supported identity conditions. The three key matches in that run were never simultaneously eligible under any tested policy.
* Roles contained two additional literal matches. The local resolver marked the case 19 reading in `90931:5` incompatible and made no choice for case 28 in `28465:0`. Treating both as verified alternatives would overstate what the selector could use.

## Stability checks

No policy reached 3/7 on any single replay. With a 0.50 threshold Independent gained case 22 but still lost 28. With a zero-clue floor the selector preserved all existing passes and gained none. A 0.70 threshold, requiring two clues, disabling role overlap or requiring positive overlap where roles were supplied each gave the primary pass set. Reversing or duplicating the rankings changed no selections. In a separate post-score check, removing every proposal citing one document at a time changed 24 of 185 decisions relative to the primary rule. Six changes lost a pass, none gained one. These are dependent diagnostics.

For the next design, prioritize finding missing candidates and verifying complete fields against the same owner. A contradiction should trigger additional evidence gathering while budget remains. Merely abstaining prevented some unsupported submissions without adding any correct ones.

## Reproduce locally

From the repository root in PowerShell, run these scripts in order. All outputs stay in this directory.

```powershell
$folder = 'reports/concept_subspaces/websearch-entities-20261224/selector_sim'
& .venv/Scripts/python.exe -B "$folder/replay.py"
& .venv/Scripts/python.exe -B "$folder/evaluate.py"
& .venv/Scripts/python.exe -B "$folder/stress.py"
```

[Plan](plan.md) records the pre-score hypotheses and policies. [Replay](replay.py) checks snapshot, archive and indexed recall hashes for all 49 screen records against the entity manifest and reconstructs source grounding. [Evaluation](evaluate.py) checks the sealed [predictions](predictions.json), scorer and dataset hashes before scoring. [Scores](evaluation.json) give pass, exact, coverage and regression details. [Supplementary checks](stress.json) include document removal and recorded local resolutions. No retention case was evaluated.
