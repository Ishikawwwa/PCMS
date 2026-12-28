# How hard is three of seven?

**Three recoveries are feasible but fragile.** Seven frozen-v2 variants achieved at most two together. A partial repair scenario puts three at **8.3%** with the older local reader profiles, or **5.0%** if the two recent search profiles get equal weight too. Substantially better conversion pushes the local scenario to **31.9%**. These figures describe assumptions about selected development failures. There are no independent reruns to calibrate a forecast.

## What actually happened

The script checked identical snapshot, archive and indexed recall bytes across variants for these seven misses only. It reproduced every saved final score using the released scorer. All 19 passing entries among 382 ranked entries also matched exactly after normalization. Repeated entries count once per question for all scenario calculations.

| Replay | Questions with a passing ranked entry | Recovered |
|---|---|---|
| matrix-ab | No comparable list | None |
| challenge | No comparable list | None |
| independent | 22, 26, 28 | 28 |
| discovery | 22, 26 | 22, 26 |
| roles | 26 | 26 |
| adaptive | 28 | None |
| entities | 28 | None |

Across the five comparable lists, the sequence below counts an answer marker in a saved actor or reviewer input, a passing proposal and a passing submission.

* **22 went 2 → 2 → 1.** A first-ranked local query led to 52135 and 72814, which contain birth details. That query fell to fifth in roles and adaptive, then seventh in entities.
* **26 went 3 → 3 → 2.** A second-ranked local query led to 43063 and 92612. Adaptive still had the lead but skipped the search. Entities lacked it. Reinstating only the top two searches on the latest list would miss both earlier paths.
* **28 went 5 → 3 → 1.** The title is in archived 28465. Two recent interpretations earned zero identity points against clues describing the citing article. The archival title alone does not establish a citation. A general reader needs to distinguish the source, relationship and requested value. Discovery would also need to generate a new proposal.
* **19 went 5 → 0 → 0.** Archived 90931 lists the bird for multiple states. The name alone fails to identify the state. **20, 24 and 27 went 0 → 0 → 0.** Markers use a normalized reference phrase, allowing up to 18 words between comma-separated components. They can miss aliases or count unrelated mentions.

## Exact scenario enumeration

Each profile keeps one variant's entire seven-question proposal pattern. We give independent, discovery and roles equal weight as the three ranked methods with the older local search mechanism. No answer or document moves between runs. The model varies conversion after the fact. Labels only score archived output and define retrospective diagnostics.

| Scenario | Local conversions given a proposal | Target selection | Target generation if missing | Three, local profiles | Three, all five |
|---|---|---:|---:|---:|---:|
| Observed conversion fractions, fixed lists | 1/2 and 2/3 | 1/3 | 0% | 3.7% | 2.2% |
| Partial role repair | 1/2 and 2/3 | 50% | 50% | 8.3% | 5.0% |
| Optimistic | 75% and 85% | 75% | 100% | 31.9% | 19.1% |
| Perfect selection on current lists | 100% and 100% | 100% | 0% | 33.3% | 20.0% |
| Perfect selection and title generation | 100% and 100% | 100% | 100% | 66.7% | 40.0% |

The middle case assumes the repair closes half the missing-title gap and raises title selection from one in three to one in two. Those are judgment calls. With conditionally independent conversions the calculation is (1/2 × 2/3) × (1/2 + 1/4 + 0) ÷ 3. Expected recoveries are 1.33. Only the first two profiles support both local paths. Independent lost both to verification, while discovery kept both.

With the same marginals, varying dependence between the two local conversions over its full feasible range gives **4.2–12.5%**. Allowing all three conversions to co-vary gives **0–25%** by the Fréchet bounds. Omitting one local profile at a time gives **4.2–12.5%** holding assumed conversions fixed. Allowing one further recovery outside those paths independently 10% of the time raises 8.3% to 11.5%. None of these ranges is a confidence interval. New discovery pathways or a changed action budget could alter the proposal patterns themselves.

Reproduce from the project root with `.venv/Scripts/python -B -X utf8 reports/concept_subspaces/websearch-entities-20261224/robustness_sim/robustness.py`. [Code](robustness.py) and [per-run records and sensitivities](results.json) are local only. No provider or retention evaluation was run.
