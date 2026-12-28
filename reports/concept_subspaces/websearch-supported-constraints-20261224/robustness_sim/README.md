# Does the seven-answer recovery survive small changes?

**The recorded run scored 5/11. A direct-first review simulation scored 7/11, all exact, on the latest saved trajectories.** It preserved four direct answers and recovered three misses. No previous complete ranked reader reached seven with that rule. The current ranking alone contains passing candidates on only five questions. With the saved direct answer also available, the hindsight ceiling is seven.

The [fixed diagnostic rules](protocol.md) gave **6/11** when weak evidence deferred to the direct actor. A unique leader requirement and a leave-one-reader-out vote used as fallback also gave six. Plain plurality gave four. Using only the reader’s own provisional answer as fallback gave five. The seven-answer simulations below were exploratory after inspecting provenance and action counts.

## What the simulation changes

1. Start with the conventional v2 direct answer. Treat its finish as a proposal and reserve one final submission. Replace the other reader’s initial search with that prefix. Count the entire saved review from its first step through submission.
2. Keep the direct answer if the combined trajectory exceeds 30 actions, the review's cited documents are unavailable, or support is weak. Otherwise use the reviewer’s submitted answer. Strong support requires a grounded entry with at least two distinct supported conditions, no conflict and no contradicted value. Repeated entries for one answer contribute their maximum support.
3. Check every document cited by entries matching that answer against the archive, direct history and saved review actions. This is a necessary document-access check. Different initial actions may change the next query, returned results, ranking, or whether the review happens at all.

The following comparisons hold each reviewer’s proposal pattern fixed. A vote draws on v2 and the other complete readers, one normalized answer each. Ties defer to v2. Earlier-only voting gives the same latest outcome. Scores are released passes out of eleven.

| Focal reviewer | Recorded | Vote only | Weak → direct | Weak → vote | Direct first, review fits | Direct first, changed proposals only¹ |
|---|---:|---:|---:|---:|---:|---:|
| Independent | 4 | 5 | 3 | 4 | 4 | 4 |
| Discovery | 5 | 4 | 6 | 6 | 6 | 6 |
| Roles | 4 | 4 | 5 | 5 | 5 | 5 |
| Adaptive | 4 | 4 | 4 | 4 | 4 | 4 |
| Supported constraints | 5 | 4 | 6 | 6 | **7** | **7** |

¹ A separate diagnostic accepts strong corrections only when the reviewer changed its own provisional answer. The old provisional answer would disappear if the direct actor replaced that prefix. This comparison therefore relies on extra saved information. Its four latest corrections include one wrong answer. It offers no further improvement over the budget proxy.

The three partial screens scored 0/7, 2/7 and 1/7 with the direct-first proxy. Those readers lacked complete retention data and received no votes. All variants use related methods on the same development tasks. These comparisons show sensitivity to process changes and cannot estimate success probabilities.

## Why the seventh answer is fragile

* **16** had a wrong provisional answer with two supported conditions. A simple strength rule trusted it. A full direct prefix plus review costs 35 actions and would lose access to one cited document, so the proxy keeps the direct answer. **23** had only one supported condition, also triggering fallback.
* **22, 24 and 26** would use 21, 28 and 24 actions respectively. Every cited document matching the submitted value on each was opened within its review. Holding the suffix fixed and adding 0–2 actions gives seven, 3–6 gives six, 7–9 gives five, and 10 or more gives four. The extra actions model overhead after the direct prefix.
* Keeping the latest review but replacing the initial answer, documents and action count with other readers' recorded provisional histories gives **7, 6, 5, 5, 6** for challenge, independent, discovery, roles and adaptive. Missing provisional answers count as failures, respectively 1, 0, 1, 1 and 2. These histories differ from the standard direct actor. Only the independent reader has all eleven provisional answers.
* Running both full branches and sharing one final submission would exceed 30 actions on ten tasks. Requiring both branches to fit and otherwise keeping the direct answer yields **4/11**.

## Cost and reproducibility

The supported run recorded ₽111.71 with four unpriced requests. Matching the direct final actor’s request IDs and counting final-turn Jev, embedding and failed requests adds roughly ₽55.52 with one unknown. **₽167.23 plus five unknowns** is an accounting scenario for duplicated work. A replacement could avoid some calls or trigger different ones. It does not certify the ₽200 limit. Historical voting assumes other answers are already available.

Run `.venv/Scripts/python -B -X utf8 reports/concept_subspaces/websearch-supported-constraints-20261224/robustness_sim/simulate.py` from the project root. [Code](simulate.py) verifies the frozen bytes across ten variants and direct context per task, writes [predictions](predictions.json) before loading references, then checks [results](results.json) with the pinned scorer. No provider, new search or changed trajectory was executed.
