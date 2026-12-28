# Can PCMS reach seven correct finals?

**Progressive Web Search · 11 development questions · Offline assessment · 23 December 2026**

**Decision — keep the fresh run on hold.** One pair of earlier readers can reproduce seven exact answers from saved outputs. It was selected after examining the cases. On the required frozen v2 history, the best directly rescored simulation reached five. The proposed next experiment has evidence paths to two more. Neither new answer has been produced on that history.

| Result | Official | Exact | Original four retained | Evidence |
|---|---:|---:|---:|---|
| Incremental v2 | 4/11 | 4/11 | 4/4 | Recorded finals |
| A + B on frozen v2 | 3/11 | 3/11 | 3/4 | Recorded finals |
| Stop at first A + B submission | 4/11 | 4/11 | 4/4 | Saved proposal at each stop |
| First submission with an alternative quoted span | 5/11 | 5/11 | 4/4 | Offline substitution in three answers, one gain |
| Two earlier readers with a citation rule and span selection | 7/11 | 7/11 | 4/4 | Retrospective selection on a **different archive** |
| Proposed targeted evidence search | Unmeasured | Unmeasured | Unmeasured | Reached two new sources of answers on v2 |

The four v2 passes were 16, 21, 23 and 25. Seven requires three more and no losses. The released matcher and normalized exact agreement were both checked. Only finals count. This assessment spent ₽0 on new API requests. All experiments, saved memories and launch gates are unchanged.

## 1. What actually got to seven

Twelve completed methods share the same older pre-final archive for every question. We checked all 132 ordered pairs. The most informative reconstruction starts with the semantic Jev reader and runs the overlapping-subspaces reader as a challenger. The branches use independent logged trajectories. A challenger exceeding the remaining 30-action allowance cannot change the first answer.

1. Prefer the first proposal. Let the challenger win only if it cites more newly opened documents containing all the words of its answer in the same cited excerpt. A tie preserves the first answer. A word match alone cannot establish the relationship.
2. In the winning reader's visible passages, look for a single quoted alternative directly next to a word from the request and in a passage containing the proposed answer. The simulation substitutes the alternative. In a real agent, expose it for a role check. Automatic substitution produced unrelated quotations on other questions.
3. Score predictions only after the selections have been made. [Independent verification](verify.py) reconstructs the decisions from actor messages, checkpoints and visible evidence without reading scored outcome files for prediction. [Verified outputs](verified.json) include the prediction digest.

| Component on the older archive | Official | Exact | Mechanism |
|---|---:|---:|---|
| Semantic Jev alone | 5 | 5 | Kept 16, 21, 23, 25 and solved 26 |
| Overlap alone | 6 | 5 | Lost 16, solved 22 and 26, shortened 28 |
| Semantic Jev with the span test | 6 | 6 | Recovered the full event title on 28 |
| Both readers with the citation rule | 6 | 6 | Switched to the alternative on 22 |
| Both changes | **7** | **7** | Passed 16, 21, 22, 23, 25, 26, 28 |

**Why the result is fragile.** Only one of 132 ordered pairs reached seven exact matches under that combined policy. Removing the overlap reader leaves a maximum of six even with perfect selection across the remaining saved answers. Allowing 20 actions instead of 30 also eliminated every seven. The two full historical traces together recorded ₽106.41 plus 13 failed requests with unknown charges. The selection simulation accounts for 186 steps and discards late challenger decisions on 24 and 28. The recorded costs cover the full historical traces. The simulated policy has no measured bill.

A looser policy that preferred more new sources without checking their text gave seven official successes for seven pairings. Their common dependency was the same overlap run. On 28 that run cited a geography source and used a shortened title. Plurality voting produced five. The pair counts measure sensitivity to choice of method. The methods share data, prompts and trajectories, so the counts cannot be interpreted as success probabilities.

## 2. What the current v2 archive supports

### Stop before repeating an unsupported objection

The matrix generated three submissions per question. Even choosing the best submission with knowledge of the answers gives just four. Of 33 reviews, 29 contained no valid mark on the requested field. Two more had a mark that failed the Jev threshold. In total the field was unknown in 31 reviews. An unknown field triggered repeated searches and 16 changed from a correct answer to a wrong one.

| Stop rule on saved A + B proposals | Correct | Actions | Known ₽ |
|---|---:|---:|---:|
| Recorded A + B | 3 | 180 | 112.60 |
| First valid proposal | **4** | **95** | **53.93** |
| After one challenge | 3 | 138 | 81.10 |
| Challenge only when the reviewer recorded a conflict | 4 | 102 | 65.32 |
| Stop on a repeated answer | 3 | 148 | 87.33 |
| Separate original v2 finals | 4 | 109 | 105.61 plus one unknown |

Amounts for simulated stops sum actual logged charges through each selected step, excluding setup. The first-proposal rule saves 52.1% against A + B at these prices. All planning work up to the first proposal is included. This calculation assumes the prefix stays unchanged. No counterfactual model response is counted.

The planner also lost 15 of 72 extracted constraints during exact source matching. Matching an unambiguous original span across ellipses or separating a trailing parenthetical would link 66/72 instead of 57/72. On 22 this rescues five missing links. Any qualifiers still need to be retained and checked. This is a structural improvement with no measured accuracy gain.

### Find evidence the first answer missed

The v2 archives contain 2,031 task-document pairs from earlier searches, 231 of which had been opened. Only five histories had opened any document cited by that question's released explanation, compared with nine on the older histories. Counting unopened leads raises v2 to nine too. A cited source can provide only a secondary fact. For example, a GDP table does not identify an actor.

The local audit tested 194 lexical queries from the request, its clauses, earlier questions and recorded v2 searches, plus 218 searches generated from lead titles. MAGE's hybrid search returns the first six lexical hits before appending distinct dense results. The audit used exactly that local lexical component for new probes. No replacement model was used. Only logged traces include the dense results and actual Qwen actions.

Reusing the full question as a lexical query found no cited source in the first six results on any task. Splitting it into clauses reached cited sources on 21 and 28. At a matched budget of 39 queries, the first clauses or earlier questions reached none, while replaying the actor's search text lexically reached two. These checks do not measure semantic search quality.

**A more useful alternative.** Keep the best unopened result of each distinct historical search using its already logged Jev score. Alternate high local score margins with repeat wins across earlier questions. Keep all distinct snippets for each winner. Test up to five searches built from distinctive, repeated title words and open the first two results of each. The ranking alternates rarity and repeated informative terms. This is a test of concept discovery. Capitalization is a rough English-language proxy for names and should not become a universal memory rule.

| Question | Failure | Result of the offline probe |
|---|---|---|
| 22 | The right lead ranked 11th among unopened results. The planner saw it, but the actor never saw the name. Five of six constraints were also discarded. | Probe 5 found two sources giving 8 December 1999 and Nigeria. They disagree on city. Both support the requested month and country. |
| 26 | The lead ranked 63rd. Only the first 110 characters of the first preview reached the planner. A later preview mentioned marriage and the family business. | Probe 2 found two sources naming Dal Pescatore. Both mention 1974 and 1996. Ordinary word matching ranked that evidence fourth or fifth out of six choices. |
| 28 | The correct title appeared in seven of eight actor prompts alongside a different title. | The span test recovered the complete requested title. The same test also substituted irrelevant quotes on 24 and 27. |

On 22 the two sources were 52135 and 72814. The only older run that opened either during the final answered correctly, compared with 0/11 of the others. On 26 the two sources were 43063 and 92612. Older runs opening either during the final scored 7/7, compared with 1/5 otherwise. The actor chooses what to open. These are associations, so they cannot establish what caused the gain.

### Check the alternatives against distractors

The first proposal cited only one distinct source on 21, 22, 26 and 27. Targeting those four would take up to 60 additional retrieval actions on top of the 95 recorded prefix steps. Reserve a final decision for each affected case if necessary. That gives 159 total actions at most, with at most 28 on any one of the four. The extra model cost is unknown. To stay below the known v2 cost, the four challenges together could spend about ₽51.68, or ₽12.92 per challenge on average.

On 22 all four tests of word overlap or distinctiveness ranked the relevant group first. On 26 those same tests favored other businesses. Comparing the same calendar values across two documents instead ranked the correct group first on both questions. It also suggested a wrong artist on 27. Applying it unconditionally would bring an irrelevant alternative into 25. Matching a date is useful for selecting evidence. The actor must verify which event and subject the date describes.

Four of six exploratory title-ranking variants reached both 22 and 26 with five searches each. The illustrated ranking missed 22 with only three. Independently perturbing logged Jev scores in 100 deterministic trials per range kept both useful leads in the five slots 95 times at ±0.01, 91 at ±0.02 and 46 at ±0.05. These are arbitrary stress tests. They do not model measured service variance or the probability of getting seven answers right.

## 3. What to test next, in order

These hypotheses are candidates for one future controlled replay. The rules must use current-task observations alone. The examples below are diagnostic checks. Names, document IDs, expected values and question numbers must stay out of the system.

| Priority | Hypothesis and implementation | Expected result and disproof |
|---|---|---|
| 1 · Preserve a provisional answer | Unknown evidence is a reason to investigate. Retain the answer until a contradiction or stronger supported alternative appears. Stop when a challenge repeats without new evidence. | Preserve all four passes. Require at least 25% lower cost than A + B for the stopping change alone. Losing a pass to an unmarked field falsifies the safeguard. This change alone has a four-answer ceiling on the saved submissions. |
| 2 · Follow a different subject | If all support comes from one source, choose alternative subjects using the best leads within earlier searches. Retrieve two corroborating documents. Ask Jev to test the actor's proposed subject and the alternative on the same original conditions. Require explicit evidence for a switch. | Recover two additional exact finals while retaining all four. Confirm a previously unopened source led to a new subject and the actor cited its requested value. The probe failed if a lead was available but the agent never opened or used it. |
| 3 · Bind the answer to its requested role | When multiple names or values occur together, show the competing spans with the surrounding source sentence and ask which one plays the requested role. Keep the current answer when unresolved. | Gain a further exact match without changing a previous pass. Check that the selected span describes the requested object. Reject the automatic quotation heuristic if it promotes unrelated speech or song titles. |
| 4 · Preserve source constraints | Link constraints to original text ranges before model summarization. Keep original qualifiers and separate unknown evidence from contradiction. | At least 90% structurally linked and no lost qualifiers on inspection. Evaluate this as an engineering check separately from final accuracy. |

**Combined success criterion.** One frozen v2 replay must produce at least 7/11 official successes and retain all four original passes. Report exact agreement, support for changed answers, total charges, unknown charges and wall time. Use the same Qwen 3.6-27B route on Chutes FP8 via Polza, Jev, Qwen3 embedding model, hybrid corpus, 1,024-token initial memory allowance and 30-action limit. A missed threshold leaves the fresh trial on hold. The preceding 7/11 historical reconstruction does not satisfy this condition.

### Remaining weaknesses

| Question | Diagnosis |
|---|---|
| 16 | A correct first answer was displaced. Protect it when the only objection is missing evidence. |
| 19 | The state-to-bird mapping existed. The actor never established the right state. The reference itself uses a one-year growth figure for a longer requested interval. |
| 20 | A passage connecting the actor, year and production existed but did not reach the actor. The released explanation says the final cast member came from background knowledge. |
| 21, 23, 25 | Stable passes in the original and A + B. A broad challenge could distract from the evidence that already works. |
| 22 | The actor committed to one meaning of an ambiguous term too early. The reference also acknowledges missing details. |
| 24 | No cited reference document appeared in the saved v2 archive. The reference describes uncertainty over the film format and award count. |
| 26 | The model read a generic distinction as a brand name. The relevant story was buried in an unopened lead. |
| 27 | Earlier searches touched a related musician. The requested artist was never resolved. Calendar overlap can reinforce the wrong identity. |
| 28 | The title of a report and the title of a symposium are separate candidates even in a single passage. |

Questions 19, 20, 24 and 27 were never correct across the twelve older replays. The current plan has little margin if any of the three expected gains fails. The evidence supports a conditional path to seven. It cannot certify what a fresh actor will answer.

## Reproduction and limits

The analysis was developed after inspecting these questions. The historical pair and ranking examples were selected retrospectively. Even if a paid replay eventually meets the threshold, evaluate the locked method on untouched questions before making a general claim. Do not select per-question winners using the benchmark labels. No benchmark or memory code was changed.

- [Plan](PLAN.md) · [Decision and cost replay](decisions.json) · [Pair sweep](pairs.json) · [Span changes](spans.json)
- [Per-question source reachability](evidence.json) · [Competing source ranks](challenge.json) · [Stress tests](stress.json) · [Independent score check](verified.json)
- [A + B run](http://127.0.0.1:8790/?run=concept-subspaces-lab-websearch-20261223-120210-matrix-ab) · [Original v2 run](http://127.0.0.1:8790/?run=concept-subspaces-lab-websearch-20261222-162203-incremental-v2)

The scripts use the existing project environment and local run folders. From the project root, run the following for the fast check and full offline reproduction.

```powershell
.venv/Scripts/python -X utf8 reports/concept_subspaces/websearch-assessment-20261223/verify.py
.venv/Scripts/python -X utf8 reports/concept_subspaces/websearch-assessment-20261223/reproduce.py
```

Add `--rebuild-index-probes` to the second command to repeat the local Lucene searches. Raw probe text stays under the ignored `tmp` directory. The released explanation's document citations measure partial source coverage. Other documents may also contain valid evidence. They are used only in evaluation. No new Jev, Qwen or embedding responses were generated.
