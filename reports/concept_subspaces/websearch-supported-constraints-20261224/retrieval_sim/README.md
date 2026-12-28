# Two changes at the last decision

**7/11 in offline replay, up from 5/11.** Both the released matcher and normalized exact scoring accept the same seven predictions. Two changed answers passed and all five earlier passes survived. The decisions are deterministic substitutions over recorded traces. The analysis does not measure a fresh model run.

| Last decision | Exact | Additional passes | Actions across 11 |
|---|---:|---|---:|
| Recorded | 5 | None | 296 |
| Contiguous clause overlap only | 5 | None | 296 |
| Previous proposal linked through a source | 6 | 16 | 307 |
| Quoted value next to a requested term | 6 | 28 | 296 |
| Both changes | **7** | **16 and 28** | **307** |

### Reconnect an earlier proposal to its source

Use the last recorded answer as the default. Look for an earlier unverified response to a question covering at least 70% of the requested field's content tokens. Prefer greater overlap, then recency. Ignore unchanged, missing, uncited and longer-than-ten-word responses. Extract a repeated capitalized term from the proposal's cited source, preferring short headings. If at least two actions remain, search the proposal, repeated term and requested field. Open at most two new documents from the six lexical results. Require the proposal and repeated term in one new passage with a requested field word. The repeated term must be absent from the request and visible in the original cited source.

On 16 the earlier proposal was *Elaine*. The cited tennis article in 70881:10 mentions Seinfeld. The top lexical result 83150:0 identifies Elaine Benes, the series Seinfeld and her gender. This replaced *Hannah* at 30 actions. The source supports the character association. The article dates in the question differ, and these passages do not establish the entire chain or lead status. The reviewer previously saw the source passage, while the actor's prior prompts lacked the name Seinfeld.

Four cases had enough remaining actions and an earlier candidate, triggering four searches and seven opens. Only 16 passed the replacement checks. Searching with only the source term and field, the proposal and field, or the proposal and source term gave the same seven exact answers. The shorter variants used different documents in some cases.

### Separate a report from its quoted subject

For every grounded ranked candidate, inspect its value passages containing the candidate. Keep a distinct quoted multiword span of up to 180 characters if immediately preceded or followed by a content word from the requested field. Use the alternative only when it is unique across those passages. New searches are unnecessary for this step.

On 28, passage 28465:0 identifies the report *Mass Digitization: Implications for Information Policy* and quotes the event title immediately before the word “Symposium”. The latter is the accepted answer. The reviewer saw this passage in three calls. The available excerpt of the citing article ends before the reference list, so the citation relationship remains unverified. If a verified citation link is mandatory, only the previous-proposal change remains and this replay scores 6/11.

### Sensitivity on older traces

The same two functions ran on every earlier ranked trace with matching snapshots, archives and indexed recall. All 11 current outputs were reproduced before the earlier traces were examined for scores. Identical query strings reused the cached six lexical IDs. Four new query strings used the same pinned local index. The earlier cases consumed at most 30 actions each.

| Earlier run | Cases | Logged | Combined | Newly correct |
|---|---:|---:|---:|---|
| Independent | 11 | 4 | 5 | 16 |
| Discovery | 11 | 5 | 7 | 16, 28 |
| Roles | 11 | 4 | 5 | 28 |
| Adaptive | 11 | 4 | 5 | 28 |
| Entities | 7 | 0 | 1 | 28 |
| Paired sources | 7 | 2 | 3 | 28 |
| Constraint pairs | 7 | 1 | 2 | 28 |

Across 65 earlier records, 8 changed and all 8 became exact passes. All 20 earlier passes were retained. On 16, two of three misses were recovered. The remaining miss exhausted all actions before the extra search. On 28, six of six misses were recovered. Both questions also had one already-correct occurrence apiece that stayed correct. Another 22 records from the matrix and challenge runs lacked compatible request and ranking fields. All repetitions share the same 11 development questions. They offer evidence about sensitivity to the prior trajectory, with no independent estimate of generalization or success probability.

### Reproduce

From the repository root with the local MAGE index available, run the following commands. The first step loads the pinned index and calls only its local lexical and document interfaces. The final action is replaced in place, keeping a single submission slot. No new embedding, Jev or model calls were made. The replay holds each actor trajectory fixed until submission and assumes these interventions run immediately before it. It reuses the existing 1,024-token context. Replacement evidence uses one or two verbatim passages of at most 360 characters each.

```powershell
$folder = 'reports/concept_subspaces/websearch-supported-constraints-20261224/retrieval_sim'
.venv/Scripts/python -B -X utf8 "$folder/fetch.py"
.venv/Scripts/python -B -X utf8 "$folder/decide.py"
.venv/Scripts/python -B -X utf8 "$folder/score.py"
.venv/Scripts/python -B -X utf8 "$folder/verify.py"
.venv/Scripts/python -B -X utf8 "$folder/sensitivity.py"
```

[Plan](PLAN.md) · [Local search probes](probes.json) · [Frozen choices](decisions.json) · [Scores](scores.json) · [Validated citations and actions](verification.json) · [Earlier choices](sensitivity-choices.json) · [Earlier scores](sensitivity.json)

The frozen choices were saved before scoring. The development cases and previous audits were already familiar, including a prior proposal to inspect quoted event titles. The rules have no case IDs or answer-key branches. The tight match on these two questions warrants testing on new questions.
