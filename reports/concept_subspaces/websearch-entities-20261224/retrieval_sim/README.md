# Which searches could have exposed missing answers?

**Two additional evidence paths appeared in seven misses.** The first two searches from the earlier Jev ranking reached sources for 22 and 26, with both relevant passages still visible under a five-passage limit. The current ranking reached neither. A search combining the first review leader and requested field reached 22 alone. These results measure access to evidence. No actor chose a new answer.

## Comparison

Every simulated policy keeps the entity run through the action immediately before the first review. All action counts include rejected actions, searches, opens and one submission. The last column uses the first passage of each newly opened document, followed by lexical matches until the five available slots are filled. Each span is at most 360 characters. This is a proposed review display. The original 1,024-token PCMS context stays fixed.

| Review policy | Actions across seven | Range per case | New cases with supporting documents | New cases with supporting quotes |
|---|---:|---:|---|---|
| Recorded review | 127 | 12–23 | None | None |
| First leader + requested field, two opens | 112 | 12–21 | 22 | 22 |
| Two current Jev title queries, two opens each | 133 | 15–24 | None | None |
| Two earlier Jev title queries, one open each | 119 | 13–22 | 22, 26 | 26 |
| **Two earlier Jev title queries, two opens each** | **133** | **15–24** | **22, 26** | **22, 26** |
| Earlier titles + requested field, same limits | 133 | 15–24 | 22, 26 | 22, 26 |
| Leader + field, then two earlier title queries | 154 | 18–27 | 22, 26 | 22 |
| Two earlier title queries, then leader + field | 154 | 18–27 | 22, 26 | 22, 26 |
| Up to five earlier title queries | 193 | 24–30 | 22, 26 | 22, 26 |

**22.** The first leader was Rasheedat Ajibade. Her full name, a shortened field query and the earlier title probe “Falcons Ajibade” each led to documents 52135 and 72814. Both give December and Nigeria. The sources disagree on city. Passage 72814:0 supplies the birth fields despite a noisy year. Passage 52135:2 independently supplies both. Simple lexical ranking surfaced a contract signed in December and a nationality mention. Neither passage establishes the requested birthplace. Choosing excerpts matters even with the correct subject.

**26.** Binding the field to Mark Prochazka kept the search on the wrong business. The second earlier title query “Legend Nadia Santini” led to 43063 and 92612. The two retained passages 92612:0 and 92612:2 link Dal Pescatore to the 1974 takeover with her husband and the 1996 Michelin award. The other source covers the marriage and honeymoon. The fruit clue remains unverified. Leading with another query displaced both retained passages under the first-passage rule.

**19 and 28.** The answer strings were already present before review. State-bird tables include the same bird in different rows, and the symposium title alone does not establish a reference link. Neither counts as a new retrieval gain. **20, 24 and 27** had no complete literal target in the opened documents across the tested variations. This does not exclude alternative spellings, indirect evidence or other searches.

## Uncertainty and interpretation

The local replay gives a concrete path to two additional values. Three recoveries require at least one more successful inference if both convert. No sampled actor decisions estimate that conversion probability. The sample is seven previously studied misses. The four retention cases were untouched. Neither overall accuracy nor retention can be estimated here.

The first leader alone or with a shorter field reached the same case. Adding fields to the older two title searches made no difference. Opening only the first result preserved document reach but lost the essential 22 quote. In the two-query earlier policy, purely lexical or one-per-query packing dropped the explicit birthplace. Reserving two to four slots for initial passages retained both cases. These intermediate slot allocations were added after seeing the extremes. An unrelated music article also contained both answer words on 22. The [manual audit](review.py) excludes incidental mentions and checks passages only after selection.

## Reproduction

Run from the repository root with the pinned local MAGE index available.

```powershell
$folder = 'reports/concept_subspaces/websearch-entities-20261224/retrieval_sim'
.venv/Scripts/python -B -X utf8 "$folder/replay.py"
.venv/Scripts/python -B -X utf8 "$folder/coverage.py"
.venv/Scripts/python -B -X utf8 "$folder/review.py"
```

[Plan](PLAN.md) · [Audited counts](summary.json) · [All selections and literal matches](coverage.json)

[Replay](replay.py) checks byte-identical snapshots, archives and indexed recall between the 24 December entity run and 23 December challenge run. It reconstructs both local title rankings from logged Jev scores and verifies the recorded order. The earlier reader scored previews against the whole question. The current reader used the maximum across independent clue assessments and a different preview pool. The comparison cannot isolate which changed component mattered. The source-title variant uses headings of already open documents mentioning the leader. A literal mention alone does not prove identity.

MAGE returns six lexical hits before appending dense hits. All 28 recorded opening searches matched the local Lucene prefix. Only this prefix was used for new actions. Across variants, 173 case-query pairs produced 246 distinct case-document pairs considered for opening. No new embedding, model, Jev or web calls were made. Logged Jev judgments could cost money to regenerate.

[Coverage](coverage.py) freezes queries, opened IDs and quote selections before reading answer references from the existing seven-case audit. It matches normalized complete target text, or both short comma-separated fields, in each document and passage. The lexical score doubles overlaps with search and field words, then adds clue overlap. Ties follow source order. The policy key gives the strategy, maximum opens per query and search cap. Raw documents, excerpts and frozen choices stay in `tmp/entities-retrieval-sim`. The selection digest is in both result files.
