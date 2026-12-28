# PCMS Web Search • Independent entity discovery • 24 December 2026

[Follow-up simulations and live test design](simulations.md)

[Lab replay](http://127.0.0.1:8795/?run=concept-subspaces-lab-websearch-20261224-085622-entities) · [Verification code](audit.py) · [Earlier A + B + C trial](../websearch-adaptive-20261224/README.md)

## Hypothesis

The previous reader often chose a subject before investigating alternatives. On six of its seven misses the final list lacked a single passing entry. Planning separate searches for individual clues before committing to a subject could give the actor viable alternatives.

## Expected results

Recover at least three of the seven frozen v2 misses using the released final evaluator. Only then check the four earlier successes. The combined target requires all four retained and at least seven passes in eleven. The trace should show separate clue prompts, source passages for each proposed subject and at least three cases with a passing ranked candidate.

## Recovery check

**[0 of 7 recovered](verified.md).** All finals finished. Cases 16, 21, 23 and 25 remain untested because the three-recovery threshold was missed. No fresh session was launched.

The [seven traces](audit.json) contain **one acceptable answer in 112 ranked entries**. On six finals the first answer survived review, ignoring punctuation and case. On six finals the submitted answer had support for at most one identifying clue. Across twelve follow-up searches during review, zero used the full name of the leading subject in that round. That last count is literal. Some questions need indirect lookups, so it describes search behavior and does not by itself establish the cause of an error.

| Final | Submitted answer | Released answer | Passing entries / ranked | What the trace shows |
|---|---|---|---:|---|
| 19 | Northern Mockingbird | Mountain Bluebird | 0 / 11 | A source about Arkansas was used to support a guess about Texas. The initial guess survived a contradiction. |
| 20 | Kyle MacLachlan | Benjamin Whitrow | 0 / 13 | The source confirmed a father in *Fallout*. The question specified a novel adaptation, yet the four checks omitted that condition. Two review searches asked about GDP. |
| 22 | February, US | December, Nigeria | 0 / 21 | A lead on the footballer survived review. Five of six follow-up searches specified a wrestler. |
| 24 | Priscilla | Malcolm & Marie | 0 / 6 | The reviewer searched three variations on the filmmaker's awards. The selected film had support for just one of six conditions. |
| 26 | Schwem's Rubber Stamp & Trophy | Dal Pescatore | 0 / 17 | The takeover and spouse clues matched. The award and fruit clues remained open. The first guess survived when no alternative cleared verification. |
| 27 | Dr. John | Gyedu-Blay Ambolley | 0 / 35 | The review repeatedly searched for album details. No condition was verified for the submitted artist. |
| 28 | *Life and works of Africa’s most famous Woman scholar…* | *Scholarship and Libraries in Transition…* | 1 / 9 | The correct title was available. A biography earned more points for describing the scholar. |

Entries include repeated answers. The count asks whether the released evaluator would accept any entry on that exact list. It measures the best a different selector could do with those same proposals.

### Case 19 • The citation changed states

The opened document listed Idaho's Mountain Bluebird in passage 81336:13. No actor prompt contained the bird's name, although three separate reviewer prompts did. All five actor prompts contained Northern Mockingbird. The actor chose Texas but cited a row for Arkansas in 81336:4. The verifier flagged the pair as contradicted. The selector kept the initial answer when no alternative cleared its checks. The citation does not support Texas even if the two states share the same bird.

### Case 22 • The search lost its subject

1. The psychology search opened document 23479. It names Rasheedat Ajibade and describes diplomas in sports management and coaching psychology. The passage lacks her birth date. It is a useful lead with incomplete evidence.
2. The initial checker left all six conditions unknown for Ajibade. Her surname still appeared in all eleven actor prompts. Later, the intersection review credited the psychology clue and put her first in both rounds.
3. During review, the model proposed the same wrestler query twice. The second proposal was suppressed as a duplicate. Across all six searches following discovery, none named Ajibade. The two requests to extract her birth details both returned empty answers.
4. Passage 38434:0 supplied a birth date and birthplace for Kyle Dake. His proposal had support for the freestyle clue alone. Verifying his birth details did not establish that the question described him.

### Case 28 • The reviewer scored a different relationship

The question identifies an article, then asks for the title of a symposium paper in its references. The title in passage 28465:0 passed offline scoring and its local source check. It received zero points against clues describing the citing article. Passage 52104:0 supplied a different title that earned one point for describing a 19th-century scholar. That title won. Neither the title extraction nor the ranking rule established the necessary citation link.

## Controls

The run used frozen v2 context, archive and indexed recall. Each branch saw only the role and one literal clue when forming its search. Four searches and up to four source opens consumed ordinary actions within the 30-action limit. Polza supplied Qwen3.6-27B, Jev and Qwen3 Embedding 8B. Memory stayed at 1,024 tokens. No answer key entered discovery or the actor. These are selected development misses and cannot estimate overall accuracy.

The trial took 62 min 33 s including setup and connection waits. Recorded cost was ₽117.29 including ₽77.00 for Jev and ₽40.29 for the actor and judgments. Search embeddings added less than one kopeck. Seventeen rate limits and one HTTP 503 have unknown charges. There were 127 actions, one rejected action and no timed-out finals.

The offline command `.venv/Scripts/python -X utf8 reports/concept_subspaces/websearch-entities-20261224/audit.py` checks source hashes, v2 input bytes, branch isolation, opening order, passage links, provider retries, scoring and the recovery decision. It makes no provider calls.
