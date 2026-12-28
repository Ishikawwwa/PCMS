# PCMS Web Search • 28 December 2026

## Plan recorded before running the offline simulations

Use the first eligible rival, unseen-02 and unseen-03 runs. Lock 43 scored finals (22 misses and 21 successes), with Task 65 still pending. If its final arrives, keep it separate as a later observation. No new paid calls, no production changes and no future evidence, gold, case IDs or outcome flags to select an action. This is diagnostic work on inspected tasks. New samples are needed for validation.

All changes retain the PCMS concept index, evidence IDs, prompt and action budgets. Use the existing question and saved facts for each task in isolation. Simulate an intervention before the final choice and count new accessible evidence separately from correct answers. Compare against identical baseline histories and audit existing successes. Use gold only during evaluation.

1. A • Keep an unread source pointer for each concept. The actor often sees a useful result without opening it. At a stall, replace up to three redundant final actions with opening complementary unseen evidence from earlier result lists. Expect at least three misses to reach a new reference source or answer-bearing passage.
2. B • Search for the least supported concept independently of the current favorite. Several misses never saw useful evidence. Use up to three new short searches and at most three opens using the released search index. Expect at least four misses to reach a new reference source or answer-bearing passage. Record the limitations of a lexical-only probe if the live backend is hybrid.
3. C • Keep competing evidence separate by entity. Some answers were present but another candidate won or the actor gave up. Compare a compact set of alternatives supported by independent sources or clues before submitting. Expect at least two current misses to surface the answer as a supported alternative.

For each hypothesis the proposed live validation threshold is at least three additional correct finals net on these 43, retaining at least 20 of the 21 passes, at most 30 actions per final and no more than 10% additional average spend. The offline checks cannot certify this threshold. Describe uncertainty in conversion from better evidence to better answers, and expose assumptions and overlap. Do not select the best of multiple predictions per case.

## Additional hypothesis after the first error audit, before testing D

4. D • Store rejected actions beside the active intent. After three rejected actions in a short window, constrain the next move to executable alternatives. Preserve a previously grounded submission and reserve the last step for it if available. The final actor used 96 rejected actions across five misses. Expect the trigger to cover at least four of those misses and a legal, evidence-linked alternative to a blank submission in at least two of the four timeouts, without affecting more than one pass. Distinguish an executable response from a correct one. Use the same live thresholds.

## Exploratory follow-ups after seeing A through C

These are adaptations on inspected data, not independent confirmations. Retain the same 43 cases and decision budgets.

5. E • Keep an explicitly supported field value separate from competing entity names. C replaced one correct field value with a related title. Allow C to fill blanks or replace a weak incumbent only when the replacement has direct evidence and the original lacks a supported value for the requested field. Expect at least one recovery with no lost passes. Apply a single general rule across cases without exceptions.
6. F • Follow a source lead into another concept. A and B brought no new direct matches among the misses in the initial probes. Select a rare entity or phrase from a different result cluster and search it with a second clue. Select without answer labels. Use at most three searches and three opens from a fixed prefix, preserving submission time. Expect an extra source in at least two misses. Recompute the same evidence checks as B.
7. G • Reuse real, logged Jev scores to aggregate support across concept subspaces at the original decision step. Maxima for individual clues can miss a good multi-clue candidate. Change only the selection among already scored items, reserving a submission step. Expect at least two misses to reach an extra reference or answer-bearing source. Do not assign new scores where Jev did not run.
8. H • Check whether short, structured actions could actually help with malformed completions. Keep the memory unchanged. Audit already recorded final actor responses for truncated JSON and determine whether an unambiguous executable action or complete cited answer existed in the returned prefix. No repairs by guessing and no execution. Expect at least two failed cases to have recoverable actions and at least one independently scorable correct finish. This tests the information available in partial output, not how the model would respond to a different prompt.

## Exploratory diversity test after G, before running I

9. I • A group of documents can match the same concepts and still omit an important constraint. Keep the first original lead, then pick each further source by the marginal gain in coverage of the saved Jev concepts. Use G's normalized rows, maximizing the sum of per-concept best scores over the selected set with the original number of opens. Break ties by original column order. Expect a new answer-bearing document in at least one miss without displacing a citation in a pass. No rank or task exceptions. Apply G's evidence and uncertainty rules. Evaluate the locked 43 and report 65 separately.

## Exploratory composition after the single changes

10. J • Test I as a change to the set of sources only. Keep the original open order if the set is unchanged. For identical prefixes use the supported-field safeguard E, and when the original has no valid answer and a repeated failure trigger, use the legal D backup first. For changed prefixes give only the retrieval signal from I, since later model answers are unknown. Expect three distinct opportunities, of which at least two must be scorable substitutions on unchanged evidence. Never count multiple methods fixing the same task twice. Test overlap and sensitivity. No additional actions.
