# Per-concept memory subspaces

A recorded read in Group Travel Planning. Follow one price constraint from the journal to the prompt, then compare the lodging the actor selected with the request.

![One record belongs to three concepts](visuals/01_subspaces.png)

*Sources: Group 28 · pcms_memory.jsonl · First 12 evidence events, before Charlotte’s turn. Surfaces are schematic. Each dot represents one observed membership.*

![Jev keeps the strongest match](visuals/02_relevance.png)

*Sources: Group 28 · timeline.jsonl · Initial whole-request Jev responses and Selected concept evidence. Only links above 0.50 are drawn.*

![Seven records reach the actor](visuals/03_context.png)

*Sources: Group 28 · memory_reads.jsonl · Turn 6, indexed from zero. Token counts use the archived Qwen tokenizer and the final packed prompt.*

![Charlotte chooses a room](visuals/04_decision.png)

*Sources: Group 28 · pcms_memory.jsonl and result.json · Brooke’s day 1 and Charlotte’s day 3 lodging selections. The example shows a successful match, without attributing it to a single constraint.*

## Scope

Group Travel Planning, group 28, attempt 1, run `concept-subspaces-lab-benchmark-20261206-164249-36d442`. PCMS used Qwen3.6-27B, Jev and a 1,024-token memory budget. The sequence illustrates one recorded turn. It does not estimate benchmark accuracy or establish causality.

The diagrams follow the research-visuals skill from Google Gemini’s demolab repository. The interactive report embeds all four figures for offline use.
