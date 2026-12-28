# Progressive Web Search

## Continue on a new Windows laptop

Use the `websearch` branch. This handoff is for the frozen agent as of 28 December 2026. All three evaluation batches finished. Their 44 finals scored 7/11, 6/11 and 8/22. Earlier pilots also touched some tasks outside those batches. IDs 0–67 have all been attempted. **The next untouched batch is 68–89** (22 tasks, 173 questions). Each task starts with empty memory. A fresh clone has no knowledge of attempts made since this handoff.

### Prepare once

Use Windows x64, Git, Python 3.12 and uv. Pick a short local path. In PowerShell, run the following lines in order. Stop if a command fails. The index and dataset total about 3.82 GB. Allow at least 8 GB for the assembled files and retained download blocks, plus space for the runtime and traces.

```powershell
git clone --branch websearch https://github.com/Ishikawwwa/PCMS.git
Set-Location PCMS
uv sync --frozen --python 3.12 --extra dev
uv pip install --python .venv/Scripts/python.exe pydantic filelock packaging
.venv/Scripts/python.exe -X utf8 scripts/prepare_tokenizer.py
git -c core.autocrlf=false clone --no-checkout https://github.com/Komorebi660/MAGE.git external/MAGE
git -C external/MAGE -c core.autocrlf=false checkout --detach ace693139dc43e8bdb3076da4127483b41a5060f
uv pip install --python .venv/Scripts/python.exe --no-deps --target tmp/websearch/packages jdk4py==21.0.8.2 pyserini==1.2.0 pyjnius==1.9.0 faiss-cpu==1.16.1
.venv/Scripts/python.exe -X utf8 -m experiments.concept_subspaces.prepare_websearch
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Set `POLZA_API_KEY` privately in the local `.env`. Keep it out of Git. The Search runner does not need the Travel data or WebShopping catalog. If the download is interrupted, rerun `prepare_websearch` to continue.

### Verify without model calls

From the clone root, run the [70-source check](#restore-the-28-december-2026-configuration) below. Then load the verified search indexes and check the tokenizer. This step uses local memory and disk only.

```powershell
.venv/Scripts/python.exe -X utf8 -c "from experiments.concept_subspaces import run_websearch as w; from experiments.concept_subspaces.websearch_env import build_env, load_source; w.verify_tokenizer(w.ROOT); rows=w.cohort(w.dataset(),list(range(68,90))); env=build_env(load_source()); print(len(rows),'tasks,',sum(len(r['questions']) for r in rows),'questions,',env._faiss_index.ntotal,'documents')"
```

Expect 22 tasks, 173 questions and 100195 documents. The saved reference below supplies configuration only. Skip the copy if a genuine reference run already exists.

```powershell
$reference = 'concept-subspaces-lab-websearch-20261227-145812-unseen-02'
if (!(Test-Path "runs/$reference")) {
    New-Item -ItemType Directory -Path "runs/$reference" -Force | Out-Null
    Copy-Item configs/websearch-reference.json "runs/$reference/manifest.json"
}
```

### Start or resume the next paid batch

Run this only when ready to incur Polza charges. Use one machine at a time. If the service exits, repeat the same block from the repository root with the same run directory, reference and task IDs. Keep all existing checkpoints in place. If the service is still running, use **Resume** in the dashboard.

```powershell
$reference = 'concept-subspaces-lab-websearch-20261227-145812-unseen-02'
$ids = 68..89
.venv/Scripts/python.exe -X utf8 -u -m experiments.concept_subspaces.lab_server --port 8807 --websearch concept-subspaces-lab-websearch-unseen-04 --batch-from $reference --task-ids @ids
```

Open [the lab](http://127.0.0.1:8807/?run=concept-subspaces-lab-websearch-unseen-04). The frozen configuration uses four workers, 30 actions per question and a target of 14 correct finals. The [offline hypotheses](../../../reports/websearch-diagnosis-20261228/README.md) have no effect on the agent.

### Prior graphs and results

Old graphs are optional for the next batch. To view them, privately copy the following complete folders under `runs/` before creating the reference folder above. Keep their names unchanged. They contain model outputs and source text. Do not copy a live worker or publish these directories.

- `concept-subspaces-lab-websearch-20261227-084407-eligible-rival`
- `concept-subspaces-lab-websearch-20261227-145812-unseen-02`
- `concept-subspaces-lab-websearch-20261228-064035-unseen-03`

To inspect history without starting a worker, use `.venv/Scripts/python.exe -X utf8 -m experiments.concept_subspaces.lab_server --port 8807`.

## Inspect a task’s memory

In **Debugger**, choose a task and question, then step through actions. Select a passage to inspect its evidence and jump to **Subspaces**. The debugger distinguishes evidence available in the index from passages shown to the actor. To compare the replay to the saved events offline, install Node.js and run `.venv/Scripts/python.exe -B scripts/check_websearch_debug.py runs/<run-folder>`.

In Overview, select an active or completed task from an incremental Web Search run. Use **Subspaces** to browse the full saved index or select an earlier question checkpoint. Drag the map to pan. Use the zoom buttons or Ctrl with the mouse wheel. Click a concept, passage or journal record to follow its links. The directory searches names and aliases and can also list passages, records, decisions, notes and search hits. The journal can be ahead of the passage index during a write. The latest view labels this explicitly.

To check the dashboard projection against the Python index, run `python -B scripts/check_websearch_graph.py runs/<run-folder>` from the project root with Node.js available. This offline check verifies the checkpoint chain and compares the indexed concepts, passages, owners and aliases. The journal can contain additional concepts with no indexed passages.

## Restore the 28 December 2026 configuration

Start with the Python environment, tokenizer, MAGE checkout and local Polza credentials in the [lab setup](../../../reports/concept_subspaces/lab_console.md). The search-only path does not need Travel data. Complete [environment preparation](#reproduce-the-environment) below. Preserve the upstream Search environment bytes at MAGE commit `ace693139dc43e8bdb3076da4127483b41a5060f`. The loader checks that file and the index hashes.

The [configuration](../../../configs/websearch-reference.json) is from the completed 27 December batch on tasks 35–45. It preserves model and algorithm settings and the 70 source digests. The task-specific recovery log is omitted. To check a new checkout from the repository root without calling a model, run

```powershell
.venv/Scripts/python.exe -X utf8 -c "import hashlib, json, pathlib; p=pathlib.Path; ref=json.loads(p('configs/websearch-reference.json').read_text(encoding='utf-8')); sources=ref['source_sha256']; bad=[n for n,h in sources.items() if hashlib.sha256((p('experiments/concept_subspaces')/n).read_bytes()).hexdigest()!=h]; print(len(sources), 'sources checked. Mismatches', bad); raise SystemExit(bool(bad))"
```

The [next batch instructions](#start-or-resume-the-next-paid-batch) use that reference. Tasks 46–67 were already completed on 28 December.

The actor uses an independent first search, checks the first eligible alternative during review and has 30 actions per question. Four workers share the queue. Each task has its own persistent index with a 1,024-token read budget. The driver checks for prior attempts on disk. A clean checkout cannot detect attempts on another machine. The 22-task target is 14 correct finals. The 7/11 target and retention checks in earlier development reports describe separate trials.

## Earlier development runs

The 20 December 2026 run tests whether the existing PCMS reader can bring
source passages forward as a research question becomes more specific. It uses
all 221 tasks once. Each task has a fresh journal and one worker. Questions
within that task run in order. See the [walkthrough](pcms-implementation-overview.html#websearch).

## Candidate check trial · 21 December 2026

**Hypothesis.** Five of the nine missed finals on the matched development
cohort used one document. PCMS can confirm a statement about a candidate
without confirming the candidate's identity. Relabel recalled facts for the
final actor and require a search on a distinguishing clue followed by a fresh
document inspection. Inspect the query, result IDs, document opened and
reported fit in the Search action events. Both moves consume normal steps.

**Expected results.** On the same eleven tasks (85 questions) as the run
ending in 20261220-1627-menu, require at least 5/11 official finals, retain
both previous passes and keep total task charges under 1.2 × ₽280.39023713.
Include retries and memory calls. Exclude setup from both sides. Treat
unpriced calls as unknown and incomplete coverage as inconclusive. Also
compare one-document misses and report exact matches separately. A pass here
requires follow-up on unseen data.

Launch with the lab server's `--candidate-check --task-ids` followed by the
selected IDs. On recovery use the same `--websearch` run ID. The manifest
restores the protocol and cohort. The selection is never sent to the actor.

## Frozen finals · 21 December 2026

**Hypothesis.** The previous actor called all seven misses supported and
repeated 45 searches. Keeping the original disputed clue linked to its
candidate until a newly opened source supplies a quote, and redirecting
repeated queries, should reduce premature submissions. Inspect ledger,
redirect and fallback in the action trace. Quote validity alone cannot
establish that a source resolves the clue.

**Expected results.** Require at least 6/11 successes, retain all four
control passes, execute no duplicate searches, and spend less than 110%
of the ₽40.27176676 recorded for final actor calls plus query embeddings.
Exclude setup from both sides. Unpriced calls leave the cost test open.
Report last-step fallbacks separately. This sample measures development
performance on the fixed contexts and cannot demonstrate generalization.

Use the lab server with a fresh `--websearch` run name and
`--replay-from concept-subspaces-lab-websearch-20261221-1158-candidate-check`.
The runner reconstructs each original final offline and then runs one
live question per task from the saved packed context. It records the
original turn and input digest and stores each live final as local turn
zero. Resume with the same run name. Compare final turns only.

The following command rechecks both answers with the released scorer,
matches the original last turn to replay turn zero and verifies the packed
context in every actor prompt. It reports thresholds after all pairs finish.

```powershell
.venv/Scripts/python.exe -m experiments.concept_subspaces.compare_websearch runs/concept-subspaces-lab-websearch-20261221-1158-candidate-check runs/concept-subspaces-lab-websearch-20261221-1331-frozen-finals
```

## Competing candidates · 21 December 2026

**Hypothesis**. The previous actor could keep verifying one mistaken subject without finding a rival. Three independent starting prompts, followed by candidate-specific Jev ranking and a separate extraction step, should improve discovery and answer selection. Inspect the first six prompts for separation, record the origin of the selected subject and check that the cited passage supplies the requested fact.

**Expected results**. Replay all 11 frozen finals from the control ending in `1158-candidate-check` with `--replay-from` and `--competing`. Retain the four correct finals and recover at least four of the seven misses. Target 8/11 or better within 30 steps each and ₽50 for actor, search embeddings and Jev combined, excluding preflight. Unknown charges make the cost test inconclusive. Report duplicates separately. Stretch goal 11/11 for ₽40. This is a development cohort.

## Historical evidence · 21 December 2026

**Hypothesis**. The initial context dropped useful earlier decisions and passages. Replaying only the finals with the original candidate-check actor and a searchable archive should restore some missing evidence. Track which earlier passages enter the next prompt and which the actor cites. Earlier answers, action notes and snippets are leads only.

**Expected results**. Use `--historical --replay-from concept-subspaces-lab-websearch-20261221-1158-candidate-check`. Require 6/11 or better, retaining all four passes and gaining at least two of seven misses. Keep the 1,024-token initial context, model, route, seed, scorer and 30-action limit. Account for extra history tokens, embedding and Jev costs within a target below ₽50 excluding setup. Unknown charges prevent confirming a below-budget result. Report paired development results only.

## Progress-aware recall · 21 December 2026

**Hypothesis**. Three actors kept recalling during required inspection. Restrict those menus to the pending documents. After an explicit read with zero new records, suspend recall until another action succeeds. Inspect the next action and the count of new records in each retrieval trace.

**Expected results**. Run `--progress-from concept-subspaces-lab-websearch-20261221-1511-history` on all 11 frozen finals, validating both input and archive hashes. Target at least 7/11, retain all five successes, recover at least two misses and allow at most one final to reach step 30. Target at most ₽40 including actor, Jev and embeddings, excluding preflight. Unknown charges prevent confirming cost compliance. Compare the completed historical run to the new run using `compare_websearch`.

## Contradiction review · 21 December 2026

**Hypothesis**. The actor can accept an answer while acknowledging it violates a required condition. Check each proposed submission in a separate Qwen call. Validate the requirement and opposing quotation, then inspect whether the next action investigates a different lead or supplies new evidence resolving the conflict. Keep unknowns distinct from contradictions.

**Expected results**. Use `--contradiction-review --progress-from concept-subspaces-lab-websearch-20261221-1535-progress`. Replay all 11 frozen finals. Target at least 7/11, retaining five passes and recovering at least two misses. Keep 30 actions and at most one final reaching step 30. Include review calls, Jev and embeddings in the secondary ₽40 target, excluding setup. Report invalid reviews, unresolved blocks and unknown charges separately.

## Reproduce the environment

From the project root on Windows, use the project environment, the MAGE checkout
under `external/MAGE`, the verified project tokenizer and the existing Polza
configuration. The runner reads the model, routing, temperature and seed from
`configs/travel.yaml`. The search environment uses the Pyserini distribution
for its Anserini JAR only. With NumPy, requests and packaging installed in
the project environment, these commands prepare a separate search runtime.

```powershell
uv pip install --python .venv/Scripts/python.exe --no-deps --target tmp/websearch/packages jdk4py==21.0.8.2 pyserini==1.2.0 pyjnius==1.9.0 faiss-cpu==1.16.1
.venv/Scripts/python.exe -m experiments.concept_subspaces.prepare_websearch
```

The downloader resumes partial blocks and verifies the files listed in
`configs/websearch-index.json`. Allow space for both blocks and assembled
indexes, plus the run traces. The worker verifies checksums again before
loading the dense index. Query embeddings come from Polza. A retrieval
preflight runs before any task is released.

## Run and recover

Use the dashboard controls while the process is alive. For the frozen Web Search batch use the [full batch command](#start-or-resume-the-next-paid-batch). The following example only applies to the original 20 December menu run. It incurs real API charges.

```powershell
.venv/Scripts/python.exe -X utf8 -u -m experiments.concept_subspaces.lab_server --port 8766 --websearch concept-subspaces-lab-websearch-20261220-1627-menu
```

The runner checks the frozen manifest, rechecks previous scores from stored
answers, and skips completed questions. A saved pending action runs before
another model decision. An interrupted provider call may still be billed.

A chat or embedding content refusal holds only that task. The scheduler
verifies each hold against its checkpoint when restarting. Held questions
remain pending and the final report stays partial until they are resolved.
An account denial stops the run. The trace stores the refusal category
without copying potentially private provider response bodies.

## Interpret scores

The original run ending in `1516` stopped after 42 scored questions. It had
625 rejected actions out of 966, 28 unanswered questions and eight correct.
Recorded actor charges on these questions were ₽274.95 with one unpriced call.
The action menu retry targets a rejection rate under 10%, fewer unanswered
questions, more correct answers and lower actor cost on those same questions.
Use the following read-only comparison. It joins task and question IDs, keeps
unfinished questions out of the denominator and separates additional questions
on previously attempted tasks from those on new tasks.

```powershell
.venv/Scripts/python.exe -m experiments.concept_subspaces.compare_websearch runs/concept-subspaces-lab-websearch-20261220-1516 runs/concept-subspaces-lab-websearch-20261220-1627-menu
```

Compare against [MAGE Table 3](https://aclanthology.org/2026.emnlp-main.828.pdf#page=8).
The predeclared targets are at least 126 correct last questions, 623 correct
questions overall and fewer than 1.727 million recorded tokens per task.
The published baseline comes from a separate evaluation. Serving, actor
design and accounting can differ. The run cannot isolate the effect of memory.

Keep all released cases in the primary score. For the separate evidence review,
shuffle the contents of the final `review.json` packets and assign anonymous IDs.
Reviewers should record supported, contradicted or insufficient evidence before
seeing the references, official scores or system identities. Report disagreement
and normalized exact matches separately. A verified quotation alone does not
establish that the answer follows from it.
