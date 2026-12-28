"use strict";

const assert = require("node:assert/strict");
const {test} = require("node:test");
const {estimateFinish, summarizeUsage, trackSearchRetries, retryClock} = require("./lab.js");
const {outcomeData, matrixCell, matchesCase, indexScores, searchActivity} = require("./lab.js");
const {matchedFinals, replayLabel, searchGold} = require("./lab.js");
const {applySearchRecovery, finalTargetStatus, entityScreenStatus, linkedFieldStatus, pilotGate} = require("./lab.js");
const {webSearchDebug,debugYears,supportsDebugger} = require("./lab.js");

test("Debugger requires saved Web Search subspace checkpoints", () => {
  const online_protocol="online-persistent-subspaces-v2";
  assert.equal(supportsDebugger({kind:"websearch",online_protocol}),true);
  assert.equal(supportsDebugger({kind:"websearch"}),false);
  assert.equal(supportsDebugger({kind:"travel",online_protocol}),false);
});

test("Debugger isolates the pre-question snapshot, discovery, prompt, and later tool hits", () => {
  const turn=1,delivered_ids=["b"];
  const entry=(id)=>({kind:"source",docid:id,text:"Document "+id});
  const delta=(turn,entries)=>({session:{turn,entries},memberships:{}});
  const deltas=[delta(0,{a:entry("a"),b:entry("b")}),delta(1,{c:entry("c")}),delta(2,{d:entry("d")})];
  const events=[
    {title:"Search question started",data:{turn,query:"Question two"}},
    {title:"PCMS indexed intersections",data:{turn,discovery:{a:0,b:0.87},selected:["a","b"],
      groups:[{verified:{intersection:["owner"]},passage_intersection:["a"]}]}},
    {title:"Packed actor context",data:{turn,initial_ids:["a","b"],delivered_ids,tokens:22}},
    {title:"Historical evidence retrieved",data:{turn,step:2,hits:{a:{}}}},
    {title:"Historical evidence retrieved",data:{turn:2,step:2,hits:{d:{}}}},
    {title:"Question scored",data:{turn,steps:2,answer:"Submitted",passed:false}},
  ];
  const actions=[{data:{turn:0,step:1}},{data:{turn,step:2,decision:{action:"recall"}}}];
  const d=webSearchDebug({turn,deltas,events,actions});
  assert.deepEqual([...d.prior.entries.keys()],["a","b"]);
  assert.equal(d.delta,deltas[1]);
  assert.deepEqual(d.ranked,[{id:"b",score:0.87},{id:"a",score:0}]);
  assert.deepEqual([...d.owners],["owner"]);
  assert.deepEqual([...d.shared],["a"]);
  assert.deepEqual(d.packed,["b"]);
  assert.deepEqual(d.omitted,["a"]);
  assert.deepEqual([...d.hitsById],[["a",[2]]]);
  assert.equal(d.answer,"Submitted");
});

test("Debugger resolves repeated action IDs, separates retries and links consecutive rejected searches",()=>{
  const action=(step,argument,ok=false)=>({turn:0,step,decision:{action:"search",argument},
    observation:ok?[]:{error:"Query already ran"}});
  const actions=[action(1,"A  B",true),action(2,"a b"),action(2,"A B"),action(3,"a b"),
    action(4,"A B C",true),action(5,"a b")];
  const data=webSearchDebug({turn:0,actions});
  assert.deepEqual(data.steps.map(s=>s.step),[1,2,3,4,5]);
  assert.deepEqual(data.loop,{original:1,start:2,end:3,count:2});
});

test("Requirement scores stay within the initial read even without a turn on the Jev event",()=>{
  const start=turn=>({title:"Search question started",data:{turn}});
  const score=noul=>({title:"Jev relevance response",data:{
    concept:JSON.stringify({owner:"A",requirement:"check"}),result:{answers:{p:{noul}}}}});
  const events=[start(0),score(1),start(1),score(0),{title:"Packed actor context",data:{turn:1}},
    score(0.7),start(2),score(0.5)];
  const data=webSearchDebug({turn:1,events});
  assert.deepEqual([...data.checks.get("p").values()],[{owner:"A",requirement:"check",score:0}]);
});

test("A suggested year check requires two returned documents and an explicit same-year constraint",()=>{
  const query="Which school opened in the same year the museum opened?";
  const prior={entries:new Map([
    ["a",{docid:1,text:"--- School opened in 2024 ---\nThe school opened in 1990."}],
    ["b",{docid:1,text:"The museum opened in 2001."}],
    ["c",{docid:2,text:"The museum opened in 1998."}],
  ])};
  const data={query,prior,discovery:{},hitsById:new Map([["a",[1]],["b",[2]],["c",[3]]])};
  assert.deepEqual(debugYears(data,2),[]);
  assert.deepEqual(debugYears({...data,query:"When did the school and museum open?"},3),[]);
  assert.deepEqual(debugYears(data,3).map(f=>f.year),["1990","1998"]);
});

test("A separately gated fresh cohort has no inline pilot and tracks retention", () => {
  const manifest = {rival_followup:true, preview_intersection:true, linked_fields:true, fresh_linked:true,
    matrix_gate:"matched", task_ids:[1,2,3], retain_passes:[1], target_passes:2};
  const run = {manifest, search:{taskRows:[]}};
  assert.equal(pilotGate(manifest), null);
  assert.equal(pilotGate({...manifest, first_wave:[1], followup_unlocked:false}), null);
  assert.match(linkedFieldStatus(run), /3 pending/);
  run.search.taskRows = manifest.task_ids.map(id => ({id, count:2, scores:[true, id !== 1]}));
  assert.match(linkedFieldStatus(run), /2\/3 correct .*Target missed .*Lost 1/);
  run.search.taskRows[0].scores[1] = true;
  run.search.taskRows[1].scores[1] = false;
  assert.match(linkedFieldStatus(run), /2\/3 correct .*1\/1 retained .*Target met/);
});

test("Decision replay without a pilot plan or retention list shows reused and new actions", () => {
  const manifest = {rival_followup:true, preview_intersection:true, linked_fields:true,
    task_ids:[1], replay_from:"base", prefix_steps:7};
  const run = {manifest, search:{actions:10}};
  assert.equal(pilotGate(manifest), null);
  assert.equal(replayLabel(run), "Preview intersection");
  assert.equal(linkedFieldStatus(run), "Decision replay · 7 saved actions · 3 new actions");
});

test("A + B gates on a verified final, keeps the pilot once and excludes pending cases", () => {
  const m = {rival_followup:true, fresh_linked:true, first_wave:[7], planned_ids:[7,8,9],
    task_ids:[7], retain_passes:[8], target_passes:2, followup_unlocked:false};
  const pilot = {id:7, count:2, scores:[1]};
  const run = {manifest:m, search:{taskRows:[pilot]}};
  assert.deepEqual(pilotGate(m), {id:7, left:2, unlocked:false});
  assert.match(linkedFieldStatus(run), /Awaiting final answer .*2 tasks locked/);
  pilot.scores.push(0);
  assert.match(linkedFieldStatus(run), /Final missed .*No follow-up .*2 tasks locked/);
  pilot.scores[1] = 1;
  assert.match(linkedFieldStatus(run), /Verifying saved result .*2 tasks locked/);
  m.followup_unlocked = true;
  m.task_ids = m.planned_ids;
  assert.match(linkedFieldStatus(run), /1\/3 correct .*0\/1 retained .*2 pending/);
});

test("Fresh waves keep intermediate successes out of recovered and retained finals", () => {
  const run = {manifest:{search_stability:true,fresh_linked:true,linked_fields:true,
    task_ids:[1,2,3,4],target_passes:3,first_wave:[1,2],retain_passes:[3]},
    search:{taskRows:[{id:1,count:2,scores:[true]},{id:2,count:1,scores:[true]}]}};
  assert.match(linkedFieldStatus(run), /1\/1 scored finals correct .*1\/2 scored, 1 recovered .*0\/1 retained .*3 pending/);
  run.search.taskRows.push({id:3,count:2,scores:[true,false]},{id:4,count:1,scores:[true]});
  run.search.taskRows[0].scores.push(true);
  assert.match(linkedFieldStatus(run), /3\/4 scored finals correct .*2 recovered .*0\/1 retained .*Accuracy target met .*Lost 3/);
});

test("Unread-source screen counts only the matched finals without empty retention", () => {
  const run = {manifest:{constraint_leads:true, task_ids:[1,2], target_passes:2, retain_passes:[]},
    search:{taskRows:[{id:1,scores:[true]},{id:2,scores:[]}]}};
  assert.equal(linkedFieldStatus(run), "1/2 correct · Target 2 · 1 pending");
  run.search.taskRows[1].scores = [false];
  assert.match(linkedFieldStatus(run), /Target missed/);
});

test("Fresh linked fields scores only finals and tracks retention separately", () => {
  const run = {manifest:{fresh_linked:true,linked_fields:true,task_ids:[1,2],retain_passes:[1],
    target_passes:1},search:{taskRows:[{id:1,count:3,scores:[1]},{id:2,count:2,scores:[0,1]}]}};
  assert.match(linkedFieldStatus(run), /1\/2 correct .*0\/1 retained .*1 pending/);
  run.search.taskRows[0].scores.push(1,0);
  assert.match(linkedFieldStatus(run), /1\/2 correct .*0\/1 retained .*Target met .*Lost 1/);
});

test("Linked field finals require retention even if accuracy meets its target", () => {
  const run = {manifest:{linked_fields:true, supported_constraints:true, task_ids:[1,2,3],
    retain_passes:[1], target_passes:2}, search:{taskRows:[{id:2,scores:[1]}]}};
  assert.equal(replayLabel(run), "Linked fields");
  assert.match(linkedFieldStatus(run), /1\/3 correct .*0\/1 retained .*2 pending/);
  run.search.taskRows.push({id:1,scores:[0]}, {id:3,scores:[1]});
  assert.match(linkedFieldStatus(run), /Target missed .*Lost 1/);
  run.search.taskRows[1].scores = [1];
  assert.match(linkedFieldStatus(run), /Target met/);
});

test("Supported constraints uses its own label and keeps the pair screen gate", () => {
  const manifest = {supported_constraints:true,constraint_pairs:true,corroborated_answers:true,
    screen_ids:[0,1,2,3,4,5,6],required_recoveries:[1,3],recovery_minimum:3,retention_ids:[7,8,9,10]};
  const taskRows = manifest.screen_ids.map(id=>({id,scores:[Number(id<3)]}));
  const run = {manifest,search:{taskRows}};
  assert.equal(replayLabel(run), "Supported constraints");
  assert.match(entityScreenStatus(run), /3 missed .*retention skipped/);
  taskRows[3].scores = [1];
  assert.match(entityScreenStatus(run), /Verifying scores/);
});

test("Pair recovery requires both prior wins as well as a third answer", () => {
  const manifest = {constraint_pairs:true,corroborated_answers:true,screen_ids:[0,1,2,3,4,5,6],
    required_recoveries:[1,3],recovery_minimum:3,retention_ids:[7,8,9,10]};
  const taskRows = [0,1,2].map(id=>({id,scores:[1]}));
  const run = {manifest,search:{taskRows}};
  assert.equal(replayLabel(run), "Constraint pairs");
  assert.match(entityScreenStatus(run), /1 passed · 3 pending .*Need 3 including 1 and 3/);
  taskRows.push(...[3,4,5,6].map(id=>({id,scores:[0]})));
  assert.match(entityScreenStatus(run), /3 missed .*retention skipped/);
  taskRows[3].scores = [1];
  assert.match(entityScreenStatus(run), /Verifying scores/);
  manifest.retention_unlocked = true;
  assert.match(entityScreenStatus(run), /4\/7 recovered .*0\/4 retained/);
});

test("Two-source comparison is separate from the independent control", () => {
  const manifest = {independent_answers:true, corroborated_answers:true, evidence_challenge:true};
  assert.equal(replayLabel({manifest}), "Two-source comparison");
});

test("Independent discovery reports retention only once unlocked", () => {
  const manifest = {screen_ids:[0,1,2,3,4,5,6],retention_ids:[7,8,9,10],recovery_minimum:3};
  const taskRows = [0,1,2,3,4,5,6].map(id=>({id,scores:[Number(id<2)]}));
  const run = {manifest,search:{taskRows}};
  assert.match(entityScreenStatus(run),/2\/7 recovered .*retention skipped/);
  taskRows[2].scores = [1];
  assert.match(entityScreenStatus(run),/Verifying scores/);
  manifest.retention_unlocked = true;
  taskRows.push({id:9,scores:[1]},{id:10,scores:[0]});
  assert.match(entityScreenStatus(run),/3\/7 recovered .*1\/4 retained .*2 retention checks left/);
});

test("Final target uses the full cohort, never intermediate questions or unscored tasks", () => {
  const run = {id:"trial",manifest:{kind:"websearch",total_tasks:11},
    search:{tasks:4,success:3,questions:70,correct:38,blocked:[{id:2}]}};
  const goal = {run:"trial",total:11,minimum:7};
  assert.equal(finalTargetStatus(run,{...goal,run:"another"}),null);
  assert.equal(finalTargetStatus(run,{...goal,total:10}),null);
  assert.match(finalTargetStatus(run,goal),/7\/11 · 3 correct · 4 more needed · 7 unscored/);
  run.search.tasks=8;
  assert.match(finalTargetStatus(run,goal),/At most 6 correct possible/);
  run.search.success=7;
  assert.match(finalTargetStatus(run,goal),/Threshold reached · 3 unscored/);
  run.search.tasks=11;
  assert.match(finalTargetStatus(run,goal),/Target met/);
});

test("Held search recovery counts newly scored answers and usage exactly once", () => {
  const hold = {id:7,turn:1,step:5,remaining:2,checkpoint_sha256:"step",journal_sha256:"journal"};
  const run = {id:"test",manifest:{kind:"websearch"},search:{workers:[{id:3,count:4}],
    taskRows:[{id:7,count:3,scores:[1]}],blocked:[hold],questions:4,correct:2,tasks:1,known_rub:5}};
  const packet = {run:"test",hold,row:{id:7,count:3,scores:[1,0]},worker:{id:7,count:3},
    results:[{turn:0,passed:true},{turn:1,passed:false}],delta:{questions:1,tasks:0,known_rub:0.5}};
  assert.equal(applySearchRecovery(run,{...packet,hold:{...hold,journal_sha256:"changed"}}),false);
  assert.equal(applySearchRecovery(run,{...packet,row:{...packet.row,scores:[0,0]}}),false);
  assert.equal(applySearchRecovery(run,packet),true);
  assert.equal(applySearchRecovery(run,packet),false);
  assert.equal(run.search.questions,5);
  assert.equal(run.search.tasks,1);
  assert.equal(run.search.known_rub,5.5);
  assert.deepEqual(run.search.workers.map(w=>w.id),[3,7]);
  assert.equal(run.search.blocked.length,0);
  const row=outcomeData(run).rows.find(r=>r.id===7);
  assert.equal(row.final,null);
  assert.equal(row.active,true);
  assert.equal(matrixCell(row,1),"incorrect");
});

test("Recovered workers restore the overview while preserving other provider blocks", () => {
  const hold={id:1,turn:0,step:5,remaining:2,checkpoint_sha256:"step"};
  const other={...hold,id:2};
  const run={id:"test",status:"blocked",managed:true,
    manifest:{kind:"websearch",status:"blocked",workers:1,total_tasks:2,total_questions:4},
    search:{phase:"blocked",workers:[],taskRows:[],blocked:[hold,other],questions:0,tasks:0,elapsed:100}};
  const packet={run:"test",hold,row:{id:1,count:2,scores:[1]},worker:{id:1,turn:1,count:2,operation:"Retrying transient Polza failure"},
    results:[{turn:0,passed:true}],delta:{questions:1,tasks:0}};
  assert.equal(applySearchRecovery(run,{...packet,hold:{...hold,step:6}}),false);
  assert.equal(run.status,"blocked");
  assert.equal(run.search.phase,"blocked");
  assert.equal(applySearchRecovery(run,packet),true);
  assert.equal(run.status,"running");
  assert.equal(run.search.phase,"Evaluating");
  assert.equal(run.managed,false);
  assert.equal(run.manifest.status,"blocked");
  assert.deepEqual(run.search.blocked,[other]);
  assert.equal(estimateFinish(run,[]),null);
  packet.worker.operation="Reading PCMS";
  assert.equal(estimateFinish(run,[]).remaining,100000);
});

test("A completed continuation contributes a single final only until the main report catches up", () => {
  const hold = {id:2,turn:0,step:4,remaining:2,checkpoint_sha256:"step"};
  const run = {id:"test",status:"blocked",manifest:{kind:"websearch",total_tasks:1},search:{workers:[],taskRows:[],blocked:[hold],
    questions:0,correct:0,tasks:0,success:0,known_rub:5}};
  const packet = {run:"test",hold,row:{id:2,count:2,scores:[0,1]},worker:null,
    results:[{turn:0,passed:false},{turn:1,passed:true}],delta:{questions:2,correct:1,tasks:1,success:1,known_rub:0.25}};
  assert.equal(applySearchRecovery(run,packet),true);
  assert.equal(run.status,"finalizing");
  assert.equal(outcomeData(run).rows[0].final,true);
  assert.equal(run.search.success,1);
  assert.equal(run.search.known_rub,5.25);
  delete run.search.recoveries;
  assert.equal(applySearchRecovery(run,packet),false);
  assert.equal(run.search.tasks,1);
  assert.equal(run.search.questions,2);
  assert.equal(run.search.known_rub,5.25);
});

test("Web Search gold uses the selected dataset task and the original question", () => {
  const manifest = {kind:"websearch",dataset_sha256:"ds",search_env_sha256:"env"};
  const key = {...manifest,answers:{0:["First","Lumière","Lumière"],12:["Other"]}};
  const task = {id:0,count:3};
  assert.deepEqual(searchGold(manifest,task,0,key),{answer:"First",sameAsFinal:false});
  assert.deepEqual(searchGold(manifest,task,1,key),{answer:"Lumière",sameAsFinal:true});
  assert.deepEqual(searchGold(manifest,task,2,key),{answer:"Lumière",sameAsFinal:false});
  assert.equal(searchGold(manifest,{id:12,count:1},0,key).answer,"Other");
  const replay = {...manifest,replay_from:"old"};
  assert.equal(searchGold(replay,{id:0,count:1,originalFinal:3},0,key).answer,"Lumière");
  assert.equal(searchGold(replay,{id:0,count:1},0,key).answer,"Lumière");
  assert.equal(searchGold(replay,{id:0,count:1,originalFinal:4},0,key),null);
  for (const turn of [-1,3,1.5]) assert.equal(searchGold(manifest,task,turn,key),null);
  for (const invalid of [null,{}, {...key,dataset_sha256:"other"}, {...key,search_env_sha256:"other"}]) {
    assert.equal(searchGold(manifest,task,0,invalid),null);
  }
  assert.equal(searchGold(manifest,{id:0,count:1},0,key),null);
  assert.equal(searchGold(manifest,{id:1,count:3},0,key),null);
  assert.equal(searchGold({...manifest,kind:"webshop"},task,0,key),null);
});

test("final previews work before a task starts and stay out of scoring", () => {
  const manifest = {kind:"websearch",dataset_sha256:"ds",search_env_sha256:"env",task_ids:[5,9]};
  const key = {dataset_sha256:"ds",search_env_sha256:"env",
    answers:{5:["A","B"],9:["C","D","E"],11:["F"]},
    final_questions:{5:"Final A?",9:"Final B?",11:"Unrelated?"}};
  const run = {manifest,search:{taskRows:[{id:5,count:2,scores:[0]}],workers:[{id:5,count:2}]}};
  const original = JSON.stringify(run);
  const {rows} = outcomeData(run,null,key);
  assert.deepEqual(rows.map(r=>r.id),[5,9]);
  assert.equal(searchGold(manifest,rows[0],0,key).finalQuestion,undefined);
  assert.equal(searchGold(manifest,rows[0],1,key).finalQuestion,"Final A?");
  assert.equal(searchGold(manifest,rows[1],2,key).finalQuestion,"Final B?");
  assert.equal(matrixCell(rows[1],2),"pending");
  assert.equal(rows[1].final,null);
  assert.equal(matchesCase(rows[1],"miss"),false);
  assert.equal(JSON.stringify(run),original);
  assert.equal(outcomeData(run,null,{...key,dataset_sha256:"old"}).rows.length,1);
  const replay = {...manifest,task_ids:[9],replay_from:"prior"};
  const [row] = outcomeData({manifest:replay},null,key).rows;
  assert.equal(row.count,1);
  assert.equal(row.originalFinal,3);
  assert.equal(searchGold(replay,row,0,key).finalQuestion,"Final B?");
  const full = {...manifest,task_ids:undefined,total_tasks:3};
  assert.equal(outcomeData({manifest:full},null,key).rows.length,3);
  assert.equal(outcomeData({manifest:{...full,total_tasks:2}},null,key).rows.length,0);
});

test("paired semantic projections have distinct result columns", () => {
  const label = fields => replayLabel({manifest:{semantic:true,...fields}});
  assert.equal(label({}), "Jev semantic discovery");
  assert.equal(label({matrix:true}), "A + B · Candidate checks");
  assert.equal(label({matrix:true,evidence_challenge:true}), "Evidence challenge");
  assert.equal(label({matrix:true,evidence_challenge:true,independent_answers:true}), "D + E + F · Independent answers");
  assert.equal(label({matrix:true,evidence_challenge:true,independent_answers:true,entity_discovery:true}), "H1 + H2 + H4 · Entity discovery");
  assert.equal(label({matrix:true,entity_discovery:true,role_interpretations:true}), "Competing source roles");
  assert.equal(label({matrix:true,entity_discovery:true,adaptive_intersections:true}), "A + B + C · Adaptive intersections");
  assert.equal(label({adaptive_intersections:true,independent_entities:true}), "Independent entity discovery");
  assert.equal(label({persistent_subspaces:true}), "Persistent subspaces");
  assert.equal(label({persistent_subspaces:true,constraint_retrieval:true}), "Independent Jev rankings");
  assert.equal(label({overlap:true}), "Overlapping subspaces");
  assert.equal(label({overlap:true,memberships_first:true}), "Memberships first");
  assert.equal(label({overlap:true,memberships_first:true,entity_subspaces:true}), "Request entities");
  assert.equal(label({linked_recall:true}), "Linked recall");
  assert.equal(label({concept_sets:true}), "Concept sets");
  assert.equal(label({concept_sets:true,relational_sets:true}), "Relational intersections");
});

test("owner joins appear at the verified step and reset between requests", () => {
  const {memorySnapshot} = require("./memory.js");
  const events = [
    {title:"Frozen final context",data:{snapshot_sha256:"first"}},
    {title:"PCMS indexed intersections",data:{delivered:[{owner:"P",ids:["a","b"]}]}},
    {title:"Frozen final context",data:{snapshot_sha256:"next"}},
  ];
  assert.equal(memorySnapshot(events,1).read.indexed,undefined);
  assert.deepEqual(memorySnapshot(events,2).read.indexed.delivered[0].ids,["a","b"]);
  assert.equal(memorySnapshot(events,3).read.indexed,undefined);
});

test("overlap appears only on the matching step and resets at the next snapshot", () => {
  const {memorySnapshot} = require("./memory.js");
  const events = [
    {title:"Frozen final context",data:{snapshot_sha256:"first"}},
    {title:"PCMS overlapping subspaces",data:{view:{spaces:{iris:["a","b"]}}}},
    {title:"Frozen final context",data:{snapshot_sha256:"next"}},
  ];
  assert.equal(memorySnapshot(events,1).read.projection,undefined);
  assert.deepEqual(memorySnapshot(events,2).read.projection.view.spaces.iris,["a","b"]);
  assert.equal(memorySnapshot(events,3).read.projection,undefined);
});

test("entity targets are visible before retrieval and stay inside their request", () => {
  const {memorySnapshot} = require("./memory.js");
  const events = [
    {title:"Frozen final context",data:{snapshot_sha256:"first"}},
    {title:"Request entity subspaces",data:{entities:{E1:{wanted:["color"]}}}},
    {title:"PCMS overlapping subspaces",data:{view:{spaces:{E1:["a"]}}}},
    {title:"Frozen final context",data:{snapshot_sha256:"second"}},
  ];
  assert.equal(memorySnapshot(events,1).read.requestEntities,undefined);
  assert.deepEqual(memorySnapshot(events,2).read.requestEntities.entities.E1.wanted,["color"]);
  assert.deepEqual(memorySnapshot(events,3).read.projection.view.spaces.E1,["a"]);
  assert.equal(memorySnapshot(events,4).read.requestEntities,undefined);
});

test("relational memory keeps the original projection available for replay", () => {
  const {memorySnapshot} = require("./memory.js");
  const rows = [
    {title:"Frozen final context",data:{snapshot_sha256:"hash"}},
    {title:"PCMS concept set operations",data:{context:"before"}},
    {title:"PCMS relational intersections",data:{context:"after"}},
  ];
  assert.equal(memorySnapshot(rows,2).read.projection.context,"before");
  assert.equal(memorySnapshot(rows,3).read.projection.direct,"before");
  assert.equal(memorySnapshot(rows,3).read.projection.context,"after");
});

test("set projection only appears from the binding step in the same frozen question", () => {
  const {memorySnapshot} = require("./memory.js");
  const frozen = {title:"Frozen final context",data:{snapshot_sha256:"hash", context:"prior"}};
  const event = {title:"PCMS concept set operations",data:{context:"linked"}};
  const events = [frozen,event,{title:"Historical evidence retrieved",data:{}},frozen];
  assert.equal(memorySnapshot(events,1).read.projection, undefined);
  assert.equal(memorySnapshot(events,3).read.projection.context, "linked");
  assert.equal(memorySnapshot(events,3).read.context, "prior");
  assert.equal(memorySnapshot(events,4).read.projection, undefined);
});

test("frozen final maps local turn zero to the original last turn", () => {
  const {memorySnapshot} = require("./memory.js");
  const data = {source_turn:5, context:"source", snapshot_sha256:"hash"};
  const events = [{title:"Frozen final context",data},{title:"Question scored",data:{turn:0}}];
  assert.equal(memorySnapshot(events,0).read,null);
  assert.equal(memorySnapshot(events,2).readTurn,5);
  assert.equal(memorySnapshot(events,2).read.context,"source");
  events.push({title:"Candidate comparison",data:{selected:"subject"}});
  assert.equal(memorySnapshot(events,2).comparison,null);
  assert.equal(memorySnapshot(events,3).comparison.selected,"subject");
  events.push({title:"Historical evidence retrieved",data:{step:4,hits:{}}});
  events.push({title:"Recall progress",data:{step:4,stalled:true,new:[],returned:2}});
  assert.equal(memorySnapshot(events,5).recall.progress.stalled,true);
  assert.equal(memorySnapshot(events,4).recall.progress,undefined);
  const baseline = {manifest:{},search:{taskRows:[{id:7,count:6,scores:[0,0,0,0,0,1]}]}};
  const trial = {manifest:{task_ids:[7]},search:{taskRows:[{id:7,count:1,scores:[1]}]}};
  assert.deepEqual(matchedFinals(trial,baseline).previous,[7]);
});

test("paired finals ignore unfinished rows and unrelated baseline tasks", () => {
  const row = (id,...scores) => ({id, scores, count:2});
  const baseline = {manifest:{model:"same"},search:{taskRows:[row(4,1,1),row(8,0,1),row(9,0,0),row(2,1,1)]}};
  const trial = {manifest:{model:"same",task_ids:[8,9,2]},search:{taskRows:[row(2,1),row(9,0,1),row(8,1,0)]}};
  assert.deepEqual(matchedFinals(trial,baseline), {
    paired:[8,9], passes:[8,2], previous:[8], wins:[9], gained:[9], lost:[8]
  });
  trial.manifest.model = "different";
  assert.equal(matchedFinals(trial,baseline),null);
});

test("case matrix separates pending, non-existent, blocked and scored questions", () => {
  const {rows} = outcomeData({manifest:{kind:"websearch"},search:{
    taskRows:[{id:2,count:3,scores:[0]}, {id:0,count:2,scores:[0,1],strict:[0,0]}],
    blocked:[{id:2,turn:1}], workers:[{id:3,count:4}]
  }});
  assert.deepEqual(rows.map(r=>r.id), [0,2,3]);
  assert.deepEqual([0,1,2,3].map(i=>matrixCell(rows[1],i)), ["incorrect","blocked","pending","absent"]);
  assert.deepEqual(rows.map(r=>r.final), [true,null,null]);
  assert.equal(matchesCase(rows[0],"mixed"),true);
  assert.equal(matchesCase(rows[0],"partial"),true);
  assert.equal(matchesCase(rows[1],"miss"),false);
  assert.equal(matchesCase(rows[1],"blocked"),true);
});

test("score links select the newest event for that task and question only", () => {
  const index = new Map();
  const e = {condition:"Task 0", turn:0, title:"Question scored"};
  indexScores(index,[{...e,seq:1,title:"Search question started"},{...e,seq:2},{...e,seq:3,condition:"Task 10"}]);
  indexScores(index,[{...e,seq:4},{...e,seq:5,turn:1,title:"Task blocked by provider, checkpoint retained"}]);
  assert.equal(index.get("start:Task 0/0").seq,1);
  assert.equal(index.get("Task 0/0").seq,4);
  assert.equal(index.get("block:Task 0/1").seq,5);
  assert.equal(index.get("Task 10/0").seq,3);
  assert.equal(index.has("Task 0/1"),false);
});

test("shopping partial bundles and unscored travel groups never become misses", () => {
  const shop = outcomeData({manifest:{kind:"webshop",products_per_bundle:6,product_counts:{7:1}},
    webshop:{bundles:[{id:7,outcomes:[{product:1,passed:true}]}]}});
  assert.equal(shop.rows[0].final,null);
  const travel = outcomeData({manifest:{benchmark:true}},{groups:[{group:4,travelers:2,status:"failed",pcms:{sub_successes:[0]}}]});
  assert.equal(travel.rows[0].final,null);
  assert.equal(matrixCell(travel.rows[0],0),"pending");
});

test("activity uses the latest meaningful events in reverse order", () => {
  const events = ["run","score","usage","error","transport"].map(kind=>({kind}));
  assert.deepEqual(searchActivity(events,2),[events[3],events[1]]);
});

const minute = 60_000;
const event = (time, kind, title, fields = {}) => ({at: new Date(time * minute).toISOString(), kind, title, ...fields});

test("Polza retry clock distinguishes backoff from waiting for the result", () => {
  const at = new Date(0).toISOString();
  assert.deepEqual(retryClock(at, 40, 13999), {due: 40000, remaining: 27, elapsed: 0});
  assert.deepEqual(retryClock(at, 40, 41700), {due: 40000, remaining: 0, elapsed: 1});
});

test("search retry history is bounded, isolated per worker and cleared on resume", () => {
  const workers = new Map();
  const retry = (t, condition) => event(t, "error", "Retrying transient Polza failure", {condition});
  const usage = (condition, request_status) => event(5, "usage", "Provider usage", {condition, request_status});
  trackSearchRetries(workers, [1, 2, 3, 4].map(t => retry(t, "Task setup")));
  trackSearchRetries(workers, [retry(4, "Task 2"), usage("Task setup", "failed"), usage("Task 2", "completed")]);
  assert.equal(workers.get("Task setup").history.length, 3);
  assert.equal(workers.get("Task setup").recovered, undefined);
  assert.ok(workers.get("Task 2").recovered);
  trackSearchRetries(workers, [retry(6, "Task 2")]);
  assert.equal(workers.get("Task 2").history.length, 1);
  trackSearchRetries(workers, [event(7, "run", "Search protocol registered")]);
  assert.equal(workers.size, 0);
});

test("paired estimate includes the other arm and subtracts time spent paused", () => {
  const run = {status: "running", manifest: {turns: 2, conditions: ["pcms", "mage"]}};
  const events = [event(0, "run", "Comparison arm started", {condition: "pcms"}),
    event(1, "control", "Paused at checkpoint"), event(5, "control", "Continued from checkpoint"),
    event(6, "run", "PCMS traveler turn ended", {condition: "pcms", turn: 0})];
  const eta = estimateFinish(run, events, 7 * minute);
  assert.equal(eta.finish, 12 * minute);
  assert.equal(eta.rough, true);
  assert.equal(estimateFinish({...run, status: "paused"}, events, 7 * minute), null);
});

test("diagnostic estimates use observed model-call durations and planned work", () => {
  const run = {status: "running", manifest: {planned_model_calls: {write: 2, read: 0, act: 0}}};
  const prompt = event(1, "prompt", "Polza completion request", {scope: {turn: "write"}});
  assert.deepEqual(estimateFinish(run, [prompt], 1.5 * minute), {state: "estimating"});
  const response = event(2, "response", "Polza completion response", {scope: {turn: "write"}});
  assert.equal(estimateFinish(run, [prompt, response], 2 * minute).finish, 3 * minute);
  const later = {...response, at: new Date(3 * minute).toISOString()};
  assert.deepEqual(estimateFinish(run, [prompt, response, later], 3 * minute), {state: "finishing"});
});

test("older unclosed pause intervals do not inflate the finish estimate", () => {
  const run = {status: "running", manifest: {turns: 2, conditions: ["pcms", "mage"]}};
  const events = [event(0, "run", "Comparison arm started", {condition: "pcms"}),
    event(1, "control", "Paused at checkpoint"),
    event(20, "run", "PCMS traveler turn ended", {condition: "pcms", turn: 0})];
  assert.deepEqual(estimateFinish(run, events, 21 * minute), {state: "estimating"});
});

test("benchmark ETA supports PCMS alone and missing progress", () => {
  const manifest = {benchmark: "travel", conditions: ["pcms"], workers: 2, travelers: 50,
    pilot_seconds_per_traveler: 60, started: new Date(0).toISOString()};
  const run = {status: "running", manifest};
  const now = 20 * minute;
  const progress = {splits: {all: {arms: {pcms: {travelers_scored: 20}}}}};
  assert.equal(estimateFinish(run, [], now, progress).remaining, 30 * minute);
  assert.equal(estimateFinish(run, [], now, {splits: {all: {arms: {}}}}).remaining, 25 * minute);
  assert.equal(estimateFinish(run, [], now).remaining, 25 * minute);
});

test("WebShopping estimates from scored product sessions across both bundles", () => {
  const manifest = {kind: "webshop", bundles: [106, 40], products_per_bundle: 6};
  const run = {status: "running", manifest, webshop: {bundles: [{outcomes: [{}]}, {outcomes: []}]}};
  assert.deepEqual(estimateFinish(run, [], 0), {state: "estimating"});
  const events = [event(0, "run", "Product session started"),
    event(1, "control", "Paused at checkpoint"), event(3, "control", "Continued from checkpoint"),
    event(4, "score", "Product scored"), event(4, "run", "Product session started")];
  assert.equal(estimateFinish(run, events, 5 * minute).remaining, 21 * minute);
});

test("WebShopping excludes downtime from the pace of a restored product", () => {
  const manifest = {kind: "webshop", bundles: [130], products_per_bundle: 6};
  const run = {status: "running", manifest, webshop: {bundles: [{outcomes: [{}]}]}};
  const events = [event(0, "run", "Product session started"), event(2, "error", "Provider failure"),
    event(62, "run", "WebShopping pilot resumed"), event(64, "score", "Product scored")];
  assert.equal(estimateFinish(run, events, 64 * minute).remaining, 20 * minute);
});

test("usage includes memory requests and retains unknown failed usage", () => {
  const usage = summarizeUsage([
    {operation: "agent", request_status: "completed", input_tokens: 10, output_tokens: 5, total_tokens: 15, cost_rub: 0.5},
    {operation: "extraction", request_status: "completed", input_tokens: 4, output_tokens: 3, total_tokens: 7, cost_rub: 0.2},
    {operation: "agent", request_status: "failed", total_tokens: null, cost_rub: null},
  ]);
  assert.equal(usage.requests, 3);
  assert.equal(usage.memoryCalls, 1);
  assert.equal(usage.failures, 1);
  assert.deepEqual(usage.totals.total_tokens, {sum: 22, known: 2});
  assert.deepEqual(usage.totals.cost_rub, {sum: 0.7, known: 2});
});

test("search ETA uses completed questions and active wall time", () => {
  const run = {status:"running",manifest:{kind:"websearch",workers:4,total_questions:100},
    search:{phase:"Evaluating",elapsed:120,questions:10}};
  assert.equal(estimateFinish(run,[],0).remaining,1080000);
  assert.equal(estimateFinish({...run,status:"paused"},[],0),null);
  run.search.phase="Downloading search indexes";
  assert.equal(estimateFinish(run,[],0).state,"estimating");
});

const {subspaceSnapshot,subspaceGraph,layoutSpaces}=require("./lab.js");

function memoryFixture() {
  const session={turn:0,docs:{x:"Full page"},entries:{
    "x:0":{kind:"source",docid:"x",turn:0,text:"Alpha discovered the lake.",turns:[0]},
    "x:1":{kind:"source",docid:"x",turn:0,text:"A source. ".repeat(120)+"Öland is an island.",turns:[0]},
    "x:2":{kind:"source",docid:"x",turn:0,text:"Alphabet and Alphas.",turns:[0]},
    "x:3":{kind:"source",docid:"x",turn:0,text:"The ALPHA project.",turns:[0]},
    d0:{kind:"decision",turn:0,text:"An unverified decision about Alpha"}
  }};
  const added={r:{keys:["x:0"],concepts:["Alpha","Lake"],subject:"Alpha"}};
  return [{session,memberships:{added,aliases:{Alpha:["Öland"]},inferred:{
    "x:0":[[["Old"],"Old"]],"x:1":[[["Island","Öland [x]"],"Öland [x]"]]
  }}},{session:{turn:1,reopened:["x"]},memberships:{retired:["r"]}}];
}
test("Subspaces preserve exact passage membership and full source text without promoting mentions to owners",()=>{
  const delta=memoryFixture();
  const early=subspaceSnapshot(delta,[],1);
  assert.deepEqual([...early.spaces.get("Alpha").passages.keys()].sort(),["x:0","x:1","x:3"]);
  assert.deepEqual([...early.spaces.get("Alpha").passages.get("x:1").owners],[]);
  assert.deepEqual([...early.spaces.get("Alpha").passages.get("x:1").kinds],["mention"]);
  assert.deepEqual([...early.spaces.get("Lake").passages.get("x:0").owners],["Alpha"]);
  assert.deepEqual([...early.spaces.get("Öland [x]").passages.keys()],["x:1"]);
  assert.ok(early.entries.get("x:1").text.endsWith("is an island."));
  assert.equal(early.entries.get("x:2").labels.size,0);
  assert.ok(early.archive.has("d0")&&!early.entries.has("d0"));
  const final=subspaceSnapshot(delta);
  assert.ok(!final.spaces.has("Old") && !final.spaces.has("Alpha") && !final.spaces.has("Lake"));
  assert.deepEqual(final.entries.get("x:0").turns,[0,1]);
  assert.deepEqual(early.entries.get("x:0").turns,[0]);
  assert.deepEqual(delta[0].session.entries["x:0"].turns,[0]);
});
test("Revisiting a checkpoint hides later journal decisions, prompts and replaced rows",()=>{
  const write=n=>({title:"Memory write committed",data:{evidence_id:"session-"+n,current_rows:{T:{field:{id:"r"+n}}},
    memories:[{id:"r"+n,table:"T",row:"field",status:"confirmed",text:String(n),concepts:["Journal"]}]}});
  const events=[write(1),write(1),write(2),{title:"Packed actor context",data:{turn:1,delivered_ids:["x:0"]}}];
  const before=subspaceSnapshot(memoryFixture(),events,1);
  assert.equal(before.directory.get("Journal").rows.length,1);
  assert.equal(before.directory.get("Journal").rows[0].replaced,false);
  assert.equal(before.packed.size,0);
  const latest=subspaceSnapshot(memoryFixture().slice(0,1),events);
  assert.deepEqual(latest.directory.get("Journal").rows.map(r=>r.replaced),[true,false]);
  assert.equal(latest.journalThrough,2);
  assert.equal(latest.through,1);
  assert.deepEqual([...latest.packed.get("x:0")],[1]);
  const graph=subspaceGraph(latest);
  assert.ok(!graph.vertices.has("record:r1")&&graph.vertices.has("record:r2"));
  assert.equal(graph.vertices.get("passage:x:2").links.length,0);
  assert.equal(graph.vertices.get("concept:Journal").links.length,1);
});
test("The focused graph traverses shared witnesses only and never merges labels by document",()=>{
  const snap=subspaceSnapshot(memoryFixture(),[],1);
  const all=subspaceGraph(snap);
  assert.equal(all.vertices.size,snap.spaces.size+snap.entries.size);
  assert.equal(all.edges.length,6);
  assert.equal(all.edges.filter(e=>e.mention).length,2);
  const lake=subspaceGraph(snap,"concept:Lake");
  assert.deepEqual([...lake.vertices.keys()].sort(),["concept:Alpha","concept:Lake","passage:x:0"]);
  const shared=subspaceGraph(snap,"passage:x:1");
  assert.equal(shared.center.links.length,3);
  assert.equal(shared.edges.length,3);
  assert.ok(shared.edges.every(({a,b})=>shared.vertices.has(a.key)&&shared.vertices.has(b.key)));
  for(const graph of [all,lake,shared,subspaceGraph(snap,"passage:x:2")]){
    const rect=layoutSpaces(graph,1.3);
    assert.ok(rect.width>0 && rect.height>0);
    for(const n of graph.vertices.values()) assert.ok(Number.isFinite(n.x+n.y));
  }
});

const {activityRows,activityLabel,graphTasks,buildTaskGraph,taskGraphPage} = require("./lab.js");

test("Overview groups adjacent retries for the same worker but preserves the trace", () => {
  const fail=(seq,task)=>({seq,kind:"error",title:"Retrying transient Polza failure",condition:"Task "+task});
  const events=[fail(1,1),fail(2,2),{seq:3,kind:"action"},fail(4,2),{seq:5,kind:"usage"},fail(6,2)];
  const rows=activityRows(events);
  assert.deepEqual(rows.map(r=>[r.seq,r.attempts]),[[6,2],[3,1],[2,1],[1,1]]);
  assert.equal(events.at(-1).attempts,undefined);
  assert.equal(activityRows(events,1)[0].attempts,2);
  assert.equal(activityLabel({decision:{action:"get_document",argument:"449"}}),"Open document 449");
  assert.equal(activityLabel({decision:{action:"finish",argument:"answer"}}),"Submit answer");
  assert.equal(activityLabel(null),"");
});

test("Overview selects running, completed and interrupted tasks, excluding setup and queued tasks",()=>{
  const tasks=graphTasks({search:{workers:[{id:"setup"},{id:5,turn:2,step:3}],
    blocked:[{id:2,turn:1}],taskRows:[{id:2,count:2,scores:[false]},{id:5,count:4,scores:[true,true]},
      {id:0,count:1,scores:[false]},{id:6,count:3,scores:[]}]}});
  assert.deepEqual(tasks.map(t=>[t.id,t.turn]),[[5,2],[2,1],[0,0]]);
  assert.ok(tasks[0].active && tasks[1].blocked && tasks[2].done);
});

test("The graph joins only observed hits, preserves the strongest relation and isolates tasks",()=>{
  const hit=(step,id)=>({turn:0,step,decision:{action:"search",argument:"example "+step},
    observation:[{docid:id,snippet:"---\ntitle: Source "+id+"\n---\nBody"}]});
  const actions=[hit(1,"a"),hit(1,"a"),hit(2,"b"),
    {turn:0,step:3,decision:{action:"get_document"},observation:{docid:"b",text:"Evidence"}}];
  const data=buildTaskGraph(actions,[{title:"Search question started",data:{turn:0,query:"Question"}},
    {title:"Question scored",data:{turn:0,answer:"Result",citations:[{docid:"a",quote:"Body"}]}}]);
  assert.equal(data.queries.length,2);
  assert.deepEqual([...data.queries[0].sources.keys()],["a"]);
  assert.deepEqual([...data.questions[0].sources],[["a","cited"],["b","opened"]]);
  assert.equal(data.sources[0].label,"Source a");
  const v=taskGraphPage(data,{});
  assert.equal(v.searching,true);
  assert.equal(v.edges.length,4);
  assert.equal(taskGraphPage(data,{focus:{side:"right",id:"0:1"}}).sources.length,1);
  assert.equal(buildTaskGraph().sources.length,0);
});

test("A replay without search actions still exposes retrieved evidence, excluding historical guesses",()=>{
  const events=[{title:"Search question started",data:{turn:0,query:"Name?"}},
    {title:"Historical evidence retrieved",data:{turn:0,step:1,focus:"name",hits:{
      d0:{kind:"decision",text:"A guess"},s:{kind:"source",docid:"b",text:"A source"}}}},
    {title:"PCMS indexed intersections",data:{turn:0,selected:["b:1"],groups:[
      {verified:{memberships:{clue:{name:{support:["b:1"]}}}}}
    ]}}];
  const data=buildTaskGraph([],events);
  assert.deepEqual(data.sources.map(s=>s.id),["b"]);
  assert.deepEqual(taskGraphPage(data,{}).items.map(x=>x.id),["name"]);
  const v=taskGraphPage(data,{mode:"searches"});
  assert.deepEqual(v.items.map(x=>x.label),["name"]);
  assert.equal(v.edges[0].type,"packed");
});

test("Index changes preserve shared evidence, replace superseded labels and expose packed passages",()=>{
  const session={turn:0,docs:{a:"page",b:"page"},entries:{
    "a:1":{kind:"source",docid:"a",text:"Source A"},"b:1":{kind:"source",docid:"b",text:"Source B"}}};
  const memberships={inferred:{"a:1":[[["Old"],"Old"]],"b:1":[[["Blue","Shared"],"Blue"]]}};
  const record={keys:["a:1"],concepts:["New","Shared"],subject:"New"};
  const delta={session:{turn:1},memberships:{added:{record}}};
  const events=[{title:"Packed actor context",data:{turn:1,delivered_ids:["b:1"]}}];
  const data=buildTaskGraph([],events,[{session,memberships},delta]);
  const view=taskGraphPage(data,{});
  assert.equal(view.items[0].id,"Blue");
  assert.ok(!view.items.some(x=>x.id==="Old"));
  assert.equal(view.edges.filter(e=>e.item.id==="Shared").length,2);
  assert.equal(view.edges.find(e=>e.item.id==="Blue").key,"b:1");
  assert.deepEqual(taskGraphPage(data,{filter:"new"}).sources.map(s=>s.id),["a"]);
  assert.equal(taskGraphPage(data,{filter:"absent"}).sources.length,0);
  const retired=buildTaskGraph([],events,[{session,memberships},delta,
    {session:{turn:2},memberships:{retired:["record"]}}]);
  assert.equal(retired.sources.find(s=>s.id==="a").concepts.size,0);
});

test("Graph pages do not draw invisible endpoints or lose the selected concept",()=>{
  const session={turn:0,docs:{},entries:{}}, inferred={};
  for(let i=0;i<12;i++){
    const id=String(i),key=id+":0";
    session.docs[id]="example";
    session.entries[key]={kind:"source",docid:id};
    inferred[key]=[[Array.from({length:10},(_,k)=>"name-"+i+"-"+k),null]];
  }
  const data=buildTaskGraph([],[],[{session,memberships:{inferred}}]);
  const v=taskGraphPage(data,{page:1,rightPage:2});
  assert.equal(v.sources.length,6);
  assert.equal(v.items.length,7);
  for(const e of v.edges) {
    assert.ok(v.sources.includes(e.source));
    assert.ok((e.side==="question"?v.questions:v.items).includes(e.item));
  }
  const pin=taskGraphPage(data,{focus:{side:"right",id:"name-11-9"}});
  assert.equal(pin.sources.length,1);
  assert.equal(pin.items[0].id,"name-11-9");
});
test("Passage scores keep source IDs, actual zeros and missing conditions distinct from record IDs", () => {
  const {passageView}=require("./memory.js");
  assert.equal(passageView({initial_ids:["write1"],source_lines:["plain note"]}),null);
  const data=passageView({initial_ids:["p1","p2"],delivered_ids:["p2","p3"],
    source_lines:["[source p2, origin d] Stored text", "[source p3] Value"],
    indexed:{groups:[{target:"entity",conditions:{condition1:[],condition2:[]},
      passage_scores:{condition1:{p1:0,p2:0.71}}}]}});
  assert.deepEqual(data.ids,["p1","p2","p3"]);
  assert.equal(data.sent.has("p1"),false);
  assert.equal(data.lines.get("p2"),"Stored text");
  assert.equal(data.conditions[0].scores.p1,0);
  assert.equal(data.conditions[1].scores.p1,undefined);
});
