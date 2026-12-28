"use strict";

const ACTIVE_ESTIMATE = new Set(["running", "resuming", "starting"]);

function eventTime(event) { return Date.parse(event.at); }

function activeTime(start, end, events) {
  let pausedAt = null;
  let pausedFor = 0;
  for (const event of events) {
    const time = eventTime(event);
    if (time < start || time > end || event.kind !== "control") continue;
    if (event.title === "Paused at checkpoint") pausedAt ??= time;
    if (event.title === "Continued from checkpoint" && pausedAt !== null) {
      pausedFor += time - pausedAt;
      pausedAt = null;
    }
  }
  return pausedAt === null ? Math.max(0, end - start - pausedFor) : null;
}

function mean(values) {
  return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
}

function remainingForCurrent(typical, elapsed) {
  // One slow item should not move the estimate into the past.
  return Math.max(typical - (elapsed ?? 0), typical * 0.15);
}

function pairedEstimate(manifest, events, now) {
  const arms = manifest.conditions || ["mage", "mage_plus_concepts"];
  const progress = new Map(arms.map((arm) => [arm, {started: null, next: null, completed: new Set(), samples: []}]));
  let current = null;
  for (const event of events) {
    const arm = progress.get(event.condition);
    if (!arm) continue;
    const time = eventTime(event);
    if (event.title === "Comparison arm started") {
      arm.started = arm.next = time;
      current = arm;
    } else if (["Traveler turn ended", "PCMS traveler turn ended"].includes(event.title) && !arm.completed.has(event.turn)) {
      if (arm.next !== null) {
        const duration = activeTime(arm.next, time, events);
        if (duration > 0) arm.samples.push(duration);
      }
      arm.next = time;
      arm.completed.add(event.turn);
    }
  }
  const sharedPace = mean([...progress.values()].flatMap((arm) => arm.samples));
  if (sharedPace === null) return {state: "estimating"};
  let remaining = 0;
  let rough = false;
  for (const arm of progress.values()) {
    const turns = Math.max(0, manifest.turns - arm.completed.size);
    if (!turns) continue;
    const pace = mean(arm.samples);
    if (pace === null) rough = true;
    const typical = pace ?? sharedPace;
    remaining += turns * typical;
    if (arm === current && arm.next !== null) {
      remaining += remainingForCurrent(typical, activeTime(arm.next, now, events)) - typical;
    }
  }
  return remaining > 0 ? {state: "estimated", finish: now + remaining, remaining, rough} : {state: "finishing"};
}

function diagnosticEstimate(manifest, events, now) {
  const expected = manifest.planned_model_calls || {shopping: {write: 5, read: 1, act: 0},
    travel: {write: 5, read: 2, act: 8}, all: {write: 10, read: 3, act: 8}}[manifest.case];
  if (!expected) return {state: "estimating"};
  const samples = {write: [], read: [], act: []};
  const completed = {write: 0, read: 0, act: 0};
  let pending = null;
  for (const event of events) {
    const operation = event.scope?.turn;
    if (!Object.hasOwn(expected, operation)) continue;
    if (event.kind === "prompt") pending = event;
    if (event.kind !== "response") continue;
    completed[operation] += 1;
    if (pending?.scope.turn === operation) {
      const duration = activeTime(eventTime(pending), eventTime(event), events);
      if (duration > 0) samples[operation].push(duration);
      pending = null;
    }
  }
  const sharedPace = mean(Object.values(samples).flat());
  if (sharedPace === null) return {state: "estimating"};
  let remaining = 0;
  let rough = false;
  for (const operation of Object.keys(expected)) {
    const calls = Math.max(0, expected[operation] - completed[operation]);
    if (!calls) continue;
    const pace = mean(samples[operation]);
    if (pace === null) rough = true;
    const typical = pace ?? sharedPace;
    remaining += calls * typical;
    if (pending?.scope.turn === operation) {
      remaining += remainingForCurrent(typical, activeTime(eventTime(pending), now, events)) - typical;
    }
  }
  return remaining > 0 ? {state: "estimated", finish: now + remaining, remaining, rough} : {state: "finishing"};
}

function estimateFinish(run, events, now = Date.now(), benchmark = null) {
  if (!ACTIVE_ESTIMATE.has(run.status)) return null;
  const manifest = run.manifest;
  if (manifest.kind === "websearch") {
    const p = run.search;
    // The main timeline cannot tell us when a separate worker's retry ends.
    if (p?.workers?.some(w=>p.recoveries?.[w.id] && w.operation===retryTitle)) return null;
    if (!p || p.phase !== "Evaluating" || p.questions < run.manifest.workers) return {state: "estimating"};
    const pending = (p.blocked || []).reduce((n, t) => n + t.remaining, 0);
    const remaining = p.elapsed * 1000 / p.questions * (manifest.total_questions - p.questions - pending);
    return remaining > 0 ? {state:"estimated", remaining, finish: now + remaining, rough:true} : {state:"finishing"};
  }
  if (manifest.kind === "webshop") {
    let start = null;
    let interruptedFor = 0;
    let previousTime = null;
    const samples = [];
    for (const event of events) {
      const time = eventTime(event);
      if (event.title === "Product session started") {
        start = time;
        interruptedFor = 0;
      }
      if (event.title === "WebShopping pilot resumed" && start !== null && previousTime !== null) {
        interruptedFor += Math.max(0, time - previousTime);
      }
      if (event.title === "Product scored" && start !== null) {
        const duration = activeTime(start, time, events) - interruptedFor;
        if (duration > 0) samples.push(duration);
        start = null;
      }
      previousTime = time;
    }
    const done = run.webshop.bundles.reduce((sum, bundle) => sum + bundle.outcomes.length, 0);
    const left = manifest.bundles.length * manifest.products_per_bundle - done;
    if (!left) return {state: "finishing"};
    const pace = mean(samples);
    if (pace === null) return {state: "estimating"};
    const elapsed = start === null ? null : activeTime(start, now, events);
    const current = elapsed === null ? pace : remainingForCurrent(pace, elapsed - interruptedFor);
    const remaining = (left - 1) * pace + current;
    return {state: "estimated", finish: now + remaining, remaining, rough: true};
  }
  if (manifest.benchmark) {
    const arms = benchmark?.splits?.all?.arms;
    const arm = manifest.conditions?.find((condition) => arms?.[condition]);
    const scored = arms?.[arm]?.travelers_scored ?? 0;
    const elapsed = now - Date.parse(manifest.started);
    const pilotPace = manifest.pilot_seconds_per_traveler * 1000 / manifest.workers;
    // The seven-case rerun starts all groups together, so the first completion
    // cannot establish the remaining workers' pace.
    if (manifest.partition === "repair-checks") {
      return scored >= manifest.travelers ? {state: "finishing"} : {state: "estimating"};
    }
    const pace = scored >= manifest.workers * 7 ? elapsed / scored : pilotPace;
    const remaining = (manifest.travelers - scored) * pace;
    if (!Number.isFinite(remaining)) return {state: "estimating"};
    return remaining > 0 ? {state: "estimated", finish: now + remaining, remaining, rough: true} : {state: "finishing"};
  }
  if (manifest.turns) return pairedEstimate(manifest, events, now);
  return diagnosticEstimate(manifest, events, now);
}

const retryTitle = "Retrying transient Polza failure";

// Each search worker makes one provider call at a time. A resume starts a new
// session even when the previous session ended halfway through a retry.
function trackSearchRetries(workers, events) {
  for (const e of events) {
    if (e.title === "Search protocol registered") workers.clear();
    if (!e.condition) continue;
    const previous = workers.get(e.condition);
    if (e.title === retryTitle) {
      const history = previous && !previous.recovered ? previous.history : [];
      workers.set(e.condition, {event: e, history: [...history.slice(-2), e.at]});
    } else if (previous && !previous.recovered && e.kind === "usage" && e.request_status === "completed") {
      previous.recovered = e.at;
    }
  }
}

function retryClock(at, delay, now) {
  const due = Date.parse(at) + delay * 1000;
  const remaining = Math.ceil((due - now) / 1000);
  return {due, remaining: Math.max(0, remaining), elapsed: Math.max(0, -remaining)};
}

// A held task can be continued by a separate worker while the primary monitor
// still owns progress.json. Only project a verified continuation over its hold.
function applySearchRecovery(run, packet) {
  const p = run.search, id = packet?.hold?.id;
  const held = p?.blocked?.find(t => t.id === id);
  if (!held || packet.run !== run.id || !held.checkpoint_sha256 ||
      ["turn","step","remaining","checkpoint_sha256","journal_sha256"].some(k => held[k] !== packet.hold[k]) ||
      p.workers.some(w => w.id === id) || p.recoveries?.[id]) return false;
  const old = p.taskRows.find(t => t.id === id)?.scores || [];
  const {row,worker,results,delta,blocked} = packet;
  if (row.id !== id || row.count !== held.turn + held.remaining || old.length !== held.turn ||
      old.some((v,i) => v !== row.scores[i]) || results.length !== row.scores.length ||
      results.length > row.count || results.some((x,i) => i !== x.turn || Number(x.passed) !== row.scores[i]) ||
      delta.questions !== results.length - old.length || delta.tasks !== Number(results.length === row.count) ||
      (worker && worker.id !== id) || (blocked && blocked.id !== id)) return false;
  (p.recoveries ??= {})[id] = packet;
  p.blocked = p.blocked.filter(t => t !== held);
  if (blocked) p.blocked.push(blocked);
  p.taskRows = p.taskRows.filter(t => t.id !== id);
  if (results.length) p.taskRows.push(row);
  if (worker) p.workers.push(worker);
  for (const k of ["questions","correct","tasks","success","strict","actions","rejected","timeouts",
                   "prior_passages","reused","tokens","known_rub","unpriced","requests"]) {
    if (Number.isFinite(delta[k])) p[k] = (p[k] || 0) + delta[k];
  }
  // The primary process exits with a blocked report. Project verified workers
  // into both the header and Overview without modifying the saved manifest.
  const allScored = !p.blocked.length && p.tasks > 0 && p.tasks === run.manifest.total_tasks;
  if (run.status === "blocked" && (worker || allScored)) {
    run.status = worker ? "running" : "finalizing";
    p.phase = "Evaluating";
    run.managed = false;
  }
  return true;
}

async function loadSearchRecoveries(run) {
  if (run?.manifest.kind !== "websearch" || !run.search?.blocked) return;
  // A refusal inside a pending review can exit its primary worker before
  // the monitor registers the hold. Require a separate matching marker.
  const p = run.search;
  const interrupted = (p.taskRows || []).filter(t => t.count === t.scores.length + 1 &&
    !p.workers.some(w => w.id === t.id) && !p.blocked.some(b => b.id === t.id));
  await Promise.all(interrupted.map(async t => {
    try {
      const marker = JSON.parse(await artifactText(run.id, "task-" + t.id + "/blocked.json"));
      if (marker.id === t.id && marker.stage === "independent_review" &&
          marker.turn === t.scores.length && marker.remaining === 1 &&
          marker.checkpoint_sha256 && marker.input_hash) p.blocked.push(marker);
    } catch { /* No durable review hold for this task. */ }
  }));
  if (!p.blocked.length) return;
  await Promise.all(run.search.blocked.map(async hold => {
    try {
      const text = await artifactText(run.id, "recovery-" + hold.id + ".json");
      applySearchRecovery(run, JSON.parse(text));
    } catch { /* Most holds have no recovery file. Keep the primary report. */ }
  }));
}

function finalTargetStatus(run, target) {
  const {tasks,success} = run.search || {};
  const total = run.manifest.total_tasks;
  if (run.manifest.kind !== "websearch" || target?.run !== run.id || target.total !== total ||
      ![total, tasks, success, target.minimum].every(Number.isInteger) ||
      target.minimum < 1 || target.minimum > total || tasks < 0 || tasks > total ||
      success < 0 || success > tasks) return null;
  const left = total - tasks, need = Math.max(0, target.minimum - success);
  const progress = !left ? (need ? "Target missed" : "Target met") :
    need > left ? "At most " + (success + left) + " correct possible" :
    need ? need + " more needed" : "Threshold reached";
  return "Final answer target " + target.minimum + "/" + total + " · " + success +
    " correct · " + progress + (left ? " · " + left + " unscored" : "");
}

// Separate research goals from the prompts, score files and frozen run configuration.
const searchTargets = new Map();
async function loadFinalTarget(run) {
  if (run?.manifest.kind !== "websearch" || searchTargets.has(run.id)) return;
  searchTargets.set(run.id,null);
  try {
    const files=await get("files",{run:run.id});
    if(!files.some(f=>f.path==="final-target.json")) return;
    const target=JSON.parse(await artifactText(run.id,"final-target.json"));
    searchTargets.set(run.id,target);
    if(run.id===state.selected && state.tab==="results")renderResults();
  } catch { /* Optional display metadata must never interrupt the run monitor. */ }
}

if (typeof module !== "undefined") module.exports = {subspaceSnapshot,subspaceGraph,layoutSpaces,graphTasks,buildTaskGraph,taskGraphPage,activityRows,activityLabel,estimateFinish, summarizeUsage, trackSearchRetries, retryClock, outcomeData, matrixCell, searchActivity, indexScores, matchesCase, matchedFinals, replayLabel, searchGold, applySearchRecovery, finalTargetStatus, entityScreenStatus, linkedFieldStatus, pilotGate};

const $ = (id) => document.getElementById(id);
const terminal = new Set(["complete", "failed", "stopped", "terminated", "blocked"]);
const baselineRuns = typeof location === "undefined" ? [] : new URLSearchParams(location.search).getAll("baseline");
const comparisonRun = typeof location === "undefined" ? null : new URLSearchParams(location.search).get("run");
const state = {
  config: null, runs: [], selected: null, tab: "timeline", events: [], cursor: 0,
  detail: null, detailSequence: null, raw: false, files: [], file: null, page: null,
  latestPage: true, polling: false, busy: false, generation: 0, runListKey: "", fileListKey: "",
  resultData: null, resultLoading: false, benchmark: null, workers: new Map(), pcmsBaseline: null,
  searchRetries: new Map(), scoreIndex: new Map(), matrixKey: "",
};
const views = ["timeline", "results", "outcomes", "debug", "memory", "files", "manifest"];
const debugKeys = ["at","inspect","evidence","map","groupPage","rankPage"];
const statusNames = {
  blocked: "Provider blocked",
  finalizing: "Finalizing",
  complete: "Complete", failed: "Failed", running: "Running", stopped: "Stopped", paused: "Paused",
  terminated: "Terminated", starting: "Starting", pause_requested: "Pause requested",
  stop_requested: "Stop requested", executing_step: "Stepping", resuming: "Resuming", archived: "Archived",
};
const labels = {
  shopping: "Task 24 · Shopping retrieval", travel: "Travel · Confirmation and revision", paired: "Travel · MAGE vs. PCMS",
};
const breakpoints = {model: "model request", memory: "memory commit", retrieval: "context packing",
  tool: "tool action", score: "scoring", arm: "comparison arm"};

function node(tag, text = "", className = "") {
  const value = document.createElement(tag);
  value.textContent = text;
  if (className) value.className = className;
  return value;
}

function button(text, handler, className = "") {
  const value = node("button", text, className);
  value.type = "button";
  value.addEventListener("click", handler);
  return value;
}

function pretty(value) { return JSON.stringify(value, null, 2); }
function info() { return state.runs.find((run) => run.id === state.selected); }
function displayStatus(run) { return statusNames[run.status] || run.status; }

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const body = await response.json();
  if (!response.ok) throw Object.assign(new Error(body.error || `HTTP ${response.status}`),{status:response.status});
  return body;
}

function get(path, data) { return api(`/api/${path}?${new URLSearchParams(data)}`); }
function post(path, data) {
  return api(`/api/${path}`, {
    method: "POST", headers: {"Content-Type": "application/json", "X-Lab-Control": state.config.token},
    body: JSON.stringify(data),
  });
}

function notice(text, source = "") {
  const banner = $("notice");
  banner.textContent = text || "";
  banner.hidden = !text;
  banner.dataset.source = source;
}

function clearNotice(source) {
  if ($("notice").dataset.source === source) notice("");
}

function name(run) {
  const manifest = run.manifest;
  if (manifest.benchmark || run.id.includes("-lab-benchmark-")) return manifest.conditions?.length === 1 ?
    "Travel benchmark · PCMS" : "Travel benchmark · MAGE vs. PCMS";
  if (manifest.group) return manifest.comparison === "official_mage_vs_standalone_pcms" ?
    `MAGE vs. PCMS · Group ${manifest.group}` : `MAGE augmentation pilot · Group ${manifest.group}`;
  if (manifest.case === "all") return "Shopping + travel";
  if (manifest.case) return labels[manifest.case] || manifest.case;
  const experiment = run.id.match(/-lab-(shopping|travel|paired)-/)?.[1];
  return labels[experiment] || run.id.replace("concept-subspaces-", "");
}

const glyphs = {
  "right": "M9 5l7 7-7 7",
  "arrow": "M5 12h14m-6-6 6 6-6 6",
  "sun": "M17 12a5 5 0 1 1-10 0 5 5 0 0 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1m0-14-1 1M6 18l-1 1",
  "moon": "M20 14A9 9 0 1 1 10 3a7.5 7.5 0 0 0 10 11Z",
  "lock": "M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3M12 14v3",
  "check": "m5 12 5 5L20 7",
  "clock": "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 7v5l3 2"
};


function svgNode(kind, attributes = {}) {
  const part = document.createElementNS("http://www.w3.org/2000/svg",kind);
  for (const [k,v] of Object.entries(attributes)) part.setAttribute(k, v);
  return part;
}
function icon(key) {
  const svg = svgNode("svg", {class:"icon", viewBox:"0 0 24 24","aria-hidden":"true"});
  svg.append(svgNode("path",{d:glyphs[key]}));
  return svg;
}

function applyTheme(theme) {
  const dark = theme !== "light";
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  $("theme").replaceChildren(icon(dark ? "sun" : "moon"),dark ? "Light mode" : "Dark mode");
}

function setDrawer(show) {
  const mobile = matchMedia("(max-width: 930px)").matches;
  $("sidebar").inert = mobile && !show;
  $("sidebar").classList.toggle("open",mobile && show);
  $("scrim").hidden = !mobile || !show;
  $("workspace").inert = mobile && show;
  $("open-nav").setAttribute("aria-expanded", String(mobile && show));
  if (show) $("close-nav").focus({preventScroll:true});
  else if (mobile && $("sidebar").contains(document.activeElement)) $("open-nav").focus({preventScroll:true});
}

function setParameters(values) {
  const url = new URL(location.href);
  if (["case","turn"].some(k=>k in values && String(values[k])!==url.searchParams.get(k))) {
    for (const key of debugKeys) url.searchParams.delete(key);
  }
  if ("case" in values && String(values.case)!==url.searchParams.get("case")) {
    for (const key of ["space","asof","lookup","browse","find"])url.searchParams.delete(key);
  }
  for (const [k,v] of Object.entries(values)) {
    if (v == null || v === "") url.searchParams.delete(k);
    else url.searchParams.set(k, v);
  }
  if (url.href !== location.href) history.replaceState(null, "", url);
}

function nameParts(run) {
  const [title,...parts] = name(run).split(/\s+·\s+/);
  return {title, parts};
}
function runTime(run) {
  const match=run.id.match(/-(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)(\d\d)-/);
  const date = match ? new Date(`${match[1]}-${match[2]}-${match[3]}T${match[4]}:${match[5]}:${match[6]}Z`) :
    run.updated ? new Date(run.updated * 1000) : null;
  if (!date) return "";
  return date.toLocaleDateString("en-US",{month:"short",day:"numeric"})+" "+clockLabel(date);
}
function clockLabel(at, seconds=false) {
  return new Date(at).toLocaleTimeString("en-GB",{hour:"2-digit",minute:"2-digit",...(seconds?{second:"2-digit"}:{})});
}
function otherRuns() {
  const recent = state.runs.filter(run=>run.id !== state.selected).slice(0,4);
  const list = $("recent-runs");
  const key = JSON.stringify(recent.map(r=>[r.id,r.status,name(r)]));
  if (key === list.dataset.key) return;
  list.dataset.key = key;
  list.replaceChildren(...recent.map(run=>{
    const {title,parts}=nameParts(run);
    const label = run.manifest.kind==="websearch" && parts.length ? parts.join(" ") : title;
    const item = button("",()=>selectRun(run.id),"shortcut");
    item.title = `${[title,...parts].join(" ")}\n${run.id}`;
    item.append(node("strong",label));
    const note=node("span",runTime(run));
    note.append(node("span",displayStatus(run),"compact-status"));
    note.dataset.status=run.status;
    item.append(note);
    return item;
  }));
}
function runMetadata(...fields) {
  return fields.filter(Boolean).map(field=>node("span",field));
}

function renderRuns() {
  otherRuns();
  if (!$("history").open) return;
  const key = JSON.stringify([state.selected, state.historyLimit, state.runs.map((run) => [run.id, run.status, run.updated, name(run)])]);
  if (key === state.runListKey) return;
  state.runListKey = key;
  const fragment = document.createDocumentFragment();
  const filter = $("filter-runs").value.trim().toLowerCase();
  let found=0;
  for (const run of state.runs) {
    const date = run.updated ? new Date(run.updated * 1000) : null;
    const label = date ? date.toLocaleString([], {year:"numeric",month:"short",day:"numeric",hour:"2-digit",minute:"2-digit"}) : "Launching";
    if (filter && ![name(run), run.id, label, displayStatus(run)].join(" ").toLowerCase().includes(filter)) continue;
    if (++found > state.historyLimit) continue;
    const selected = run.id === state.selected;
    const item = button("", () => { $("history").close(); selectRun(run.id); }, `run-item${selected ? " active" : ""}`);
    item.title = run.id;
    item.setAttribute("aria-current", selected ? "true" : "false");
    const names=nameParts(run);
    item.append(node("strong", [names.title,...names.parts].join(" ")));
    const metadata = node("div", "", "run-meta");
    metadata.append(node("span", label), node("span", displayStatus(run)));
    item.dataset.id = run.id;
    item.append(metadata);
    fragment.append(item);
  }
  if (!fragment.childElementCount) fragment.append(node("p", filter ? "No matching runs." : "No experiment runs yet.", "empty-list"));
  if (found > state.historyLimit) fragment.append(button("Show more",()=>{
    state.historyLimit+=30;
    renderRuns();
  },"show-more"));
  const focus = document.activeElement?.dataset?.id;
  $("run-list").replaceChildren(fragment);
  if (focus) [...$("run-list").children].find(el => el.dataset.id === focus)?.focus({preventScroll:true});
}

function renderHeader() {
  const run = info();
  if (!run) return;
  const m = run.manifest;
  const search = m.kind === "websearch";
  const {title,parts:variants} = nameParts(run);
  $("loading").hidden = true;
  $("model").textContent = m.model ? m.model.replace(/^qwen\/qwen/i,"Qwen").replace(/-(\d+)b$/i," $1B") : "";
  $("model").title = [m.model, m.route?.only?.join(", "),m.memory_tokens ? m.memory_tokens+" memory tokens" : null].filter(Boolean).join("\n");
  $("outcomes-tab").hidden = !supportsOutcomes(m);
  $("debug-tab").hidden = !supportsDebugger(m);
  $("run-title").textContent = title;
  $("run-title").title = run.id;
  $("run-status").textContent = displayStatus(run);
  $("run-status").dataset.status = run.status;
  const parts = [...variants];
  if (m.turns) parts.push(`${m.turns} of ${m.full_turns} travelers`);
  const checks=m.repair_check_groups || [];
  if (m.benchmark && checks.length && !terminal.has(run.status)) {
    const n=state.benchmark?.groups?.filter(g=>checks.includes(g.group)&&g.status==="complete").length || 0;
    if(n<checks.length) parts.push(`${n} of ${checks.length} repair checks complete`);
  }
  if (run.command?.mode==="run_to" && run.status!=="paused") parts.push(`Run to ${breakpoints[run.command.target]}`);
  if (!run.managed && !terminal.has(run.status)) parts.push("Read-only");
  const started=runTime(run);
  if(started) parts.push(started);
  $("run-summary").replaceChildren(...runMetadata(...parts));
  $("run-status").title = run.checkpoint?.operation || "";
  renderEta(run);
  const canControl = run.managed && !terminal.has(run.status) && run.status !== "stop_requested";
  $("control-bar").hidden = !run.managed || terminal.has(run.status);
  $("resume").hidden = !["paused","pause_requested","executing_step"].includes(run.status);
  $("pause").hidden = !$("resume").hidden;
  $("step").hidden = m.benchmark || search || run.status !== "paused";
  $("breakpoint").parentElement.hidden = Boolean(m.benchmark) || search;
  $("control-bar").title = !run.managed ? "This run was launched outside the current console." :
    terminal.has(run.status) ? "This run has ended." : "";
  $("resume").disabled = !canControl || state.busy || !["paused", "pause_requested", "executing_step"].includes(run.status);
  const canPause = ["running", "resuming", "executing_step"].includes(run.status) ||
    (["websearch","webshop"].includes(m.kind) && run.status === "starting");
  $("pause").disabled = !canControl || state.busy || !canPause;
  $("step").disabled = !canControl || state.busy || m.benchmark || m.kind === "websearch" || run.status !== "paused";
  $("run-to").disabled = !canControl || state.busy || m.benchmark || m.kind === "websearch" || !["paused", "running"].includes(run.status);
  $("breakpoint").disabled = !canControl || Boolean(m.benchmark) || m.kind === "websearch";
  const paired = Boolean(m.group) || run.id.includes("-lab-paired-") || m.kind === "webshop";
  for (const option of $("breakpoint").querySelectorAll("[data-paired]")) option.disabled = !paired;
  if (m.kind === "webshop") $("breakpoint").querySelector('[value="arm"]').disabled = true;
  if ($("breakpoint").selectedOptions[0]?.disabled) $("breakpoint").value = "model";
  $("stop").disabled = !canControl || state.busy;
  $("terminate").hidden = ["webshop","websearch"].includes(m.kind);
  $("terminate").disabled = !run.managed || terminal.has(run.status) || state.busy;
  if (state.tab === "manifest") renderManifest();
}

function renderEta(run) {
  const eta = estimateFinish(run, state.events, Date.now(), state.benchmark);
  const label = $("run-eta");
  const waiting=run.search?.workers?.some(w=>w.operation===retryTitle && !run.search?.recoveries?.[w.id]
    && !state.searchRetries.get("Task "+w.id)?.recovered);
  if (waiting && !terminal.has(run.status)) {
    label.hidden=true;
    delete label.dataset.time;
    return;
  }
  label.hidden = !eta || terminal.has(run.status);
  if (label.hidden) return;
  const finish = new Date(eta.finish);
  const time = eta.state==="estimating" ? "Estimating" : eta.state==="finishing" ? "Finalizing" :
    `${finish.toDateString()===new Date().toDateString() ? "" : finish.toLocaleDateString("en-US",{month:"short",day:"numeric"})+" "}${clockLabel(finish)}`;
  const minutes = Math.ceil(eta.remaining/60000);
  label.title = Number.isFinite(minutes) ? (minutes < 1 ? "Under a minute" : `About ${minutes} min remaining`) : "";
  if (label.dataset.time===time) return;
  label.dataset.time=time;
  label.replaceChildren(icon("clock"), node("span","Est. finish"),node("strong",time));
}
function showTab(tab) {
  setDrawer(false);
  if(tab!=="debug"&&state.tab==="debug") searchDebugger.clear();
  state.tab = tab;
  const url = new URL(location.href);
  if (tab !== "results") url.searchParams.set("view", tab);
  else url.searchParams.delete("view");
  if (url.href !== location.href) history.replaceState(null, "", url);
  for (const id of views) {
    $(id).hidden = id !== tab;
    $(`${id}-tab`).classList.toggle("selected", id === tab);
    $(`${id}-tab`).setAttribute("aria-pressed", String(id === tab));
  }
  if (tab === "outcomes") renderOutcomes(info());
  if (tab === "debug") void searchDebugger.refresh(info());
  if (tab === "manifest") renderManifest();
  if (tab === "files") void refreshFiles().catch((error) => notice(error.message));
  if (tab === "timeline") {renderEvents(); selectVisibleEvent();}
  if (tab === "memory") void memoryReplay.refresh(info());
  if (tab === "results") {
    renderResults();
    void refreshResults();
  }
}

function selectRun(run) {
  if (state.selected === run) return;
  notice("");
  state.generation += 1;
  state.selected = run;
  state.cursor = 0;
  state.eventsCaughtUp=false;
  state.events = [];
  state.searchRetries.clear();
  state.scoreIndex.clear();
  state.matrixKey = "";
  state.caseFilter = "";
  state.caseSelection = null;
  state.graph = null;
  state.questionCache = new Map();
  state.actionLabels = new Map();
  state.taskLimit = 24;
  state.fileLimit = 40;
  $("filter-files").value="";
  state.eventLimit = 100;
  state.inspectionKey = null;
  state.files = [];
  state.file = null;
  state.page = null;
  state.detail = null;
  state.detailSequence = null;
  state.raw = false;
  state.fileListKey = "";
  state.resultData = null;
  state.resultLoading = false;
  state.benchmark = null;
  state.pcmsBaseline = null;
  state.searchCosts = new Map();
  state.workers.clear();
  $("file-list").replaceChildren();
  $("follow").checked = true;
  $("search").value = "";
  $("kind").value = "";
  renderDetail();
  renderFile();
  renderHeader();
  renderRuns();
  const params = new URLSearchParams({run});
  const previous = new URLSearchParams(location.search);
  const requested = previous.get("run") === run ? previous.get("view") : null;
  if (previous.get("run") === run) {
    for (const key of ["filter","case","turn","q","kind","memory","step","concept","record","layer","passage","artifact","event","ledger",
      "graph","find","asof","space","lookup","browse",...debugKeys]) {
      if (previous.has(key)) params.set(key,previous.get(key));
    }
    const value = k=>params.get(k);
    $("filter-files").value=value("ledger") || "";
    if (["miss","mixed","blocked","timeout","partial"].includes(value("filter"))) state.caseFilter=value("filter");
    if (/^\d+$/.test(value("case")) && /^\d+$/.test(value("turn"))) {
      state.caseSelection = {id:Number(value("case")),turn:Math.max(0,Number(value("turn"))-1)};
    }
    $("search").value=value("q") || "";
    $("kind").value=value("kind") || "";
    if ($("kind").selectedIndex<0) $("kind").value="";
    if ($("search").value || $("kind").value || value("event")) $("follow").checked=false;
  }
  if (run === comparisonRun) {
    for (const baseline of baselineRuns) params.append("baseline", baseline);
  }
  history.replaceState(null, "", `?${params}`);
  const selected = info();
  const restore = views.includes(requested) && !$(requested + "-tab").hidden;
  showTab(restore ? requested : selected?.manifest.benchmark || ["webshop","websearch"].includes(selected?.manifest.kind)
    || terminal.has(selected?.status) ? "results" :
    selected?.timeline || selected?.managed ? "timeline" : "files");
  if (!state.polling) void sync();
}

function eventLabel(event) {
  const scope = event.scope || {};
  return [event.condition || scope.group, event.mode || scope.operation,
    typeof event.turn === "number" ? `turn ${event.turn + 1}` : scope.turn, event.evidence_id].filter(Boolean).join(" · ");
}

function visibleEvents() {
  const query = $("search").value.trim().toLowerCase();
  const kind = $("kind").value;
  if (/^#\d+$/.test(query)) return state.events.filter(e => e.seq === Number(query.slice(1)) && (!kind || e.kind === kind));
  return state.events.filter((event) => (!kind || event.kind === kind) &&
    `${event.seq} ${event.title} ${event.kind} ${eventLabel(event)}`.toLowerCase().includes(query));
}

function selectVisibleEvent() {
  const events=visibleEvents(), wanted=Number(new URLSearchParams(location.search).get("event"));
  const valid=events.some(e=>e.seq===state.detailSequence);
  const event=events.find(e=>e.seq===wanted) || events.at(-1);
  if (!event) {
    state.detail=null;
    state.detailSequence=null;
    renderDetail();
  } else if(!valid || $("follow").checked || wanted && wanted!==state.detailSequence) {
    void selectEvent(event);
  }
}
function filterEvents() {
  $("follow").checked=false;
  state.eventLimit=100;
  setParameters({q:$("search").value,kind:$("kind").value,event:null});
  renderEvents();
  selectVisibleEvent();
  $("events").scrollTop=$("events").scrollHeight;
}
function renderEvents(added = 0) {
  const list=$("events"),scroll=list.scrollTop;
  const filtered=visibleEvents(), following=$("follow").checked;
  const first=!following && added && list.dataset.run===state.selected && list.querySelector(".event");
  const anchor=first?filtered.findIndex(e=>String(e.seq)===first.dataset.seq):-1;
  const requested=Number(new URLSearchParams(location.search).get("event"));
  const at=!following && requested ? filtered.findIndex(e=>e.seq===requested) : -1;
  const bottom=Math.max(0,filtered.length-state.eventLimit);
  const start=anchor>=0 ? anchor : at>=0 && at<bottom ? Math.max(0,at-12) : bottom;
  const visible=filtered.slice(start,start+state.eventLimit);
  const fragment=document.createDocumentFragment();
  function extend(text,offset) {
    const more=button(text,()=>{
      const initial=visible[0]?.seq;
      const limit=filtered.length-start+offset;
      state.eventLimit=Math.max(state.eventLimit,limit);
      if(!offset) setParameters({event:null});
      $("follow").checked=false;
      renderEvents();
      const entry=list.querySelector('[data-seq="'+initial+'"]');
      if(entry)list.scrollTop+=entry.getBoundingClientRect().top-list.getBoundingClientRect().top-50;
    },"show-more");
    fragment.append(more);
  }
  if (start>0) extend("Show earlier events",100);
  for(const event of visible) {
    const item = button("", () => {
      $("follow").checked = false;
      setParameters({event:event.seq});
      void selectEvent(event);
    }, "event");
    item.dataset.seq=event.seq;
    item.classList.toggle("active",event.seq===state.detailSequence);
    const title=node("span","","event-line");
    title.append(node("strong",event.title),node("span","#"+event.seq,"sequence"));
    const meta=node("span","","event-meta");
    const tag=node("span",event.kind,"event-tag");
    tag.dataset.kind=event.kind;
    meta.append(tag,...runMetadata(...eventLabel(event).split(" · ")), node("time", event.at ? clockLabel(event.at,true) : "", "event-time"));
    item.append(title,meta,icon("right"));
    fragment.append(item);
  }
  if(start+visible.length<filtered.length) extend("Show newer events",0);
  if(!visible.length) fragment.append(node("p",state.events.length?"No matching events.":"Recorded events will appear here.","empty-list"));
  list.replaceChildren(fragment);
  list.dataset.run=state.selected ?? "";
  list.scrollTop=following ? list.scrollHeight : scroll;
  $("event-count").textContent=`${visible.length} of ${filtered.length.toLocaleString()} events`;
  const usage=state.events.filter(e=>e.kind==="usage");
  const tokens=usage.reduce((a,e)=>a+(e.tokens||0),0);
  const billed=usage.filter(e=>typeof e.cost==="number");
  const cost=billed.reduce((a,e)=>a+e.cost,0);
  const billing=billed.length?rubles(cost)+(billed.length===usage.length?"":" known"):"";
  $("metrics").replaceChildren(...(usage.length?runMetadata(usage.length.toLocaleString()+" requests",tokens.toLocaleString()+" tokens",billing):[]));
}
async function selectEvent(event) {
  const generation = state.generation;
  state.detailSequence = event.seq;
  for (const item of $("events").querySelectorAll(".event")) item.classList.toggle("active", Number(item.dataset.seq) === event.seq);
  try {
    const detail = await get("event", {run: state.selected, offset: event.offset});
    if (generation !== state.generation || state.detailSequence !== event.seq) return;
    state.detail = detail;
    renderDetail();
    clearNotice("event");
  } catch (error) {
    if (generation === state.generation && state.detailSequence === event.seq) {
      notice(error.message, "event");
    }
  }
}

function block(label, value, collapsible = false) {
  const section = node("section", "", "detail-block");
  const body = node("pre", typeof value === "string" ? value : pretty(value));
  if (collapsible) {
    const disclosure = node("details");
    disclosure.append(node("summary", label), body);
    section.append(disclosure);
  } else section.append(node("h4", label), body);
  return section;
}

function fieldList(entries) {
  const list = node("dl", "", "field-list");
  for (const [label, value] of entries) {
    const text = value == null ? "—" : typeof value === "object" ? JSON.stringify(value) : String(value);
    list.append(node("dt", label), node("dd", text));
  }
  return list;
}

function fieldName(key) {
  const label = key.replaceAll("_", " ");
  return label.charAt(0).toUpperCase() + label.slice(1);
}

function extractionCards(memories) {
  const section = node("section", "", "detail-block");
  section.append(node("h4", `Extracted memories (${memories.length})`));
  for (const memory of memories) {
    const card = node("div", "", "memory-card");
    const status = node("span", memory.status, "pill");
    status.dataset.status = memory.status === "confirmed" ? "complete" : "paused";
    const metadata = node("div", "", "memory-meta");
    metadata.append(status, node("code", memory.id));
    card.append(metadata, node("p", memory.text));
    const scope = [memory.concepts?.join(" · "), memory.table && `Row: ${memory.table} / ${memory.row}`, `Source: ${memory.source}`].filter(Boolean);
    card.append(node("div", scope.join("  |  "), "subtle"));
    section.append(card);
  }
  return section;
}

function renderDetail() {
  const target = $("detail");
  const entry = state.detail;
  $("raw").hidden = $("copy-event").hidden = !entry;
  $("detail-title").textContent = entry ? `#${entry.seq}  ${entry.title}` : "Event inspector";
  target.classList.toggle("empty", !entry);
  if (!entry) {
    target.textContent = "Select an event to inspect its full contents.";
    return;
  }
  $("raw").textContent = state.raw ? "Structured view" : "Raw JSON";
  $("raw").setAttribute("aria-pressed", String(state.raw));
  const meta=node("div","","detail-meta event-meta");
  meta.append(...runMetadata(entry.kind,new Date(entry.at).toLocaleString()));
  target.replaceChildren(meta);
  if (state.raw) {
    target.append(block("Event", entry));
    return;
  }
  const data = entry.data;
  const links = node("div", "", "linked");
  for (const key of ["request", "action", "candidate", "checkpoint"]) {
    if (typeof data[key] !== "number") continue;
    const event = state.events.find((row) => row.seq === data[key]);
    if (event) links.append(button(`${key} #${data[key]}`, () => { $("follow").checked = false; void selectEvent(event); }));
  }
  if (links.childElementCount) target.append(links);
  if (entry.kind === "prompt" && Array.isArray(data.payload?.messages)) {
    const {messages, ...settings} = data.payload;
    for (const message of messages) target.append(block(message.role, message.content));
    target.append(block("Model request parameters", settings), block("Scope", data.scope));
  } else if (entry.kind === "response" && data.response?.choices?.[0]?.message) {
    const response = data.response;
    const message = response.choices[0].message;
    if (message.content) target.append(block("Model output", message.content));
    if (message.reasoning_content || message.reasoning) target.append(block("Provider-returned reasoning", message.reasoning_content || message.reasoning, true));
    target.append(block("Full response", response, true));
  } else {
    const emphasized = ["observation", "context", "error", "memories", "aliases", "scope", "evidence", "environment", "catalog", "current_rows",
      "ranked_candidates", "packing_decisions", "nodes", "summaries", "raw_context", "stored_context"];
    const remainder = {...data};
    for (const key of emphasized) {
      if (!(key in remainder)) continue;
      const value = remainder[key];
      if (key === "memories" && Array.isArray(value)) target.append(extractionCards(value));
      else if (value !== null) target.append(block(key.replaceAll("_", " "), value,
        ["environment", "catalog", "current_rows", "ranked_candidates", "packing_decisions", "nodes", "summaries", "raw_context", "stored_context"].includes(key)));
      delete remainder[key];
    }
    const fields = Object.entries(remainder);
    if (fields.length && fields.every(([,v]) => v == null || (typeof v !== "object" && String(v).length < 120))) {
      target.append(fieldList(fields.map(([key,v]) => [fieldName(key),v])));
    } else if (fields.length) target.append(block("Details", remainder));
  }
}

function indexScores(index, events) {
  for (const e of events) {
    if (!Number.isInteger(e.turn)) continue;
    const task = e.condition + "/" + e.turn;
    const product = "Bundle " + e.bundle + "/" + e.turn;
    if (e.title === "Search question started") index.set("start:" + task,e);
    if (e.title === "Question scored") index.set(task,e);
    if (e.title === "Task blocked by provider, checkpoint retained") index.set("block:" + task,e);
    if (e.bundle != null && (!e.condition || e.condition === "pcms")) {
      if (e.title === "Product session started") index.set("start:" + product,e);
      if (e.title === "Product scored") index.set(product,e);
    }
  }
}

async function refreshEvents() {
  if (!state.selected || !info()?.timeline) return;
  const generation = state.generation;
  const run = state.selected;
  const completed = terminal.has(info().status);
  const search = info().manifest.kind === "websearch";
  let batch;
  let added = 0;
  do {
    batch = await get("events", {run, after: state.cursor});
    if (generation !== state.generation) return;
    state.cursor = batch.next;
    state.events.push(...batch.events);
    indexScores(state.scoreIndex,batch.events);
    if (search) trackSearchRetries(state.searchRetries, batch.events);
    added += batch.events.length;
  } while ((completed || (search && added < 20000)) && batch.events.length === 200);
  state.eventsCaughtUp=batch.events.length<200;
  if (!added) return;
  renderEta(info());
  if (state.tab === "results" && state.resultData) renderResults();
  if (state.tab === "timeline") renderEvents(added);
  if (state.tab === "timeline") selectVisibleEvent();
}

function formatBytes(bytes) {
  return bytes < 1024 ? `${bytes} B` : `${(bytes / 1024).toFixed(1)} KB`;
}

function renderFiles() {
  const key = JSON.stringify([state.file, state.files, state.fileLimit, $("filter-files").value]);
  if (key === state.fileListKey) return;
  state.fileListKey = key;
  $("file-count").textContent = state.files.length.toLocaleString() + " files";
  const fragment = document.createDocumentFragment();
  const search=$("filter-files").value.trim().toLowerCase();
  const matches=state.files.filter(file=>file.path.toLowerCase().includes(search));
  for (const file of matches.slice(0,state.fileLimit)) {
    const item = button("", () => { void selectFile(file.path); }, `artifact${file.path === state.file ? " active" : ""}`);
    item.title = file.path;
    const parts = file.path.split("/");
    const name = parts.pop();
    item.append(node("strong", name === "@worker.log" ? "Worker console log" : name),
                node("span", parts.join("/"), "artifact-path"), node("span",formatBytes(file.bytes),"artifact-size"),icon("right"));
    fragment.append(item);
  }
  if (!matches.length) fragment.append(node("p", search?"No matching files.":"Recorded files will appear here.", "empty-list"));
  if(matches.length>state.fileLimit)fragment.append(button("Show more",()=>{state.fileLimit+=40;renderFiles()},"show-more"));
  $("file-list").replaceChildren(fragment);
}

function renderFile() {
  const page = state.page;
  const detail = $("file-detail");
  $("file-title").textContent = state.file === "@worker.log" ? "Worker console log" :
    state.file?.split("/").pop() || "Artifact inspector";
  $("older").hidden = !page || page.start === 0;
  $("latest").hidden = !page || state.latestPage;
  $("copy-file").hidden = !page;
  detail.classList.toggle("empty", !page);
  if (!page) { detail.textContent = "Select an artifact to inspect its contents."; return; }
  let content = page.text;
  if (page.start === 0 && page.end === page.size && state.file.endsWith(".json")) {
    try { content = pretty(JSON.parse(content)); } catch { /* The writer may still be finishing. */ }
  }
  const meta=node("div","","detail-meta event-meta");
  meta.append(...runMetadata(state.file.includes("/")?state.file:null, page.size===page.end && !page.start ?
    formatBytes(page.size):`Bytes ${page.start.toLocaleString()}–${page.end.toLocaleString()} of ${page.size.toLocaleString()}`));
  detail.replaceChildren(meta,node("pre",content,"file-text"));
}

async function selectFile(path, end) {
  const generation = state.generation;
  state.file = path;
  setParameters({artifact:path});
  state.latestPage = end === undefined;
  renderFiles();
  try {
    const parameters = {run: state.selected, path};
    if (end !== undefined) parameters.end = end;
    const page = await get("file", parameters);
    if (generation !== state.generation || path !== state.file) return;
    state.page = page;
    renderFile();
  } catch (error) { notice(error.message); }
}

async function refreshFiles() {
  if (!state.selected) return;
  const generation = state.generation;
  const files = await get("files", {run: state.selected});
  if (generation !== state.generation) return;
  state.files = files;
  renderFiles();
  if (!state.file) {
    const first = [new URLSearchParams(location.search).get("artifact"),"results.jsonl", "model_calls.jsonl", "manifest.json", "@worker.log"].find((path) => files.some((f) => f.path === path));
    if (first) await selectFile(first);
  } else if (state.latestPage && files.find((file) => file.path === state.file)?.bytes !== state.page?.size) {
    await selectFile(state.file);
  }
}

function renderManifest() {
  const run = info();
  if (!run) return;
  const target = $("manifest");
  const m = run.manifest;
  const consoleState = {
    id: run.id, managed: run.managed, status: run.status, checkpoint: run.checkpoint, command: run.command, exit_code: run.exit_code,
  };
  // Keep the user's disclosures and text selection intact during polling.
  const key = JSON.stringify([run.id, m]);
  if (target.manifestKey !== key) {
    const config = node("div", "", "settings-main");
    const side = node("aside", "", "settings-side");
    config.append(node("h3", "Configuration"));
    const fields = [];
    for (const [key,label] of [["model","Model"],["route","Provider route"],
      ["actor_protocol","Actor protocol"],["search","Search"],["embedding_model","Embedding model"],
      ["jev_model","Jev model"],["pcms_read_mode","Memory retrieval"],["memory_tokens","Memory tokens"],
      ["max_steps","Step limit"],["workers","Workers"],["actor_thinking","Actor thinking"],
      ["actor_output_limit","Actor output limit"],["temperature","Temperature"],["seed","Seed"],
      ["total_tasks","Tasks"],["total_questions","Questions"]]) {
      if (m[key] == null) continue;
      fields.push([label, key === "route" && Array.isArray(m.route.only) ? m.route.only.join(", ") :
        typeof m[key] === "boolean" ? m[key]?"On":"Off" : m[key]]);
    }
    if (fields.length) config.append(fieldList(fields));
    config.append(block("Run manifest (JSON)", m, true));
    side.append(node("h3","Run details"), node("div","","console-details"));
    for (const key of ["hypothesis","expected_results","evaluation"]) {
      if (typeof m[key] === "string") side.append(node("h4",fieldName(key)), node("p",m[key]));
    }
    target.replaceChildren(config, side);
    target.manifestKey = key;
    target.scrollTop = 0;
  }
  const live = target.querySelector(".console-details");
  const latest = JSON.stringify(consoleState);
  if (live.stateKey !== latest) {
    const detail = block("Console state (JSON)", consoleState, true);
    detail.querySelector("details").open = !!live.querySelector("details[open]");
    live.replaceChildren(fieldList([["Run ID",run.id]]), detail);
    live.stateKey = latest;
  }
}

function summarizeUsage(records) {
  const totals = {};
  for (const key of ["input_tokens", "output_tokens", "total_tokens", "cost_rub"]) {
    const known = records.map((record) => record[key]).filter(Number.isFinite);
    totals[key] = {sum: known.reduce((sum, value) => sum + value, 0), known: known.length};
  }
  return {requests: records.length, failures: records.filter((record) => record.request_status === "failed").length,
    memoryCalls: records.filter((record) => record.operation === "extraction").length, totals};
}

async function artifactText(run, path) {
  const pages = [];
  let end;
  do {
    const query = {run, path};
    if (end !== undefined) query.end = end;
    const page = await get("file", query);
    // The file API pages by byte position. If the boundary cut a UTF-8
    // character, include its continuation bytes at the end of the prior page.
    const split=page.start && page.text.match(/^\uFFFD{1,3}/)?.[0].length || 0;
    pages.push(page.text.slice(split));
    end = page.start+split;
  } while (end > 0);
  return pages.reverse().join("");
}

function recordedRows(text) {
  const lines = text.trim().split(/\r?\n/).filter(Boolean);
  const rows = [];
  let incomplete = 0;
  for (const line of lines) {
    try { rows.push(JSON.parse(line)); } catch { incomplete += 1; }
  }
  return {rows, incomplete};
}

async function refreshResults() {
  const selected = info();
  if (selected?.manifest.benchmark || ["webshop","websearch"].includes(selected?.manifest.kind)) return;
  if (!selected || !terminal.has(selected.status) || state.resultData || state.resultLoading) return;
  const run = selected.id;
  const generation = state.generation;
  state.resultLoading = true;
  try {
    const artifacts = new Set((await get("files", {run})).map((file) => file.path));
    const load = async (path) => artifacts.has(path) ? artifactText(run, path) : "";
    const arms = selected.manifest.conditions || ["mage", "mage_plus_concepts", "pcms"].filter((arm) =>
      artifacts.has(`${arm}/result.json`) || artifacts.has(`${arm}/usage.jsonl`));
    const armData = await Promise.all(arms.map(async (arm) => {
      const [result, usage] = await Promise.all([load(`${arm}/result.json`), load(`${arm}/usage.jsonl`)]);
      return {arm, result: result ? JSON.parse(result) : null, usage: recordedRows(usage)};
    }));
    const [diagnostics, usage] = arms.length ? ["", ""] : await Promise.all([load("results.jsonl"), load("usage.jsonl")]);
    if (generation !== state.generation) return;
    state.resultData = {arms: armData, diagnostics: recordedRows(diagnostics), usage: recordedRows(usage)};
    if (state.tab === "results") renderResults();
  } catch (error) {
    if (generation === state.generation && state.tab === "results") {
      $("results").replaceChildren(node("p", `Could not load results. ${error.message}`, "error"),
        button("Try again", () => { void refreshResults(); }));
    }
  } finally {
    if (generation === state.generation) state.resultLoading = false;
  }
}

function resultTable(headers, rows) {
  const wrapper = node("div", "", "result-table");
  const table = node("table");
  const heading = node("tr");
  for (const label of headers) {
    const cell = node("th", label);
    cell.scope = "col";
    heading.append(cell);
  }
  table.createTHead().append(heading);
  const body = table.createTBody();
  for (const [label, ...values] of rows) {
    const row = body.insertRow();
    const cell = node("th", label);
    cell.scope = "row";
    row.append(cell);
    for (const value of values) row.insertCell().append(value);
  }
  wrapper.append(table);
  return wrapper;
}

function displayTotal(usage, key) {
  const {sum, known} = usage.totals[key];
  if (!known) return "—";
  const value = key === "cost_rub" ? `${sum.toFixed(2)} RUB` : sum.toLocaleString();
  return known < usage.requests ? `${value} known (${usage.requests - known} unknown)` : value;
}

function usageRows(summaries) {
  return [
    ["Model requests", ...summaries.map((row) => row.requests.toLocaleString())],
    ["Memory model requests", ...summaries.map((row) => row.memoryCalls.toLocaleString())],
    ["Failed requests", ...summaries.map((row) => row.failures.toLocaleString())],
    ...[["Input tokens", "input_tokens"], ["Output tokens", "output_tokens"],
      ["Total tokens", "total_tokens"], ["Billed cost", "cost_rub"]].map(([label, key]) =>
      [label, ...summaries.map((row) => displayTotal(row, key))]),
  ];
}

function armElapsed(arm) {
  const events = state.events.filter((event) => event.condition === arm);
  const start = events.find((event) => event.title === "Comparison arm started");
  const end = events.find((event) => event.title === "Comparison arm scored");
  if (!start || !end) return "—";
  const seconds = Math.round((eventTime(end) - eventTime(start)) / 1000);
  const hours = Math.floor(seconds / 3600);
  return `${hours ? `${hours}h ` : ""}${Math.floor(seconds / 60) % 60}m ${seconds % 60}s`;
}

function updateWorker(worker, events) {
  for (const event of events) {
    if (event.seq <= worker.sequence) continue;
    worker.sequence = event.seq;
    worker.at = event.at;
    const data = event.data || {};
    const retryCode = event.title === "Retrying transient Polza failure" && /HTTP (429|499|503)\b/.exec(data.error || "");
    if (retryCode) {
      worker.lastProviderRetry = {code: retryCode[1], at: event.at, retryAt: Date.parse(event.at) + data.delay_seconds * 1000};
    }
    if (event.title === "Comparison arm started") worker.arm = data.condition;
    if (event.title === "Traveler turn ended" || event.title === "PCMS traveler turn ended") {
      worker.completed.add(`${data.condition}:${data.turn}`);
    }
    if (event.title === "Paused at checkpoint") worker.activity = "Paused";
    else if (event.title === "Continued from checkpoint") worker.activity = data.operation || "Resuming";
    else if (event.kind === "transport" && data.status === "streaming") worker.activity = "Receiving model response";
    else if (event.kind === "checkpoint") {
      worker.activity = event.title === "Send model request" && data.scope?.operation === "extraction" ?
        "Waiting for memory model" : event.title === "Send model request" ? "Waiting for model" : event.title;
    }
  }
}

async function refreshWorkers(run, groups) {
  const active = groups.filter((group) => group.status === "running" && group.path);
  const previous = state.workers;
  const workers = await Promise.all(active.map(async (group) => {
    const worker = previous.get(group.path) || {offset: 0, sequence: 0, completed: new Set()};
    const pages = [];
    let end;
    let size;
    try {
      do {
        const query = {run, path: `${group.path}/timeline.jsonl`};
        if (end !== undefined) query.end = end;
        const page = await get("file", query);
        size ??= page.size;
        pages.push(page.text);
        end = page.start;
      } while (end > 0 && end >= worker.offset);
      const content = pages.reverse().join("");
      const completeLines = content.slice(0, content.lastIndexOf("\n") + 1);
      updateWorker(worker, recordedRows(completeLines).rows);
      // Revisit the last page next poll if the final line was still being written.
      if (content.endsWith("\n")) worker.offset = size;
    } catch {
      // A worker can be listed before it creates its timeline.
    }
    return [group.path, worker];
  }));
  if (state.selected === run) state.workers = new Map(workers);
}

function renderWorkerProgress(run, groups, view = $("worker-progress")) {
  if (!view) return;
  const active = groups.filter((group) => group.status === "running");
  view.hidden = !active.length;
  if (!active.length) return;
  const cards = active.map((group) => {
    const worker = state.workers.get(group.path);
    const completed = worker?.completed.size ?? 0;
    const max = group.travelers * (run.manifest.conditions?.length || 1);
    const card = node("article", "", "worker-card");
    const header = node("div", "", "worker-header");
    const label = `Group ${group.group}`;
    header.append(node("strong", label), node("span", `${completed} / ${max} travelers`));
    const bar = node("progress");
    bar.max = max;
    bar.value = completed;
    bar.setAttribute("aria-label", `${label} travelers completed`);
    const age = worker?.at ? Math.max(0, Math.floor((Date.now() - Date.parse(worker.at)) / 1000)) : null;
    const elapsed = age === null ? "" : age < 60 ? `${age}s ago` : `${Math.floor(age / 60)}m ago`;
    const arm = run.manifest.conditions?.length > 1 && worker?.arm ? worker.arm.toUpperCase() : "";
    const status=node("p","","event-meta");
    status.append(...runMetadata(arm,worker?.activity || "Starting",elapsed));
    card.append(header,bar,status);
    if (worker?.lastProviderRetry) {
      const outage = worker.lastProviderRetry;
      const next = outage.retryAt > Date.now() ? `, retry at ${new Date(outage.retryAt).toLocaleTimeString()}` : "";
      card.append(node("p", `Last Polza ${outage.code} at ${new Date(outage.at).toLocaleTimeString()}${next}`, "subtle"));
    }
    return card;
  });
  view.replaceChildren(node("h3", "Active workers"), ...cards);
}

// The headline always uses completed, scored items. Each cell represents a
// whole group or bundle, and opens an individual outcome for inspection.
function caseOverview(view,run,title,passed,scored) {
  const {rows,unit}=outcomeData(run,state.benchmark);
  if (!rows.length) return;
  const section=node("section","","case-summary");
  const heading=node("div","","section-title");
  const amount=node("div","","outcome-title");
  amount.append(node("h3",title));
  if (scored) amount.append(node("strong",percent(passed,scored)),node("span",`${passed} of ${scored} correct`,"subtle"));
  else amount.append(node("strong","Awaiting scores"));
  heading.append(amount,jumpButton("View outcomes",()=>showTab("outcomes")));
  section.append(heading);
  const links=node("div","","case-grid");
  const limit=Math.max(30,state.taskLimit);
  for(const row of rows.slice(0,limit)){
    const inspected=row.scores.findIndex(n=>n===0 || n===false);
    const turn=inspected<0?Math.max(0,Math.min(row.count-1,row.scores.filter(n=>n!=null).length)):inspected;
    const mark=button("",()=>inspectCase(row.id,turn),"case-link");
    const count=row.scores.filter(n=>n!=null).length;
    const name=unit+" "+row.id;
    const label=count?`${row.scores.filter(Boolean).length} of ${row.count} correct`:row.active?"In progress":"Pending";
    mark.title=`${name}, ${label}`;
    mark.dataset.key=unit+row.id;
    mark.setAttribute("aria-label",mark.title);
    mark.append(node("span",name));
    const cells=node("span","","case-cells");
    for(let i=0;i<row.count;i++)cells.append(node("span","","case-mark "+matrixCell(row,i)));
    mark.append(cells,icon("right"));
    links.append(mark);
  }
  section.append(links);
  if(rows.length>limit)section.append(button("Show more",()=>{state.taskLimit=limit+30;renderResults()},"show-more"));
  view.append(section);
}

function disclosure(key,title) {
  const container=node("details","","score-details");
  container.dataset.keep=key;
  container.append(node("summary",title));
  return container;
}

function renderBenchmarkResults(view, run) {
  if (run.manifest.error) view.append(node("p", run.manifest.error, "error"));
  const data = state.benchmark;
  if (!data) {
    view.append(node("div", "", "loading-panel"));
    return;
  }
  const workers = node("section", "", "worker-grid");
  workers.id = "worker-progress";
  view.append(workers);
  renderWorkerProgress(run, data.groups, workers);
  const arms = run.manifest.conditions;
  const totals=data.splits?.all?.arms?.pcms;
  if (totals) caseOverview(view,run,"Traveler accuracy",totals.travelers_passed,totals.travelers_scored);
  if (state.pcmsBaseline) {
    const passed = (values) => values.filter(Boolean).length;
    const format = (values) => values ? `${passed(values)} / ${values.length}` : "Unscored";
    const matchedPrevious = [];
    const matchedCurrent = [];
    const rows = data.groups.map((group) => {
      const previous = state.pcmsBaseline.get(group.group);
      const scores = group.status === "complete" ? group.pcms?.sub_successes : null;
      if (previous?.length && scores?.length === previous.length) {
        matchedPrevious.push(...previous);
        matchedCurrent.push(...scores);
        const change = passed(scores) - passed(previous);
        return [String(group.group), format(previous), format(scores), `${change > 0 ? "+" : ""}${change}`];
      }
      return [String(group.group), format(previous), format(scores), "—"];
    });
    view.append(node("h3", "Travelers passed by group"));
    if (matchedPrevious.length) {
      view.append(node("p", `On matched travelers, previous PCMS scored ${format(matchedPrevious)} and task-agnostic PCMS scored ${format(matchedCurrent)}.`, "subtle"));
    }
    view.append(resultTable(["Group", "Previous PCMS", "Task-agnostic PCMS", "Change"], rows));
  }
  let reference;
  if (arms.length===1 && arms[0]==="pcms") {
    reference=disclosure("published-travel","Published MAGE results on all 270 groups");
    const link=node("a","MAGE paper, Table 3");
    link.href="https://aclanthology.org/2026.emnlp-main.828.pdf#page=8";
    reference.append(resultTable(["Metric","Published MAGE"],[
      ["Fully solved groups","15.19%"],["Average group progress","53.51%"],["Tokens per group","1.978M"]
    ]),link);
  }
  if (run.manifest.partition === "repair-checks" && arms.length === 1 && arms[0] === "pcms") {
    const complete = data.groups.filter((group) => group.status === "complete" && group.pcms?.usage);
    const travelers = complete.reduce((total, group) => total + group.travelers, 0);
    if (travelers) {
      const billed = complete.reduce((total, group) => total + group.pcms.usage.cost_rub, 0);
      const projection = Math.round(billed / travelers * 1869).toLocaleString();
      view.append(node("p", `Estimated PCMS cost for the full release is ₽${projection} at the billed rate for ${travelers} travelers in ${complete.length} of 7 recheck groups. The rechecks were selected because they previously failed.`, "subtle"));
    }
  }
  const fraction = (numerator, denominator) => denominator ?
    `${numerator} / ${denominator} (${(100 * numerator / denominator).toFixed(1)}%)` : "—";
  const scope = { "repair-checks": "Seven-case rerun", selected: "Selected groups" }[run.manifest.partition] || "Full release";
  for (const [key, title] of Object.entries({all: scope, holdout: "Held-out groups", validation: "Validation", dev: "Development"})) {
    const split = data.splits?.[key];
    if (!split) continue;
    const values = (callback) => arms.map((arm) => split.arms?.[arm] ? callback(split.arms[arm]) : "—");
    if(key!=="all" && !split.planned) continue;
    const panel=key==="all"?view:disclosure("travel-"+key,title);
    if(panel!==view)view.append(panel);
    else panel.append(node("h3",title));
    const line=node("p","","run-facts");
    line.append(...runMetadata(`${split.paired} of ${split.planned} groups scored`,
      split.failed?`${split.failed} failed to complete`:"",
      split.provider_unscored?`${split.provider_unscored} unscored due to provider errors`:""));
    panel.append(line,
      resultTable(["Metric", ...arms.map((arm) => arm.toUpperCase())], [
        ["Fully solved groups", ...values((arm) => fraction(arm.groups_passed, split.paired))],
        ["Travelers solved", ...values((arm) => fraction(arm.travelers_passed, arm.travelers_scored))],
        ["Average group progress", ...values((arm) => arm.average_group_progress == null ? "—" :
          `${(100 * arm.average_group_progress).toFixed(2)}%`)],
        ["Model requests", ...values((arm) => arm.requests.toLocaleString())],
        ["Failed requests", ...values((arm) => arm.failed.toLocaleString())],
        ["Known tokens", ...values((arm) => arm.tokens.toLocaleString())],
        ["Known tokens per group", ...values((arm) => split.paired === split.planned && split.paired ?
          Math.round(arm.tokens / split.paired).toLocaleString() : "—")],
        ["Known billed cost", ...values((arm) => `₽${arm.cost_rub.toFixed(2)}`)],
        ["Requests with unknown cost", ...values((arm) => arm.unknown_cost.toLocaleString())],
      ]));
  }
  if(reference)view.append(reference);
  const attempted = data.groups.filter((group) => group.path);
  if (attempted.length) {
    const rows = attempted.map((group) => {
      const inspect = node("button", "Open trace");
      inspect.addEventListener("click", async () => {
        showTab("files");
        await refreshFiles();
        const path = `${group.path}/timeline.jsonl`;
        if (state.files.some((file) => file.path === path)) await selectFile(path);
      });
      return [String(group.group), group.partition, group.status, group.error || "—", inspect];
    });
    const files=disclosure("travel-traces","Group traces");
    files.append(resultTable(["Group", "Split", "Status", "Error", "Trace"], rows));
    view.append(files);
  }
}

async function refreshMageActivity(run, mage) {
  if (mage?.protocol !== "irreversible" || mage.status !== "running" || !mage.product) return;
  const key = [run.id, mage.bundle, mage.product].join("/");
  if (state.mageActivity?.key === key && Date.now() < state.mageActivity.refreshAt) return;
  async function artifact(path) {
    const response = await fetch(`/api/file?${new URLSearchParams({run: run.id, path: "mage/" + path})}`);
    if (response.status === 404) return "";
    if (!response.ok) throw new Error(`MAGE progress HTTP ${response.status}`);
    return (await response.json()).text;
  }
  const [log, control] = await Promise.all([
    artifact(`bundle-${mage.bundle}/task_${mage.bundle}_subtask_${mage.product - 1}.log`),
    artifact("control-state.json")
  ]);
  if (state.selected !== run.id) return;
  // Author logs number every actor step from zero, including Think, Store and Backtrace.
  const last = Array.from(log.matchAll(/^Agent [^\r\n]+ takes (\d+)-step Action:\s*\{\s*name:\s*([^\r\n]+)/gm)).pop();
  state.mageActivity = {key, step: last ? Number(last[1]) + 1 : 0, action: last?.[2].trim(),
    control: control ? JSON.parse(control) : {}, refreshAt: Date.now() + 1500};
}

function renderWebshopResults(view, run) {
  const data = run.webshop;
  if (!data) return;
  const gate = run.manifest.backpack_gate;
  if (gate) {
    view.append(node("h3", "Evidence-linked backpack for bundle " + gate.bundle));
    view.append(resultTable(["Product", "Replay outcome", "Restored actions"], gate.products.map(product => {
      const row = gate.results[product];
      return [String(product), row ? row.error || (row.passed ? "Correct" : row.purchase ? "Incorrect" : "No purchase") : "Pending",
        String(row?.restored_steps ?? "—")];
    })));
    view.append(node("p", gate.expected, "subtle"));
    return;
  }
  const mage = data.mage || (state.mageRun === run.id ? state.mageComparison : null);
  const total = run.manifest.products_per_bundle;
  const finished = data.bundles.flatMap(bundle => bundle.outcomes);
  const counts = run.manifest.product_counts || {};
  const expected = data.bundles.reduce((n, b) => n + (counts[b.id] ?? total), 0);
  const completed = data.bundles.filter(bundle => bundle.outcomes.length === total && (counts[bundle.id] ?? total) === total);
  const solved = completed.filter(bundle => bundle.outcomes.every(outcome => outcome.passed));
  if (!run.timeline && data.setup.message) view.append(node("p", data.setup.message, run.status === "failed" ? "error" : "subtle"));
  if (run.manifest.error) view.append(node("p", run.manifest.error, "error"));
  if (!run.timeline && data.catalog && data.catalog.bytes < data.catalog.total) {
    const bar = node("progress", "", "worker-bar");
    bar.max = data.catalog.total;
    bar.value = data.catalog.bytes;
    const pct = 100 * bar.value / bar.max;
    bar.setAttribute("aria-label", "Catalog download progress");
    view.append(node("p", `Catalog download at ${pct < 0.1 ? "<0.1" : pct.toFixed(1)}%`, "subtle"), bar);
  }
  const irreversible = mage?.protocol === "irreversible";
  if(finished.length)caseOverview(view,run,"Purchase accuracy",finished.filter(o=>o.passed).length,finished.length);
  const metrics = [
    ["Products evaluated", `${finished.length} / ${expected}`],
    ["Correct purchases", finished.length ? `${finished.filter(outcome => outcome.passed).length} / ${finished.length}` : "Awaiting scores"],
    ["Bundles solved", `${solved.length} / ${completed.length} completed`],
  ];
  if (irreversible) {
    const byBundle = Object.values(mage.rows).map(products => Object.values(products)
      .filter(product => product.first).map(product => product.first));
    const scored = byBundle.flat();
    const done = byBundle.filter(products => products.length === total);
    metrics[0].push(`${scored.length} / ${expected}`);
    metrics[1].push(scored.length ? `${scored.filter(p => p.passed).length} / ${scored.length}` : "Awaiting scores");
    metrics[2].push(`${done.filter(products => products.every(p => p.passed)).length} / ${done.length} completed`);
  }
  view.append(resultTable(irreversible ? ["Metric", "PCMS", "MAGE irreversible"] : ["Metric", "PCMS"], metrics));
  if (mage) {
    view.append(node("h3", "Matched WebShop products"));
    const location = mage.bundle ? ` on bundle ${mage.bundle}, product ${mage.product}` : "";
    const protocol = mage.protocol === "irreversible" ? "Each checkout is final. Later products inherit the committed purchases."
      : "Official scores appear after the bundle’s verification and replay finish.";
    view.append(node("p", `MAGE ${mage.status}${location}. ${protocol}`, "subtle"));
    if (mage.error) view.append(node("p", mage.error, "error"));
    const pairs = data.bundles.flatMap(b => b.outcomes.map(p => [p, mage.rows[b.id]?.[p.product]]));
    const comparisons = mage.protocol === "irreversible" ? [["Irreversible purchases", "first"]]
      : [["First checkout", "first"], ["Official final", "final"]];
    view.append(resultTable(["Comparison", "Matched products", "PCMS correct", "MAGE correct"],
      comparisons.map(([label, key]) => {
        const paired = pairs.filter(([, m]) => m?.[key]);
        return [label, String(paired.length), String(paired.filter(([p]) => p.passed).length),
          String(paired.filter(([, m]) => m[key].passed).length)];
      })));
  }
  if (run.manifest.additional_bundles) {
    const groups = [["Original two", run.manifest.pilot_bundles], ["Additional 13", run.manifest.additional_bundles]];
    view.append(resultTable(["Cohort", "Correct / scored products", "Solved / completed bundles"], groups.map(([label, ids]) => {
      const outcomes = data.bundles.filter(b => ids.includes(b.id)).flatMap(b => b.outcomes);
      return [label, `${outcomes.filter(o => o.passed).length} / ${outcomes.length}`,
        `${solved.filter(b => ids.includes(b.id)).length} / ${completed.filter(b => ids.includes(b.id)).length}`];
    })));
  }
  const cards = node("section", "", "worker-grid");
  const archived=disclosure("bundle-activity","Individual bundle results");
  const past=node("section","","worker-grid");
  for (const bundle of data.bundles) {
    const total = counts[bundle.id] ?? run.manifest.products_per_bundle;
    const card = node("article", "", "worker-card");
    card.dataset.readingAnchor = `bundle-${bundle.id}`;
    const header = node("div", "", "worker-header");
    const count = bundle.outcomes.length;
    let activity = count === total ? "Complete" : "Queued";
    if (count < total && bundle.progress.product) {
      activity = `Product ${bundle.progress.product}, step ${bundle.progress.step} of ${run.manifest.max_steps}`;
      if (run.checkpoint?.operation) activity += ` (${run.checkpoint.operation})`;
    }
    header.append(node("strong", `Bundle ${bundle.id}`), node("span", `${irreversible ? "PCMS " : ""}${count}/${total} products`));
    const bar = node("progress", "", "worker-bar");
    bar.max = total;
    bar.value = count;
    bar.setAttribute("aria-label", `Bundle ${bundle.id} product progress`);
    card.append(header, bar, node("p", activity, "subtle"));
    if (mage) {
      const observed = mage.rows[bundle.id] || {};
      if (irreversible) {
        const scored = Object.values(observed).filter(product => product.first).length;
        const active = mage.bundle === bundle.id && mage.status === "running";
        const live = state.mageActivity?.key === [run.id, bundle.id, mage.product].join("/") ? state.mageActivity : null;
        const progress = node("progress", "", "worker-bar mage-progress");
        progress.max = total;
        progress.value = scored;
        progress.setAttribute("aria-label", `MAGE bundle ${bundle.id} scored products`);
        card.append(node("p", `MAGE ${scored}/${total} products`), progress);
        if (active && !observed[mage.product]?.first) {
          const activity = live?.step ? `step ${live.step} of ${mage.max_steps} (${live.action})` : "Awaiting first action";
          const stepBar = node("progress", "", "worker-bar mage-progress");
          stepBar.max = mage.max_steps;
          stepBar.value = live?.step || 0;
          stepBar.setAttribute("aria-label", `MAGE product ${mage.product} action budget used`);
          const phase = live?.control.status === "paused" ? "Paused" : live?.control.operation;
          card.append(node("p", `Product ${mage.product}, ${activity}${phase ? ", " + phase : ""}`, "subtle"), stepBar);
        } else {
          const status = scored === total ? "Complete" : active ? `Product ${mage.product} scored`
            : mage.status === "running" ? "Queued" : mage.status;
          card.append(node("p", status, "subtle"));
        }
      }
      const rows = Array.from({length: total}, (_, index) => {
        const product = index + 1;
        const pcms = bundle.outcomes.find(item => item.product === product);
        const m = observed[product];
        const outcome = (passed, asin) => passed ? "Correct" : asin ? "Incorrect" : "No purchase";
        const row = [String(product), pcms ? outcome(pcms.passed, pcms.purchase) : "Pending",
          m?.first ? outcome(m.first.passed, m.first.asin) : "Pending"];
        if (mage.protocol !== "irreversible") row.push(m?.final ? (m.final.passed ? "Correct" : "Failed") : "Pending");
        return row;
      });
      const columns = mage.protocol === "irreversible" ? ["Product", "PCMS", "MAGE irreversible"]
        : ["Product", "PCMS", "MAGE first", "MAGE final"];
      card.append(resultTable(columns, rows));
    } else if (count) {
      card.append(resultTable(["Product", "Outcome"], bundle.outcomes.map(outcome => [
        String(outcome.product), outcome.passed ? "Correct" : outcome.purchase ? "Incorrect" : "No purchase",
      ])));
    }
    const livePCMS=!terminal.has(run.status) && count<total && bundle.progress.product;
    const liveMage=mage?.bundle===bundle.id && mage?.status==="running";
    if(livePCMS || liveMage || (!finished.length && !terminal.has(run.status)))cards.append(card);
    else if(count || mage?.rows?.[bundle.id])past.append(card);
  }
  if(cards.childElementCount)view.prepend(cards);
  if(past.childElementCount) {
    archived.append(past);
    view.append(archived);
  }
  if (finished.length) {
    const usage = summarizeUsage(state.events.filter(event => event.kind === "usage"));
    view.append(node("h3", "Run usage"), resultTable(["Metric", "Total"], usageRows([usage])));
  }
}

async function loadRetryDetails(run) {
  // The event list deliberately omits payloads. Fetch only the latest retry
  // record for each active worker, never the associated prompt or response.
  await Promise.all((run.search?.workers || []).map(async worker => {
    if (run.search.recoveries?.[worker.id]) return;
    const item = state.searchRetries.get("Task " + worker.id);
    if (!item || item.data || item.recovered) return;
    const row = await get("event", {run: run.id, offset: item.event.offset});
    if (row.seq === item.event.seq && row.title === retryTitle) item.data = row.data;
  }));
}

function renderSearchRetry(target, run, worker) {
  if (run.search?.recoveries?.[worker.id]) return false;
  const item = state.searchRetries.get("Task " + worker.id);
  if (!item || item.recovered || !item.data) return false;
  const {retry, delay_seconds: delay, error, operation} = item.data;
  const {due, remaining, elapsed} = retryClock(item.event.at, delay, Date.now());
  const time = at => new Date(at).toLocaleTimeString([], {hour12: false});
  const active = ["starting", "running", "resuming"].includes(run.status);
  const box = node("section", "", "retry-panel");
  const reason = error?.includes("TimeoutError") ? "Network timeout" : error;
  box.title=[operation,error,"Failed requests at "+item.history.map(time).join(", ")].filter(Boolean).join("\n");
  const next=active?(remaining>0?`Next attempt in ${remaining}s`:`Waiting ${elapsed}s for a response`):displayStatus(run);
  box.append(node("strong",`Polza retry ${retry}`), node("span",reason), node("span",next));
  if(active && remaining>0) {
    const meter=progressSegment("Retry wait elapsed",delay-remaining,delay);
    meter.title="Retry scheduled for "+time(due);
    box.append(meter);
  }
  target.append(box);
  return true;
}

const searchReference = [56.56, 37.90];
const percent = (n, d) => d ? (100 * n / d).toFixed(2) + "%" : "—";
const rubles = n => Number.isFinite(n) ? "₽" + n.toFixed(2) : "—";
const ratio = (a, b) => `${a ?? 0} / ${b ?? "—"}`;

function supportsOutcomes(m) {
  return m?.kind === "websearch" || (m?.kind === "webshop" && !m.backpack_gate)
    || Boolean(m?.benchmark && m.conditions?.includes("pcms"));
}

// Scope a drill-down to the exact event, including when a task was resumed
// and its score has fallen out of the default 800-event timeline window.
function openTrace(e) {
  $("follow").checked = false;
  $("kind").value = "";
  $("search").value = "#" + e.seq;
  state.raw = false;
  setParameters({q:$("search").value,kind:null,event:e.seq});
  showTab("timeline");
  $("events").firstElementChild?.focus({preventScroll:true});
}

function isActivity(e) {
  return ["action","error","score","control","run"].includes(e.kind)
    || ["Memory write committed","Packed actor context"].includes(e.title);
}

function searchActivity(events, limit = 8, groupRetries=false) {
  const recent=[];
  for(let i=events.length-1;i>=0;i--) {
    const e=events[i];
    if(!isActivity(e)) continue;
    const tail=recent.at(-1);
    if(groupRetries && e.title===retryTitle && tail?.title===e.title && tail.condition===e.condition && tail.turn===e.turn) {
      tail.attempts++;
      continue;
    }
    if(recent.length>=limit)break;
    recent.push(groupRetries?{...e,attempts:1}:e);
  }
  return recent;
}

function originalFinal(run, id) {
  if (!run.manifest.replay_from) return null;
  return state.runs.find(r=>r.id===run.manifest.replay_from)?.search?.taskRows?.find(row=>row.id === id)?.count || null;
}

function jumpButton(label, handler, key=label) {
  const jump=button(label,handler,"jump");
  jump.dataset.key=key;
  jump.append(icon("arrow"));
  return jump;
}
function inspectCase(id, turn) {
  state.caseSelection={id,turn};
  state.caseFilter="";
  setParameters({case:id,turn:turn+1,filter:null});
  showTab("outcomes");
  const side=$("outcomes").querySelector(".matrix-side");
  if (side && matchMedia("(max-width: 930px)").matches) side.scrollIntoView({block:"start"});
}
function activityRows(events,limit=6) {
  return searchActivity(events,limit,true);
}

function activityLabel(data) {
  const decision=data?.decision;
  const value=String(decision?.argument ?? "").trim();
  if (!value) return "";
  switch(decision.action) {
    case "search": return "Search for "+value;
    case "get_document": return "Open document "+value;
    case "recall": return "Recall "+value;
    case "finish": return "Submit answer";
    default: return "";
  }
}

function activityFeed(run) {
  const feed=node("aside","","activity");
  const heading=node("div","","section-title");
  const events=activityRows(state.events);
  if (!events.length) return null;
  const saved = terminal.has(run.status) || run.manifest.status === "blocked";
  heading.append(node("h3",saved ? "Recent activity" : "Live activity"),
    jumpButton("Timeline",()=>showTab("timeline")));
  feed.append(heading);
  for (const e of events) {
    const item=button("",()=>openTrace(e),"activity-event");
    item.dataset.key="event-"+e.seq;
    item.dataset.kind=e.kind;
    const when=node("time",clockLabel(e.at,true));
    when.dateTime=e.at;
    const title=e.title===retryTitle?(e.attempts>1?`${e.attempts} Polza retries`:"Polza retry"):
      e.title==="Packed actor context"?"Context packed":state.actionLabels.get(e.offset) || e.title;
    item.title=title;
    const turn=e.turn ?? e.scope?.turn;
    const scope = e.condition==="Task setup" ? "Retrieval check" : e.condition;
    const pos=originalFinal(run,Number(scope?.match(/^Task (\d+)$/)?.[1]));
    const more=pos?"Final question "+pos : Number.isInteger(turn)?"Question "+(turn+1):null;
    const meta=node("span","","feed-meta");
    meta.append(...runMetadata(scope,more),when);
    item.append(node("strong",title),meta,icon("right"));
    feed.append(item);
  }
  return feed;
}

// Fetch just the visible action labels, active question and verdict from this run.
async function loadOverviewEvidence(run) {
  const p=run?.search;
  if (!p) return;
  const labels=state.actionLabels;
  const actions=activityRows(state.events).filter(e=>e.kind==="action"&&!labels.has(e.offset));
  await Promise.all(actions.map(async e=>{
    try {
      const row=await get("event",{run:run.id,offset:e.offset});
      if (row.seq===e.seq) labels.set(e.offset,activityLabel(row.data));
    } catch { /* The trace title remains available. */ }
  }));
  if (run.id!==state.selected || run.manifest.total_tasks!==1) return;
  const w=p.workers?.find(x=>x.id!=="setup");
  const row=p.taskRows?.[0];
  const id=w?.id ?? row?.id;
  const turn=w?.turn ?? (row?.scores?.length || 0)-1;
  if (!Number.isInteger(turn) || turn<0) return;
  const key=`Task ${id}/${turn}`;
  const cache=state.questionCache;
  const entries=["start:"+key,key].map(k=>state.scoreIndex.get(k)).filter(e=>e && !cache.has(e.offset));
  if (row && row.scores.length===row.count) loadSearchKey();
  await Promise.all(entries.map(async e=>{
    try {
      const result=await get("event",{run:run.id,offset:e.offset});
      if (e.seq===result.seq) cache.set(e.offset,result.data);
    } catch { /* Missing detail must never hide current progress. */ }
  }));
}

// A reader can reuse rival searches without scheduling a pilot inside this run.
function pilotGate(m) {
  if (!m.rival_followup || !Array.isArray(m.first_wave) || m.first_wave.length !== 1 ||
      !Array.isArray(m.planned_ids) || !m.planned_ids.includes(m.first_wave[0]) ||
      typeof m.followup_unlocked !== "boolean") return null;
  return {id:m.first_wave[0], left:m.planned_ids.length-1, unlocked:m.followup_unlocked};
}

function gateNote(run) {
  const gate=pilotGate(run.manifest);
  if (!gate) return null;
  const text = node("p","","gate-note");
  if (gate.unlocked) {
    text.append(icon("check"),"Pilot passed. The rest of the tasks are unlocked.");
  } else {
    const count=gate.left;
    const scored=run.search?.tasks>0;
    const locked=scored ? (run.search.success ? "Verifying the pilot answer" :
      `The remaining ${count} tasks did not start because the pilot failed.`) :
      `${count} more tasks unlock if the final answer passes.`;
    text.append(icon("lock"),locked);
  }
  return text;
}

function progressSegment(label, current, max) {
  const meter=node("progress","","worker-bar");
  meter.max=max || 1;
  meter.value=Math.min(max,current || 0);
  meter.setAttribute("aria-label",label);
  return meter;
}
function workerStatus(run,w) {
  const retry=run.search?.recoveries?.[w.id] ? null : state.searchRetries.get("Task "+w.id);
  const retrying=w.operation===retryTitle && !retry?.recovered;
  const value=retrying?"Retrying Polza":w.operation===retryTitle?"Request recovered":w.operation;
  return node("span",value || "Starting",retrying?"operation retrying":"operation");
}
function workerLine(run,w) {
  const line=node("div","","worker-line");
  const pos=originalFinal(run,w.id), max=run.manifest.max_steps;
  const row=button("",()=>chooseGraphTask(w.id,w.turn),"worker-row");
  row.setAttribute("aria-pressed",state.graph?.id===w.id);
  row.title="Show memory graph for task "+w.id;
  row.dataset.key="worker-"+w.id;
  row.append(node("strong","Task "+w.id),node("span",run.manifest.replay_from ?
    (pos?"Final Q"+pos:"Final") : "Q"+(w.turn+1)+" of "+w.count),
    workerStatus(run,w),progressSegment("Actions for task "+w.id,w.step,max),
    node("span",`Step ${w.step || 0} of ${max}`),icon("right"));
  line.append(row);
  renderSearchRetry(line,run,w);
  return line;
}
function pilotView(run,w,row) {
  const p=run.search,m=run.manifest;
  const id=w?.id ?? row?.id ?? m.task_ids?.[0], count=w?.count ?? row?.count ?? m.total_questions;
  const complete=Boolean(row && row.scores.length===count);
  const block=p.blocked?.find(t=>t.id===id);
  const turn=w?.turn ?? block?.turn ?? (complete?count-1:Math.min(count-1,row?.scores.length||0));
  const key=`Task ${id}/${turn}`;
  const lookup=which=>state.questionCache.get(state.scoreIndex.get(which)?.offset);
  const question=lookup("start:"+key), result=lookup(key);
  const area=node("section","","pilot");
  const head=node("div","","section-title");
  head.append(node("h3","Task "+id),jumpButton(complete?"Review evidence":"View outcomes",()=>inspectCase(id,turn)));
  area.append(head);
  const title=node("div","","pilot-title");
  if (complete) {
    const passed=row.scores.at(-1);
    title.append(node("strong",passed?"Final answer correct":"Final answer incorrect",passed?"good":"bad"));
  } else {
    title.append(node("strong",m.replay_from?"Final question":"Question "+(turn+1)+" of "+count));
    if (w && (w.operation!==retryTitle || !state.searchRetries.get("Task "+w.id)?.data)) title.append(workerStatus(run,w));
    if (block) title.append(node("span","Blocked","retrying"));
  }
  area.append(title);
  if(!complete && !m.replay_from && count>1) {
    const strip=node("div","","question-track");
    strip.setAttribute("aria-label","Question progress");
    for(let i=0;i<count;i++){
      const label=i===count-1?"Final question":"Question "+(i+1);
      const done=i<(row?.scores.length||0);
      const active=!done && i===turn && Boolean(w);
      const bar=button("",()=>inspectCase(id,i),done?"done":active?"current":"queued");
      bar.title=label+", "+(done?"completed":active?"in progress":block?.turn===i?"blocked":"pending");
      bar.setAttribute("aria-label",bar.title);
      bar.dataset.key="q-"+i;
      strip.append(bar);
    }
    area.append(strip);
  }
  if(question?.query) {
    const questionText=button(question.query,()=>inspectCase(id,turn),"question-text");
    questionText.dataset.key="active-question";
    questionText.title="Inspect question "+(turn+1);
    area.append(questionText);
  }
  if(complete && result) {
    const gold=searchGold(m,row,turn,webSearchKey);
    answerComparison(area,result,"complete",gold);
  } else if (w) {
    const line=node("div","","step-progress");
    line.append(node("span","Step "+(w.step || 0)+" of "+m.max_steps),
      progressSegment("Question action budget",w.step,m.max_steps));
    area.append(line);
    renderSearchRetry(area,run,w);
  }
  const note=gateNote(run);
  if(note) area.append(note);
  return area;
}

// Read the committed task journal and index without changing either. Keep the two
// namespaces separate: a journal record is not a passage, nor is a mention an owner.
function spaceKey(value) {
  return String(value??"").normalize("NFKC").toLowerCase().replace(/ß/g,"ss").replace(/ς/g,"σ").trim().replace(/\s+/g," ");
}

function subspaceSnapshot(deltas=[],events=[],cutoff=Infinity) {
  const entries=new Map(), docs=new Map(), archive=new Map(), spaces=new Map();
  const inferred=new Map(), aliases=new Map(), hidden=new Map(), records=new Map(),retired=new Map();
  const references=new Map(), postings=new Map(), packed=new Map(), journal=new Map();
  const names=c=>[c,...(aliases.get(c)||[])].map(spaceKey);
  const add=(map,key,value)=>{
    if(!map.has(key)) map.set(key,new Set());
    map.get(key).add(value);
  };
  let through=0;
  for(const {session,memberships:patch} of deltas) {
    if(!session || !patch || session.turn>=cutoff) continue;
    const touched=new Set();
    through=session.turn+1;
    for(const [id,text] of Object.entries(session.docs||{})) docs.set(id,text);
    for(const [key,item] of Object.entries(session.entries||{})) {
      if(item.kind!=="source") {archive.set(key,item); continue;}
      entries.set(key,{...item,turns:[...(item.turns||[session.turn])],labels:new Set()});
      touched.add(key);
    }
    for(const doc of session.reopened||[]) for(const row of entries.values()) {
      if(String(row.docid)===String(doc)) row.turns.push(session.turn);
    }
    for(const [name,extra] of Object.entries(patch.aliases||{})) for(const a of extra) add(aliases,name,a);
    for(const [key,parts] of Object.entries(patch.inferred||{})) inferred.set(key,parts);
    for(const id of patch.retired||[]) {
      if(records.has(id))retired.set(id,records.get(id));
      for(const key of records.get(id)?.keys||[]) {
        references.get(key)?.delete(id);
        touched.add(key);
      }
      records.delete(id);
    }
    for(const [id,row] of Object.entries(patch.added||{})) {
      records.set(id,row);
      for(const key of row.keys) {add(references,key,id);touched.add(key);}
    }
    // Mirror MembershipIndex._replace, including the original owner cardinality
    // and permanent withdrawals when an explicit identity is later retired.
    for(const key of touched) {
      const confirmed=new Set([...(references.get(key)||[])].map(id=>records.get(id).subject).filter(Boolean).flatMap(names));
      if(!confirmed.size) continue;
      const owners=new Set((inferred.get(key)||[]).map(part=>part[1]).filter(Boolean));
      for(const owner of owners) if(owners.size===1 || names(owner).some(n=>confirmed.has(n))) add(hidden,key,owner);
    }
  }
  function bind(key,name,owner,id,kind) {
    if(!name || !entries.has(key)) return;
    if(!spaces.has(name)) spaces.set(name,{id:name,label:name,aliases:[...(aliases.get(name)||[])],passages:new Map()});
    const space=spaces.get(name);
    if(!space.passages.has(key)) space.passages.set(key,{owners:new Set(),records:new Set(),kinds:new Set()});
    const edge=space.passages.get(key);
    edge.kinds.add(kind);
    if(owner) edge.owners.add(owner);
    if(id) edge.records.add(id);
    entries.get(key).labels.add(name);
  }
  for(const [key,parts] of inferred) for(const [labels,owner] of parts) {
    if(!hidden.get(key)?.has(owner)) for(const name of labels) bind(key,name,owner,null,"inferred");
  }
  const catalog=new Set();
  for(const [id,row] of records) for(const name of row.concepts) {
    catalog.add(name);
    for(const key of row.keys) bind(key,name,row.subject,id,"record");
  }
  // MembershipIndex._update_mentions admits literal aliases of ACTIVE journal
  // concepts only. Do not equate two subspaces just because they share an alias.
  const text=new Map();
  for(const [key,row] of entries) {
    const normal=spaceKey(row.text);
    text.set(key,normal);
    for(const word of normal.match(/[\p{L}\p{N}_]+/gu)||[]) add(postings,word,key);
  }
  for(const c of catalog) for(const name of names(c)) {
    if(!name) continue;
    const word=name.match(/[\p{L}\p{N}_]+/u)?.[0];
    const candidates=word?(postings.get(word)||[]):text.keys();
    const literal=name.replace(/[.*+?^${}()|[\]\\]/g,"\\$&");
    const pattern=new RegExp("(?<![\\p{L}\\p{N}_])"+literal+"(?![\\p{L}\\p{N}_])","u");
    for(const key of candidates) if(pattern.test(text.get(key))) bind(key,c,null,null,"mention");
  }
  let current={}, journalAliases={},journalThrough=0;
  for(const {title,data:d} of events) {
    if(!d) continue;
    if(title==="Memory write committed") {
      const n=Number(d.evidence_id?.match(/^session-(\d+)$/)?.[1]);
      if(n>cutoff) continue;
      if(n)journalThrough=Math.max(journalThrough,n);
      for(const row of d.memories||[]) if(row.id) journal.set(row.id,row);
      current=d.current_rows||{};
      journalAliases=d.catalog?.aliases||{};
    }
    if(d.turn<cutoff && (title==="PCMS indexed intersections" || title==="Packed actor context")) {
      for(const key of d.selected||d.delivered_ids||[]) if(entries.has(key)) add(packed,key,d.turn);
    }
  }
  const directory=new Map();
  for(const [id,space] of spaces) directory.set(id,{...space,rows:[]});
  for(const row of journal.values()) {
    const replaced=row.table!=null && ["confirmed","withdrawn"].includes(row.status)
      && current[row.table]?.[row.row]?.id!==row.id;
    for(const id of row.concepts||[]) {
      if(!directory.has(id)) directory.set(id,{id,label:id,aliases:journalAliases[id]||[],passages:new Map(),rows:[]});
      directory.get(id).rows.push({...row,replaced});
    }
  }
  return {through,journalThrough,entries,spaces,directory,docs,archive,journal,packed,records,retired};
}

// Only recorded relationships within one task. Never infer links from shared words.
function buildTaskGraph(actions = [], events = [], deltas = [], snapshot = subspaceSnapshot(deltas,events)) {
  const questions = new Map(), queries = [], sources = new Map(), concepts = new Map();
  const ranks = {found:1, opened:2, packed:3, cited:4};
  const tidy = value => String(value ?? "").replace(/\s+/g," ").trim();
  const question = id => {
    if (!questions.has(id)) questions.set(id,{id,label:"",text:"",sources:new Map(),packed:new Set()});
    return questions.get(id);
  };
  function source(docid, text) {
    const id = String(docid ?? "");
    if (!id) return;
    if (!sources.has(id)) sources.set(id,{id,label:"Doc "+id,text:"",concepts:new Map()});
    const s = sources.get(id);
    if (typeof text === "string" && text) {
      const title = text.match(/^title:[ \t]*(.+)$/im)?.[1];
      if (title) s.label = tidy(title);
      const sample = tidy(text.slice(0,2000).replace(/^---\s*\r?\n[\s\S]*?\r?\n---\s*/,"")).slice(0,500);
      if (sample.length > s.text.length) s.text = sample;
    }
    return s;
  }
  function connect(q, id, type, text) {
    const s = source(id,text);
    if (s && !(ranks[q.sources.get(s.id)] >= ranks[type])) q.sources.set(s.id,type);
  }
  const {entries,spaces}=snapshot;
  for(const {session} of deltas) {
    if(!session)continue;
    const q=question(session.turn);
    for(const [id,text] of Object.entries(session.docs||{})) connect(q,id,"opened",text);
    for(const id of session.reopened||[]) connect(q,id,"opened");
  }
  const origin = key => entries.get(key)?.docid ?? String(key).match(/^([^:]+):\d+$/)?.[1];
  function attach(id, key, labels, text) {
    const s = source(id);
    if (!s) return;
    for (const name of labels || []) {
      if (!name) continue;
      if (!concepts.has(name)) concepts.set(name,{id:name,label:name,owner:false});
      if (!s.concepts.has(name)) s.concepts.set(name,{ids:[],text:""});
      const edge = s.concepts.get(name);
      if (key && !edge.ids.includes(key)) edge.ids.push(key);
      if (!edge.text && text) edge.text = tidy(text).slice(0,500);
    }
  }
  const owners=new Set();
  for(const [name,space] of spaces) for(const [key,edge] of space.passages) {
    attach(origin(key),key,[name],entries.get(key)?.text);
    for(const owner of edge.owners) owners.add(owner);
  }
  for(const owner of owners) if(concepts.has(owner)) concepts.get(owner).owner=true;
  const steps = new Map();
  for (const row of actions) {
    const a = row?.data ?? row;
    if (Number.isInteger(a?.turn) && Number.isInteger(a.step)) steps.set(a.turn+":"+a.step,a);
  }
  for (const [id,{turn,decision:d,observation:o}] of steps) {
    const q = question(turn);
    if (d?.action === "search" && Array.isArray(o)) {
      const query = {id,turn,label:tidy(d.argument),sources:new Map()};
      queries.push(query);
      for (const hit of o) {
        connect(q,hit.docid,"found",hit.snippet);
        if (hit.docid != null) query.sources.set(String(hit.docid),"found");
      }
    } else if (d?.action === "get_document" && o?.docid != null && !o.error) {
      connect(q,o.docid,"opened",o.text);
    } else if (d?.action === "finish" && o?.submitted) {
      q.label = tidy(d.argument);
      for (const c of d.citations || []) connect(q,c.docid,"cited",c.quote);
    }
  }
  for (const event of events) {
    const d = event?.data || {};
    if (!entries.size && event.title === "Memory write committed") {
      for (const m of d.memories || []) {
        const match = m.text?.match(/^Document (\S+?):\s+([\s\S]+)/);
        if (match) attach(match[1],null,m.concepts,match[2]);
      }
    }
    if (!Number.isInteger(d.turn)) continue;
    const q = question(d.turn);
    if (event.title === "Search question started") q.text = d.query || "";
    if (event.title === "Question scored") {
      q.label = tidy(d.answer);
      for (const c of d.citations || []) connect(q,c.docid,"cited",c.quote);
    }
    if (event.title === "Historical evidence retrieved") {
      const recall={id:"recall-"+d.turn+"-"+d.step,turn:d.turn,label:tidy(d.focus),sources:new Map()};
      for (const hit of Object.values(d.hits || {})) {
        if ((hit.kind === "source" || hit.kind === "lead") && hit.docid!=null) {
          connect(q,hit.docid,"found",hit.text);
          recall.sources.set(String(hit.docid),"found");
        }
      }
      if(recall.sources.size) queries.push(recall);
    }
    if (event.title === "Packed actor context" || event.title === "PCMS indexed intersections") {
      for (const key of d.selected || d.delivered_ids || []) {
        q.packed.add(key);
        connect(q,origin(key),"packed",entries.get(key)?.text);
      }
      if (!entries.size) for (const g of d.groups || []) {
        for (const pool of [g.candidates?.entities,g.verified]) {
          for (const members of Object.values(pool?.memberships || {})) {
            for (const [name,row] of Object.entries(members)) {
              for (const key of row.support || []) attach(origin(key),key,[name]);
            }
          }
        }
      }
    }
  }
  return {questions:[...questions.values()].sort((a,b)=>a.id-b.id), queries,
    sources:[...sources.values()], concepts:[...concepts.values()], ...snapshot};
}

// The diagram is an inspector. Its only inputs are the selected task's recorded events,
// actions and committed index changes. No evaluator, reference data or model calls.
function graphTasks(run) {
  const {workers=[], taskRows=[], blocked=[]}=run.search || {};
  const tasks=new Map();
  for(const w of workers) if(Number.isInteger(w.id)) {
    tasks.set(w.id,{id:w.id,turn:w.turn ?? 0,active:true,step:w.step,operation:w.operation});
  }
  for(const t of blocked) tasks.set(t.id,{id:t.id,turn:t.turn,blocked:true});
  for(const t of taskRows) if(!tasks.has(t.id) && t.scores?.length) {
    tasks.set(t.id,{id:t.id,turn:t.scores.length-1,done:t.scores.length===t.count});
  }
  return [...tasks.values()];
}

function prepareTaskGraph(run) {
  const tasks=graphTasks(run);
  if(!tasks.length) { state.graph=null; return; }
  const task=tasks.find(t=>t.id===state.caseSelection?.id) ||
    tasks.find(t=>t.id===state.graph?.id) ||
    tasks.filter(t=>t.active).sort((a,b)=>b.turn-a.turn || b.step-a.step)[0] || tasks[0];
  if(state.graph?.id!==task.id || state.graph.run!==run.id) {
    const params=new URLSearchParams(location.search);
    const mode=params.get("graph");
    const supported=run.manifest.online_protocol==="online-persistent-subspaces-v2";
    state.graph={id:task.id,run:run.id,offset:0,events:[],actions:[],deltas:new Map(),
      mode:mode==="searches"?"searches":mode==="concepts"||!supported?"concepts":"subspaces",
      nav:spaceNavigation(params),
      filter:params.get("find") || "", page:0, rightPage:0};
  }
  Object.assign(state.graph,{task,tasks,protocol:run.manifest.online_protocol,replay:!!run.manifest.replay_from});
}

function chooseGraphTask(id,turn) {
  if(state.graph?.id===id) return;
  state.caseSelection={id,turn};
  state.caseFilter="";
  setParameters({case:id,turn:turn+1,filter:null,find:null,space:null,asof:null,lookup:null,browse:null});
  state.graph=null;
  renderResults();
}

async function graphActions(g) {
  const path="task-"+g.id+"/actions.jsonl";
  // Read back to the last complete page boundary. Merge the overlapping rows
  // by sequence number, never by a JavaScript character offset.
  const chunks=[];
  let page;
  do {
    page=await get("file",{run:g.run,path,...(page?{end:page.start}:{})});
    chunks.unshift(page.text);
  } while(page.start && (!g.lastActionEnd || page.start>=g.lastActionEnd));
  const tail=chunks.join("");
  const first=page.start ? tail.indexOf("\n")+1 : 0;
  const rows=recordedRows(tail.slice(first,tail.lastIndexOf("\n")+1)).rows;
  if(!page.start) g.actions=rows;
  else for(const row of rows) if(row.seq>(g.actions.at(-1)?.seq ?? -1)) g.actions.push(row);
  if(tail.endsWith("\n")) g.lastActionEnd=page.size;
}

async function loadGraphTrace(g) {
  const path="task-"+g.id;
  const previous=g.events.length;
  let batch;
  do {
    batch=await get("memory",{run:g.run,case:path,after:g.offset});
    if(state.graph!==g) return;
    g.offset=batch.next;
    for(const e of batch.events) {
      if(["Search question started","Question scored","Persistent source index",
        "Memory write committed","PCMS indexed intersections","Packed actor context",
        "Historical evidence retrieved"].includes(e.title)) g.events.push(e);
    }
  } while(!batch.caught_up);
  const old=g.actions.length, indexes=g.deltas.size;
  const actionKey=[g.task.turn,g.task.step,g.task.done,g.task.blocked].join("/");
  if(g.actionKey!==actionKey || Date.now()>g.checkActionsAt) {
    try {
      await graphActions(g);
      g.actionKey=actionKey;
      g.checkActionsAt=Date.now()+15000;
    }
    catch(error) {
      // Replays may contain only memory events. A fresh worker may still be
      // waiting for its first action. Never hide a transport error as no data.
      if(error.status!==404 || g.actions.length) throw error;
    }
  }
  if(g.replay && !g.replayIndex && !g.events.some(e=>e.title==="PCMS indexed intersections")) {
    try {
      const indexed=await artifactText(g.run,path+"/indexed-recall.json");
      g.events.push({title:"PCMS indexed intersections",data:{...JSON.parse(indexed),turn:0}});
      g.replayIndex=true;
    } catch(error) {
      if(error.status!==404) throw error;
    }
  }
  if(g.protocol==="online-persistent-subspaces-v2") {
    for(const e of g.events) {
      if(e.title!=="Persistent source index" || !Number.isInteger(e.data.turn)) continue;
      const n=e.data.turn+1;
      if(g.deltas.has(n)) continue;
      const data=await artifactText(g.run,path+"/online-"+n+"/delta.json");
      if(state.graph!==g) return;
      const delta=JSON.parse(data);
      if(delta.session?.turn!==n-1 || !delta.memberships)throw new Error("Missing membership data after Q"+n);
      g.deltas.set(n,delta);
    }
  }
  if(!g.data || g.dirty || previous!==g.events.length || indexes!==g.deltas.size || old!==g.actions.length) {
    const deltas=[...g.deltas].sort(([a],[b])=>a-b);
    if(deltas.some(([turn],index)=>turn!==index+1))throw new Error("A memory checkpoint is missing");
    // An action can change the source graph without changing a single posting.
    const rebuild=g.dirty || indexes!==g.deltas.size || g.events.slice(previous).some(e=>
      ["Memory write committed","PCMS indexed intersections","Packed actor context"].includes(e.title));
    const source=deltas.map(([,d])=>d);
    if(rebuild || !g.snapshot)g.snapshot=subspaceSnapshot(source,g.events);
    g.data=buildTaskGraph(g.actions,g.events,source,g.snapshot);
    g.dirty=false;
    return true;
  }
  return false;
}

function refreshTaskGraph(panel,g) {
  if(!g) return;
  const {turn,step,operation,done,blocked}=g.task;
  const signature=JSON.stringify([turn,step,operation,done,blocked]);
  if(panel.dataset.task!==String(g.id)) {
    panel.dataset.task=g.id;
    drawTaskGraph(panel,g);
  }
  if(g.loading || (signature===g.signature && (!g.task.active || Date.now()<g.refreshAt))) return;
  g.loading=true;
  const current=()=>g===state.graph && state.selected===g.run && panel.isConnected;
  void loadGraphTrace(g).then(changed=>{
    if(!current()) return;
    const marker=g.nav.through?g.deltas.size+1:g.snapshot;
    const redraw=(g.mode==="subspaces"?g.marker!==marker:changed) || g.error || !g.signature;
    g.marker=marker;
    if(g.mode==="subspaces" && g.data)g.nav.scroll=panel.querySelector(".space-list")?.scrollTop||0;
    g.signature=signature;
    g.refreshAt=Date.now()+10000;
    g.error="";
    if(redraw)drawTaskGraph(panel,g);
  }).catch(error=>{
    if(!current()) return;
    g.dirty=true;
    g.error=error.message;
    g.signature=signature;
    g.refreshAt=Date.now()+10000;
    if(g.task.active && !g.data && !g.actions.length && !(step>1)) g.error="";
    drawTaskGraph(panel,g);
  }).finally(()=>{g.loading=false;});
}

// Page the sources first. The right column is limited to direct neighbors of
// the visible sources, so every line ends at a real, visible node.
function taskGraphPage(data, {mode,filter="",focus,page=0,rightPage=0}) {
  const searching=mode==="searches" || (!data.concepts.length && mode!=="concepts");
  const needle=filter.trim().toLowerCase();
  const matches=item=>item.label.toLowerCase().includes(needle) || String(item.id).toLowerCase().includes(needle);
  const links=new Map(data.sources.map(s=>[s.id,new Map()]));
  if(searching) {
    for(const query of data.queries) for(const id of query.sources.keys()) links.get(id)?.set(query.id,query);
  } else {
    for(const doc of data.sources) links.set(doc.id,doc.concepts);
  }
  const right=searching?data.queries:data.concepts;
  const allowed=new Set(right.filter(matches).map(r=>r.id));
  const strength={found:1,opened:2,packed:3,cited:4};
  const questions=data.questions;
  const selected=questions.find(q=>focus?.side==="question" && q.id===focus.id);
  const weight=new Map();
  const packed=new Set((selected?[selected]:questions).flatMap(q=>[...q.packed]));
  for(const q of questions) for(const [id,type] of q.sources) {
    if(selected && q!==selected) continue;
    const score=weight.get(id) || 0;
    const active=q===questions.at(-1) && type!=="found";
    weight.set(id,Math.max(score,(active?500:0)+strength[type]*100+q.id)+(type==="found"?0:1));
  }
  const docs=data.sources.filter(s=>{
    if(selected && !selected.sources.has(s.id)) return false;
    if(focus?.side==="right" && !links.get(s.id).has(focus.id)) return false;
    if(needle) return matches(s) || [...links.get(s.id).keys()].some(k=>allowed.has(k));
    return searching || s.concepts.size || weight.get(s.id)>=200;
  }).sort((a,b)=>(weight.get(b.id)||0)-(weight.get(a.id)||0));
  const start=Math.min(page,Math.max(0,Math.ceil(docs.length/6)-1))*6;
  const sources=docs.slice(start,start+6);
  const chosen=sources.find(s=>focus?.side==="source" && s.id===focus.id);
  const counts=new Map();
  for(const s of chosen?[chosen]:sources) for(const [key,edge] of links.get(s.id)) {
    if(!allowed.has(key) && !matches(s)) continue;
    const value=counts.get(key) || {docs:0,hits:0,packed:0};
    value.docs++;
    value.hits+=searching?edge.turn:edge.ids.length;
    if(!searching && edge.ids.some(k=>packed.has(k))) value.packed++;
    counts.set(key,value);
  }
  const related=right.filter(r=>counts.has(r.id));
  related.sort((a,b)=>{
    const x=counts.get(a.id),y=counts.get(b.id);
    if(focus?.side==="right") {
      if(a.id===focus.id) return -1;
      if(b.id===focus.id) return 1;
    }
    return y.packed-x.packed || Number(!!b.owner)-Number(!!a.owner) || y.docs-x.docs || y.hits-x.hits;
  });
  // Give each source a representative before one large document fills the page.
  if(!searching) {
    const first=new Set();
    if(focus?.side==="right") first.add(focus.id);
    for(const doc of chosen?[chosen]:sources) {
      const top=related.find(r=>doc.concepts.has(r.id));
      if(top) first.add(top.id);
    }
    related.sort((a,b)=>Number(first.has(b.id))-Number(first.has(a.id)));
  }
  const offset=Math.min(rightPage,Math.max(0,Math.ceil(related.length/7)-1))*7;
  const items=related.slice(offset,offset+7);
  const edges=[];
  for(const s of sources) {
    for(const q of questions) if(q.sources.has(s.id)) edges.push({side:"question",item:q,source:s,type:q.sources.get(s.id)});
    for(const r of items) if(links.get(s.id).has(r.id)) {
      const link=links.get(s.id).get(r.id);
      const key=!searching && link.ids.find(k=>packed.has(k));
      edges.push({side:"right",item:r,source:s,type:searching?"found":key?"packed":"indexed",link,key});
    }
  }
  return {questions,sources,items,edges,searching,start,offset,sourceCount:docs.length,itemCount:related.length};
}

// An edge always joins a concept to a specific witness. Two concepts in the
// same document are unrelated here unless they share a passage or a record.
function subspaceGraph(snapshot,selection) {
  const vertices=new Map(),edges=[];
  function vertex(type,id,label) {
    const key=type+":"+id;
    const v={key,type,id,label,links:[],x:0,y:0};
    vertices.set(key,v);
    return v;
  }
  function link(a,b,mention=false) {
    if(!a || !b) return;
    edges.push({a,b,mention});
    a.links.push(b); b.links.push(a);
  }
  for(const name of snapshot.directory.keys()) vertex("concept",name,name);
  for(const [key,row] of snapshot.entries) {
    const p=vertex("passage",key,key);
    for(const name of row.labels) {
      const edge=snapshot.spaces.get(name).passages.get(key);
      link(vertices.get("concept:"+name),p,edge.kinds.size===1 && edge.kinds.has("mention"));
    }
  }
  const active=new Set();
  for(const space of snapshot.directory.values()) for(const row of space.rows) {
    if(!row.replaced && row.status!=="withdrawn") active.add(row.id);
  }
  for(const id of active) {
    const row=snapshot.journal.get(id);
    const v=vertex("record",id,id);
    for(const name of new Set(row.concepts)) link(vertices.get("concept:"+name),v);
  }
  const center=vertices.get(selection);
  if(!center) return {vertices,edges};
  const nearby=new Set([center,...center.links]);
  if(center.type==="concept") for(const item of center.links) for(const other of item.links) nearby.add(other);
  for(const v of nearby) v.links=v.links.filter(o=>nearby.has(o));
  return {vertices:new Map([...nearby].map(v=>[v.key,v])),center,
    edges:edges.filter(({a,b})=>nearby.has(a) && nearby.has(b))};
}

// Layout is deterministic. Keep one-use labels on a ring around their witness,
// and relax only shared nodes and witnesses. Grid bins avoid quadratic work.
function layoutSpaces({vertices,edges,center},aspect) {
  const core=[], tau=Math.PI*2;
  for(const v of vertices.values()) {
    v.leaves=[];
    v.leaf=v!==center && v.type==="concept" && v.links.length===1;
    if(!v.leaf) core.push(v);
  }
  for(const v of vertices.values()) if(v.leaf) v.links[0].leaves.push(v);
  const links=edges.filter(({a,b})=>!a.leaf && !b.leaf);
  const reach=v=>v.leaves.length?Math.max(31,4.6*v.leaves.length):0;
  let index=0;
  const scale=Math.sqrt(Math.max(.6,Math.min(aspect,2.4)));
  for(const v of core) {
    v.radius=reach(v)+(v===center?38:v.type==="concept"?20:14);
    if(v===center) continue;
    const angle=index*2.39996323;
    const r=62*Math.sqrt(index++ + .6);
    v.x=r*Math.cos(angle)*scale; v.y=r*Math.sin(angle)/scale;
  }
  const size=Math.max(100,...core.map(v=>v.radius*2));
  for(let iter=0;iter<65;iter++) {
    const bins=new Map(), strength=(1-iter/65);
    for(const v of core) {
      v.dx=-v.x*.017*strength/scale;
      v.dy=-v.y*.017*strength*scale;
    }
    function pull(a,b,d,k) {
      const x=b.x-a.x,y=b.y-a.y,len=Math.hypot(x,y)||1;
      const t=(len-d)/len*k;
      a.dx+=x*t;a.dy+=y*t;b.dx-=x*t;b.dy-=y*t;
    }
    for(const {a,b} of links) {
      pull(a,b,a.radius+b.radius+26,.48*strength/Math.sqrt(Math.max(a.links.length,b.links.length)));
    }
    for(const v of core) {
      const x=Math.floor(v.x/size),y=Math.floor(v.y/size);
      for(let j=y-1;j<=y+1;j++) for(let i=x-1;i<=x+1;i++) {
        const bin=bins.get(i+":"+j);
        if(bin) for(const u of bin) {
          const min=v.radius+u.radius+3;
          if((u.x-v.x)**2+(u.y-v.y)**2<min*min) pull(v,u,min,.38);
        }
      }
      const k=x+":"+y;
      if(!bins.has(k)) bins.set(k,[]);
      bins.get(k).push(v);
    }
    for(const v of core) if(v!==center) {
      v.x+=v.dx;v.y+=v.dy;
    }
  }
  for(const v of core) {
    const direction=Math.atan2(v.y,v.x);
    const spread=v===center?tau:tau*(v.links.length>v.leaves.length? .84:1);
    v.leaves.forEach((leaf,i)=>{
      const angle=direction+spread*((i+.5)/v.leaves.length-.5);
      leaf.x=v.x+reach(v)*Math.cos(angle);
      leaf.y=v.y+reach(v)*Math.sin(angle);
    });
  }
  const nodes=[...vertices.values()];
  if(!nodes.length) return;
  const xs=nodes.map(v=>v.x),ys=nodes.map(v=>v.y);
  const cx=(Math.min(...xs)+Math.max(...xs))/2,cy=(Math.min(...ys)+Math.max(...ys))/2;
  for(const v of nodes) {v.x-=cx;v.y-=cy;}
  return {width:Math.max(...xs)-Math.min(...xs)+40,height:Math.max(...ys)-Math.min(...ys)+40};
}

function mountSpaceMap(host,graph,nav,open,preview) {
  const canvas=node("canvas"), hint=node("div","","space-hint"), zoom=node("div","","map-zoom");
  const ctx=canvas.getContext("2d");
  const {center,vertices,edges}=graph;
  const nodes=[...vertices.values()].sort((a,b)=>Number(b===center)-Number(a===center) ||
    Number(b.type==="concept")-Number(a.type==="concept") || b.links.length-a.links.length);
  canvas.setAttribute("aria-label","Concept map. Choose a node here or in the adjacent list.");
  canvas.setAttribute("role","img");
  hint.hidden=true;
  const p=nav.camera||{dx:0,dy:0,k:1};
  nav.camera=p;
  let w,h,unit,drag,hover,frame,layout;
  let labels=[];
  function invalidate() {
    if(!frame) frame=requestAnimationFrame(()=>{frame=null;paint();});
  }
  function paint() {
    if(!canvas.isConnected || !w || !h) return;
    const css=getComputedStyle(host);
    const color=n=>css.getPropertyValue("--"+n).trim();
    const palette={concept:color("line"),passage:color("green"),record:color("warning")};
    const bg=color("side"),ink=color("ink"),muted=color("muted"),soft=color("soft");
    const ratio=canvas.width/w;
    ctx.setTransform(ratio,0,0,ratio,0,0);
    ctx.clearRect(0,0,w,h);
    const k=unit*p.k;
    const focus=hover || vertices.get(preview.key);
    const highlight=focus && new Set([focus,...focus.links]);
    const results=preview.results;
    const dim=v=>highlight?!highlight.has(v):results && !results.has(v.key);
    const sparse=nodes.length<70;
    for(const v of nodes) {
      v.sx=w/2+p.dx+v.x*k;
      v.sy=h/2+p.dy+v.y*k;
      const base=Math.min(5,Math.max(1.05,Math.sqrt(k)*3.3));
      v.r=v===center?8:v===focus?6:v.leaf?base:base+Math.min(base*.75,v.links.length*.24);
    }
    function drawEdge({a,b,mention},lit) {
      if((a.sx<0 && b.sx<0)||(a.sy<0 && b.sy<0)||(a.sx>w && b.sx>w)||(a.sy>h && b.sy>h)) return;
      const main=a===center||b===center;
      ctx.globalAlpha=lit? .95:focus||results? .10:main? .82:sparse? .50:.34;
      ctx.lineWidth=lit?1.8:main?1.5:1;
      ctx.strokeStyle=lit||main?palette[b.type]:soft;
      if(mention)ctx.setLineDash([4,4]);
      ctx.beginPath();ctx.moveTo(a.sx,a.sy);ctx.lineTo(b.sx,b.sy);ctx.stroke();
      if(mention)ctx.setLineDash([]);
    }
    for(const e of edges) drawEdge(e,false);
    if(focus) for(const e of edges) if(e.a===focus || e.b===focus) drawEdge(e,true);
    const onscreen=nodes.filter(v=>v.sx>=-7&&v.sx<w+7&&v.sy>=-7&&v.sy<h+7);
    function mark(v) {
      const match=results?.has(v.key);
      const r=match?Math.max(4,v.r):v.r;
      ctx.globalAlpha=dim(v)? .23:1;
      ctx.fillStyle=palette[v.type];
      ctx.fillRect(v.sx-r,v.sy-r,2*r,2*r);
      if(v===focus || v===center || match) {
        ctx.strokeStyle=ink;ctx.lineWidth=1.5;
        ctx.strokeRect(v.sx-r-3,v.sy-r-3,2*r+6,2*r+6);
      }
    }
    for(const v of onscreen) if(v!==center && v!==focus)mark(v);
    if(center)mark(center);
    if(focus && focus!==center)mark(focus);
    labels=[];
    ctx.globalAlpha=1;
    // At overview scale identify the most connected subspaces. Only names
    // are culled for readability, all points and all links are still drawn.
    const overview=!sparse && !center && k<.9;
    const landmarks=overview?Math.max(3,Math.floor(w*h/47500)):0;
    const order=overview?onscreen:[...new Set([center,...(center?.links||[]),...onscreen])];
    for(const v of order) {
      if(labels.length>=(overview?landmarks:Math.ceil(w*h/6900)))break;
      if(!v || (results && !results.has(v.key)) || v.sx<0 || v.sy<0 || v.sx>w || v.sy>h)continue;
      if(overview && !results && (v.type!=="concept" || v.links.length<2))continue;
      const top=v===center;
      ctx.font=(top?"600 14px":"12px")+' "Segoe UI", system-ui, sans-serif';
      const max=Math.min(w*.53,top?230:151);
      let label=v.label;
      if(label.length>50) label=label.slice(0,48)+"…";
      while(label.length>4 && ctx.measureText(label).width>max) label=label.slice(0,-2)+"…";
      const tw=ctx.measureText(label).width+8,th=top?23:19,d=(v===focus?6:v.r)+6;
      const locations=[[v.sx+d,v.sy-th/2],[v.sx-d-tw,v.sy-th/2],
        [v.sx-tw/2,v.sy+d],[v.sx-tw/2,v.sy-d-th]];
      if(v.sx<w/2) locations.unshift(locations.splice(1,1)[0]);
      const gap=overview?24:3;
      const choice=locations.find(([x,y])=>x>=1 && x+tw<=w-1 && y>=1 && y+th<h &&
        !(x+tw>w-115 && y+th>h-34) &&
        !labels.some(box=>x<box.x+box.tw+gap && x+tw>box.x-gap && y<box.y+box.th+gap && y+th>box.y-gap) &&
        (top || overview || !onscreen.some(n=>n!==v && n.sx>x-4 && n.sx<x+tw+4 && n.sy>y-4 && n.sy<y+th+4)));
      if(!choice) continue;
      const [x,y]=choice;
      ctx.globalAlpha=.93;ctx.fillStyle=bg;ctx.fillRect(x,y,tw,th);
      ctx.globalAlpha=dim(v)? .45:1;ctx.fillStyle=top||v.type==="concept"?ink:muted;
      ctx.textBaseline="middle";ctx.fillText(label,x+4,y+th/2);
      labels.push({v,x,y,tw,th});
    }
  }
  function resize() {
    const width=host.clientWidth,height=host.clientHeight;
    if(!width || !height || !host.isConnected || (width===w&&height===h)) return;
    w=width; h=height;
    const dpi=Math.min(devicePixelRatio||1,2);
    canvas.width=Math.round(w*dpi);canvas.height=Math.round(h*dpi);
    layout=layout||layoutSpaces(graph,w/h);
    unit=Math.min((w-34)/layout.width,(h-40)/layout.height,2.7);
    paint();
  }
  function hit(x,y) {
    const label=labels.find(b=>x>=b.x&&x<=b.x+b.tw&&y>=b.y&&y<=b.y+b.th);
    if(label)return label.v;
    let dist=121,nearest=null;
    for(const v of nodes) {
      const d=(v.sx-x)**2+(v.sy-y)**2;
      if(d<dist) {dist=d;nearest=v;}
    }
    return nearest;
  }
  function mouseover(v,x,y) {
    if(hover!==v) {
      hover=v;
      canvas.style.cursor=v?"pointer":"grab";
      hint.hidden=!v;
      if(v) {
        const name=v.type==="passage"?"Passage "+v.label:v.type==="record"?"Record "+v.label:v.label;
        hint.replaceChildren(node("strong",name));
        if(v.type==="concept")hint.append(node("span",v.links.length+" "+(v.links.length===1?"link":"links")));
      }
      invalidate();
    }
    if(v) {
      hint.style.left=Math.max(0,Math.min(x+15,w-hint.offsetWidth-5))+"px";
      hint.style.top=(y+hint.offsetHeight+24<h?y+15:Math.max(0,y-hint.offsetHeight-12))+"px";
    }
  }
  function magnify(step,x=w/2,y=h/2) {
    const k=Math.max(.5,Math.min(48,p.k*step));
    p.dx=(p.dx-x+w/2)*k/p.k+x-w/2;
    p.dy=(p.dy-y+h/2)*k/p.k+y-h/2;
    p.k=k;
    mouseover(null); invalidate();
  }
  canvas.onpointerdown=e=>{
    if(e.button!==0 || !e.isPrimary) return;
    canvas.setPointerCapture(e.pointerId);
    drag={x:e.offsetX,y:e.offsetY,dx:p.dx,dy:p.dy,node:hit(e.offsetX,e.offsetY)};
    canvas.style.cursor="grabbing";
  };
  canvas.onpointermove=e=>{
    if(!drag) return mouseover(hit(e.offsetX,e.offsetY),e.offsetX,e.offsetY);
    const dx=e.offsetX-drag.x,dy=e.offsetY-drag.y;
    if(!drag.moved && Math.hypot(dx,dy)<4)return;
    drag.moved=true;
    p.dx=drag.dx+dx;p.dy=drag.dy+dy;
    mouseover(null);invalidate();
  };
  canvas.onpointerleave=()=>mouseover(null);
  canvas.onpointercancel=()=>{drag=null;mouseover(null);};
  canvas.onpointerup=e=>{
    if(!drag)return;
    const v=drag.node,click=!drag.moved;
    drag=null;
    canvas.style.cursor="grab";
    if(click && v)open(v.key);
  };
  canvas.addEventListener("wheel",e=>{
    if(!e.ctrlKey && !e.metaKey && !nav.expanded)return;
    e.preventDefault();
    magnify(Math.exp(-Math.sign(e.deltaY)*.18),e.offsetX,e.offsetY);
  },{passive:false});
  for(const [name,path,fn] of [
    ["Zoom out","M5 12h14",()=>magnify(1/1.45)],
    ["Zoom in","M5 12h14M12 5v14",()=>magnify(1.45)],
    ["Fit graph","M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5",()=>{Object.assign(p,{k:1,dx:0,dy:0});invalidate();}]
  ]) zoom.append(mapButton(name,path,fn));
  host.append(canvas,zoom,hint);
  const observer=new ResizeObserver(resize);
  observer.observe(host);
  const theme=new MutationObserver(invalidate);
  theme.observe(document.documentElement,{attributes:true,attributeFilter:["data-theme"]});
  preview.redraw=invalidate;
  return ()=>{observer.disconnect();theme.disconnect();if(frame)cancelAnimationFrame(frame);};
}

function mapButton(name,path,handler) {
  const b=button("",handler,"quiet");
  b.title=name;b.setAttribute("aria-label",name);b.dataset.key=name;
  const svg=svgNode("svg",{class:"icon",viewBox:"0 0 24 24","aria-hidden":"true"});
  svg.append(svgNode("path",{d:path}));
  b.append(svg);
  return b;
}

function spaceNavigation(params) {
  return {selection:params.get("space")||"",browse:params.get("browse")||"concepts",
    find:params.get("lookup")||"",through:Number(params.get("asof"))||0,
    trail:[],limit:60};
}

function drawSubspaces(body,panel,g,redraw) {
  const nav=g.nav;
  const commits=[...g.deltas.values()].sort((a,b)=>a.session.turn-b.session.turn);
  const latest=commits.at(-1)?.session.turn+1||0;
  const cutoff=nav.through>0 && nav.through<=latest?nav.through:latest;
  const snapshot=nav.through?subspaceSnapshot(commits,g.events,cutoff):g.data;
  const {directory,entries,docs,archive,journal,packed}=snapshot;
  const key=nav.selection;
  const current=key.slice(key.indexOf(":")+1);
  const space=key.startsWith("concept:") && directory.get(current);
  const passage=key.startsWith("passage:") && entries.get(current);
  const record=key.startsWith("record:") && journal.get(current);
  const selected=space || passage || record;
  const preview={};
  const frame=node("div","","space-frame"),main=node("div","","space-main");
  const map=node("div","","space-map"),inspector=node("section","","space-inspector");
  const toolbar=node("div","","space-toolbar"),tools=node("div","","space-nav");
  const list=node("div","","space-list");
  list.tabIndex=0;
  list.setAttribute("role","region");
  list.setAttribute("aria-label","Memory contents");
  function sync() {
    setParameters({case:g.id,turn:g.task.turn+1,graph:"subspaces",space:nav.selection,
      lookup:nav.find,browse:nav.browse==="concepts"?null:nav.browse,asof:nav.through||null,find:null});
  }
  function change(selection,reset=false) {
    if(reset)Object.assign(nav,{trail:[],find:"",browse:"concepts",limit:60});
    else if(nav.selection!==selection)nav.trail.push({selection:nav.selection,scroll:list.scrollTop,camera:nav.camera});
    Object.assign(nav,{selection,camera:null,scroll:0});
    sync();redraw();
  }
  function back() {
    const prev=nav.trail.pop() || {selection:"",camera:null,scroll:0};
    Object.assign(nav,prev);
    sync();redraw();
  }
  function open(id) {if(id!==key) change(id);}
  if(nav.trail.length || key) tools.append(mapButton("Back in graph","M19 12H5m7-7-7 7 7 7",back));
  if(key)tools.append(button("All memory",()=>change("",true),"jump"));
  const at=node("select");
  at.dataset.key="map-time";
  at.setAttribute("aria-label","Memory after question");
  for(const n of [0,...commits.map(d=>d.session.turn+1)]) {
    const opt=node("option",n?"After Q"+n:"Latest after Q"+latest);
    opt.value=n; opt.selected=n===nav.through;
    at.append(opt);
  }
  at.onchange=()=>{
    nav.through=Number(at.value);
    nav.trail=[]; nav.camera=null;nav.scroll=0;
    sync();redraw();
  };
  if(latest)tools.append(at);
  if(snapshot.journalThrough>snapshot.through) {
    const pending=node("span","Q"+snapshot.journalThrough+" journal only","subtle");
    pending.title="The journal write is saved. The passage index for this question has not committed yet.";
    tools.append(pending);
  }
  if(!key && latest && snapshot.journalThrough<=snapshot.through) {
    const count=node("span",docs.size+" "+(docs.size===1?"document":"documents"),"subtle");
    count.title="Documents committed to this task’s memory";
    tools.append(count);
  }
  const expand=mapButton(nav.expanded?"Exit full screen":"Full screen",
    nav.expanded?"M9 3v6H3m12-6v6h6M3 15h6v6m6 0v-6h6":"M4 10V4h6m4 0h6v6m0 4v6h-6m-4 0H4v-6",()=>{
      nav.expanded=!nav.expanded;
      panel.classList.toggle("map-full",nav.expanded);
      nav.scroll=list.scrollTop;
      redraw();
      panel.querySelector(".space-toolbar>button")?.focus({preventScroll:true});
    });
  toolbar.append(tools,expand);
  main.append(toolbar,map);
  const graph=subspaceGraph(snapshot,selected?key:"");
  const archived=record && !graph.center;
  const legend=node("div","","space-legend");
  function number(n,label) {return n.toLocaleString("en-US")+" "+label+(n===1?"":"s");}
  for(const [type,name] of [["concept","concept"],["passage","passage"],["record","record"]]) {
    const count=[...graph.vertices.values()].filter(v=>v.type===type).length;
    if(count && !archived)legend.append(node("span",number(count,name),type));
  }
  if(!archived && graph.edges.some(e=>e.mention))legend.append(node("span","Mention only","mention"));
  main.append(legend);
  const titleOf=id=>snapshot.docs.get(String(id))?.match(/^title:[ \t]*(.+)$/im)?.[1]?.trim() || "Document "+id;
  function link(label,id,cls="jump") {
    const b=button(label,()=>open(id),cls);
    b.dataset.key="go-"+id;
    b.onpointerenter=b.onfocus=()=>{preview.key=id;preview.redraw?.();};
    b.onpointerleave=b.onblur=()=>{preview.key=null;preview.redraw?.();};
    return b;
  }
  function tags(names,container) {
    const group=node("div","","space-links");
    for(const name of names) if(directory.has(name)) group.append(link(name,"concept:"+name));
    if(group.childElementCount)container.append(group);
  }
  function details(parent,name,text) {
    const d=node("details");
    d.append(node("summary",name),node("p",text,"space-text"));
    parent.append(d);
  }
  function passageInfo(id,entry,binding) {
    const item=node("article","","space-evidence");
    const head=node("div","","space-ref");
    if(passage) head.append(node("strong",titleOf(entry.docid)));
    else {
      const go=link(titleOf(entry.docid),"passage:"+id,"space-source");
      go.append(icon("right"));head.append(go);
    }
    const meta=node("div","","space-meta");
    meta.append(node("code",id),node("span",entry.turns.map(t=>"Q"+(t+1)).join(", ")));
    if(packed.has(id))meta.append(node("span","In prompt "+[...packed.get(id)].map(t=>"Q"+(t+1)).join(", "),"space-used"));
    item.append(head,meta);
    if(binding) {
      const kinds=binding.kinds;
      const text=kinds.has("record")?"Record link":kinds.has("inferred")?"Indexed":"Mention only";
      const identity=node("div","","space-owner");
      identity.append(node("span",text));
      for(const owner of binding.owners) {
        identity.append(node("span","Owner"),owner===space.id?node("strong",owner):link(owner,"concept:"+owner));
      }
      item.append(identity);
      if(binding.records.size) {
        const refs=node("div","","space-links");
        for(const ref of binding.records)if(journal.has(ref))refs.append(link("Record "+ref,"record:"+ref));
        if(refs.childElementCount)item.append(refs);
      }
    }
    item.append(node("p",entry.text,"space-text"));
    if(passage) {
      if(docs.has(String(entry.docid)))details(item,"Full document",docs.get(String(entry.docid)));
      item.append(node("h4",entry.labels.size?number(entry.labels.size,"linked concept"):"Unassigned passage"));
      for(const name of entry.labels) {
        const edge=directory.get(name).passages.get(id);
        const row=node("div","","space-binding");
        row.append(link(name,"concept:"+name));
        const owners=[...edge.owners];
        row.append(node("span",owners.length?"Owner "+owners.join(", "):
          edge.kinds.size===1&&edge.kinds.has("mention")?"Mention only":"No owner","subtle"));
        item.append(row);
      }
    } else {
      const related=[...entry.labels].filter(name=>name!==space.id);
      if(related.length) {
        const d=node("details");
        d.append(node("summary",number(related.length,"other concept")));
        tags(related,d);item.append(d);
      }
    }
    return item;
  }
  function recordInfo(row,replaced) {
    const item=node("article","","space-evidence");
    const title=record?node("strong",row.id):link(row.id,"record:"+row.id);
    const group=node("div","","space-meta");
    group.append(title,node("span",replaced?"Superseded":row.status || "Recorded"));
    item.append(group);
    if(row.table) {
      let field=row.row;
      try{const parsed=JSON.parse(row.row); if(Array.isArray(parsed))field=parsed.slice(1).join(", ");}catch{}
      item.append(node("strong",[row.table,field].filter(Boolean).join(" / ")));
    }
    if(row.subject)item.append(node("div","Owner "+row.subject,"subtle"));
    item.append(node("p",row.text,"space-text"));
    if(record) {
      tags(row.concepts,item);
      const active=snapshot.records.get(row.id);
      for(const id of (active||snapshot.retired.get(row.id))?.keys||[]) {
        item.append(link((active?"Passage ":"Former passage link ")+id,"passage:"+id));
      }
    }
    return item;
  }
  if(!selected && !key) {
    const controls=node("div","","space-filter"),input=node("input"),type=node("select");
    input.type="search";input.value=nav.find;input.dataset.key="lookup";
    input.setAttribute("aria-label","Search stored memory");
    type.setAttribute("aria-label","Browse memory");
    type.dataset.key="browse";
    const choices={concepts:"Concepts",passages:"Passages",unassigned:"Unassigned",records:"Records",
      decision:"Decisions",note:"Notes",lead:"Search hits"};
    for(const [value,name] of Object.entries(choices)) {
      const opt=node("option",name);opt.value=value;
      type.append(opt);
    }
    if(!Object.hasOwn(choices,nav.browse))nav.browse="concepts";
    type.value=nav.browse;
    const caption=node("div","","space-caption");
    controls.append(type,input);
    inspector.append(controls,caption);
    let matches=[];
    function appendMore() {
      const first=list.childElementCount;
      for(const [id,title,sub,kind,count] of matches.slice(first,nav.limit)) {
        if(kind==="archive") {
          const d=node("details","","space-event");
          d.append(node("summary",title),node("p",sub.text,"space-text"));
          for(const citation of sub.references||[])d.append(node("p","Document "+citation.docid+"  "+citation.quote,"space-text"));
          if(sub.docid && docs.has(String(sub.docid)))details(d,"Full document",docs.get(String(sub.docid)));
          list.append(d);
        } else {
          const row=link("",kind+":"+id,"space-row");
          const name=node("span",title);
          if(sub)name.append(node("small",sub));
          row.append(name);
          if(count!=null)row.append(node("span",String(count),"space-total"));
          row.append(icon("right"));list.append(row);
        }
      }
      if(matches.length>nav.limit) {
        const more=button("Show more",()=>{more.remove();nav.limit+=60;appendMore();},"show-more");
        list.append(more);
      }
    }
    function search() {
      const mode=nav.browse,term=spaceKey(nav.find);
      input.placeholder=mode==="concepts"?"Name or alias":"Text or ID";
      preview.key=null;
      const found=(...values)=>!term||values.some(v=>spaceKey(v).includes(term));
      matches=[];
      if(mode==="concepts") {
        for(const [id,c] of directory) if(found(id,...c.aliases)) {
          matches.push([id,id,c.passages.size?null:"Journal only","concept",c.passages.size]);
        }
        matches.sort((a,b)=>b[4]-a[4]||a[0].localeCompare(b[0]));
      } else if(mode==="passages" || mode==="unassigned") {
        for(const [id,row] of entries) if((mode!=="unassigned"||!row.labels.size)&&found(id,row.text,titleOf(row.docid))) {
          matches.push([id,id,row.text,"passage"]);
        }
      } else if(mode==="records") {
        for(const [id,row] of journal)if(found(id,row.text,...row.concepts)) matches.push([id,id,row.text,"record"]);
      } else {
        for(const [id,row] of archive) if(row.kind===mode && found(id,row.docid,row.text)) {
          const short="Q"+(row.turn+1)+(row.step?" step "+row.step:"")+(row.docid?"  Doc "+row.docid:"");
          matches.push([id,short+"  "+row.text.slice(0,55),row,"archive"]);
        }
      }
      preview.results=term || mode==="unassigned"?new Set(matches.filter(r=>r[3]!=="archive").map(r=>r[3]+":"+r[0])):null;
      if(matches[0]?.[3]==="archive")preview.results=null;
      preview.redraw?.();
      const summary=mode==="concepts" && !term ?
        snapshot.spaces.size.toLocaleString("en-US")+" indexed"+(directory.size>snapshot.spaces.size?
          ", "+(directory.size-snapshot.spaces.size)+" journal only":""):
        matches.length.toLocaleString("en-US")+" "+choices[mode].toLowerCase();
      caption.replaceChildren(node("span",summary));
      if(mode==="concepts")caption.append(node("span","Passages"));
      list.replaceChildren();list.scrollTop=0;appendMore();
      if(!matches.length)list.append(node("p",term?"No matches.":"Nothing stored here.","subtle"));
    }
    input.oninput=()=>{nav.find=input.value;nav.limit=60;sync();search();};
    type.onchange=()=>{nav.browse=type.value;input.value=nav.find="";nav.limit=60;sync();search();};
    input.onkeydown=e=>{if(e.key==="Enter")list.querySelector("button.space-row,summary")?.click();};
    search();
  } else if(space) {
    const title=node("div","","space-title");
    title.append(node("h4",space.label),node("span",[number(space.passages.size,"passage"),
      number(space.rows.length,"record")].join(", "),"subtle"));
    inspector.append(title);
    if(space.aliases.length)list.append(node("p","Aliases  "+space.aliases.join(", "),"subtle"));
    const priority=edge=>edge.records.size?0:edge.kinds.has("inferred")?1:2;
    const contents=[...space.passages].sort((a,b)=>priority(a[1])-priority(b[1])||
      a[0].localeCompare(b[0],"en",{numeric:true}));
    for(const [id,edge] of contents)list.append(passageInfo(id,entries.get(id),edge));
    if(space.rows.length) {
      list.append(node("h4","Journal"));
      for(const row of [...space.rows].reverse())list.append(recordInfo(row,row.replaced));
    }
  } else if(passage) {
    list.append(passageInfo(current,passage));
  } else if(record) {
    const replaced=directory.get(record.concepts[0])?.rows.find(r=>r.id===current)?.replaced;
    list.append(recordInfo(record,replaced));
  } else {
    list.append(node("p","This item is absent at this checkpoint."),button("Browse memory",()=>change("",true),"jump"));
  }
  inspector.append(list);
  frame.append(main,inspector);
  body.append(frame);
  if(archived)map.append(node("p","This record has no active links at this checkpoint.","subtle"));
  else if(graph.vertices.size)panel.releaseMap=mountSpaceMap(map,graph,nav,open,preview);
  else map.append(node("p",g.task.active?"Waiting for this task’s first memory write.":"No memory writes recorded for this task.","subtle"));
  return list;
}

function drawTaskGraph(panel,g) {
  const focused=panel.contains(document.activeElement)?document.activeElement:null;
  const redraw=()=>drawTaskGraph(panel,g);
  const body=node("div");
  const head=node("div","","section-title graph-header");
  const title=node("h3","Task "+g.id+" memory graph");
  const controls=node("div","","graph-tools");
  const mapMode=g.mode==="subspaces";
  const view=g.data && !mapMode && taskGraphPage(g.data,g);
  const supported=g.protocol==="online-persistent-subspaces-v2";
  panel.releaseMap?.();
  panel.releaseMap=null;
  panel.classList.toggle("map-full",!!(mapMode && g.nav.expanded));
  let contents;
  const task=g.task;
  const review=jumpButton("View answer",()=>inspectCase(g.id,g.focus?.side==="question"?g.focus.id:g.task.turn),"graph-outcome");
  if(supported || (view && g.data.concepts.length && g.data.queries.length)) {
    const tabs=node("div","","switches");
    const modes=supported?["subspaces","concepts","searches"]:["concepts","searches"];
    for(const k of modes) {
      const tab=button(k==="subspaces"?"Subspaces":k==="concepts"?"Sources":"Searches",()=>{
        g.mode=k;
        g.focus=null;
        g.filter="";
        g.page=g.rightPage=0;
        const saved=k==="subspaces"?g.nav:{};
        setParameters({graph:k,find:null,space:saved.selection,browse:saved.browse,
          lookup:saved.find,asof:saved.through||null,case:g.id,turn:g.task.turn+1});
        redraw();
      });
      tab.dataset.key="show-"+k;
      tab.setAttribute("aria-pressed",k===g.mode);
      tabs.append(tab);
    }
    controls.append(tabs);
  }
  if(view && (view.sources.length || g.filter)) {
    const input=node("input");
    input.type="search";
    input.placeholder="Find in graph";
    input.setAttribute("aria-label","Find a source, concept or search");
    input.dataset.key="graph-find";
    input.value=g.filter;
    input.oninput=()=>{
      g.filter=input.value;
      g.focus=null;
      g.page=g.rightPage=0;
      setParameters({find:g.filter||null,case:g.id,turn:g.task.turn+1});
      redraw();
    };
    controls.append(input);
  }
  head.append(title,controls);
  if(supportsDebugger(info().manifest))
    head.append(jumpButton("Debug",()=>debugQuestion(g.id,g.focus?.side==="question"?g.focus.id:g.task.turn),"graph-debug"));
  head.append(review);
  body.append(head);
  if(g.error) {
    const warning=node("p","Could not refresh this task’s evidence. ","warning");
    warning.title=g.error;
    warning.append(button("Retry",()=>{ g.signature=null; refreshTaskGraph(panel,g); },"jump"));
    body.append(warning);
  }
  if(mapMode && g.data) {
    contents=drawSubspaces(body,panel,g,redraw);
  } else if(!view || !view.sources.length) {
    const msg=g.filter?"No matching sources.":g.focus?"No linked sources yet.":
      g.data?(task.active?"Waiting for the first search result.":"No source links were recorded."):"";
    const blank=node("div",msg,"graph-blank");
    if(!g.data && !g.error) blank.setAttribute("aria-busy","true");
    if(g.focus) blank.append(button("Clear selection",()=>{g.focus=null;redraw();},"jump"));
    body.append(blank);
  } else drawTaskNetwork(body,g,view,redraw);
  // Preserve the actual input during edits, including caret and IME composition.
  if(focused?.type==="search" && panel.graphState===g && controls.querySelector("input")) {
    while(panel.childElementCount>1) panel.lastElementChild.remove();
    head.remove();
    panel.append(...body.childNodes);
    return;
  }
  panel.graphState=g;
  panel.replaceChildren(...body.childNodes);
  if(contents)contents.scrollTop=g.nav.scroll||0;
  if(focused?.dataset.key) {
    const next=[...panel.querySelectorAll("[data-key]")].find(b=>b.dataset.key===focused.dataset.key);
    next?.focus({preventScroll:true});
    if(next?.type==="search")next.setSelectionRange(focused.selectionStart,focused.selectionEnd);
  }
}

function drawTaskNetwork(body,g,v,redraw) {
  const {questions,sources,items,edges,searching}=v;
  const headings=node("div","","graph-headings");
  const network=node("div","","graph-network");
  const detail=node("div","","graph-detail");
  const legend=node("div","","graph-legend");
  const types={found:"Found",opened:"Opened",packed:"Prompt passage",cited:"Cited",indexed:"Indexed"};
  const labels={question:"Questions",source:"Sources",right:searching?"Searches":"Concepts"};
  const columns={question:questions,source:sources,right:items};
  const buttons=[], lines=[];
  function heading(side,start,total,size) {
    const col=node("div","","graph-column-title "+side);
    col.append(node("span",labels[side]));
    if(side==="question") col.title=labels[side];
    if(total>size) {
      const prev=button("",()=>move(-1)), next=button("",()=>move(1));
      function move(delta) {
        if(side==="source") {
          g.page=start/size+delta;
          g.rightPage=0;
          if(g.focus?.side==="source")g.focus=null;
        } else {
          g.rightPage=start/size+delta;
          if(g.focus?.side==="right")g.focus=null;
        }
        redraw();
      }
      prev.disabled=!start;
      next.disabled=start+size>=total;
      for(const b of [prev,next]) {
        b.title=(b===prev?"Previous ":"Next ")+labels[side].toLowerCase();
        b.setAttribute("aria-label",b.title);
        b.dataset.key=side+"-"+(b===prev?"prev":"next");
        b.append(icon("right"));
      }
      col.append(prev,node("span",(start+1)+"–"+Math.min(start+size,total)+" of "+total,"graph-range"),next);
    }
    headings.append(col);
  }
  heading("question");
  heading("source",v.start,v.sourceCount,6);
  heading("right",v.offset,v.itemCount,7);
  const lane=side=>{
    const svg=svgNode("svg",{viewBox:"0 0 100 100",preserveAspectRatio:"none","aria-hidden":"true"});
    for(const edge of edges.filter(e=>e.side===side)) {
      const left=side==="question";
      const y=100*(columns[side].indexOf(edge.item)+0.5)/columns[side].length;
      const center=100*(sources.indexOf(edge.source)+0.5)/sources.length;
      const line=svgNode("line",{x1:0,x2:100,y1:left?y:center,y2:left?center:y,class:edge.type});
      lines.push({edge,line});
      svg.append(line);
    }
    network.append(svg);
  };
  function point(side,item) {
    const q=side==="question";
    const name=q?"Q"+(item.id+1):item.label;
    const value=q?item.label || item.text:side==="source"?"Document "+item.id:"";
    const b=button("",()=>{
      if(side==="right" && !searching && g.data.directory.has(item.id) && g.protocol==="online-persistent-subspaces-v2") {
        g.mode="subspaces";
        g.nav=spaceNavigation(new URLSearchParams());
        g.nav.selection="concept:"+item.id;
        g.filter="";
        g.focus=null;
        setParameters({graph:g.mode,find:null,case:g.id,turn:g.task.turn+1,space:g.nav.selection,asof:null,lookup:null,browse:null});
        redraw();
        return;
      }
      const same=g.focus?.side===side && g.focus.id===item.id;
      if(searching && side==="right" && !same && g.mode!=="searches") {
        g.mode="searches";
        setParameters({graph:g.mode,case:g.id,turn:g.task.turn+1});
      }
      g.focus=same?null:{side,id:item.id};
      if(side!=="source")g.page=0;
      g.rightPage=0;
      redraw();
    },"graph-point");
    b.dataset.key=side+"-"+item.id;
    b.setAttribute("aria-pressed",g.focus?.side===side && g.focus.id===item.id);
    b.title=[name,value,q?item.text:null].filter(Boolean).join("\n");
    if(q) b.append(node("strong",name));
    b.append(node("span",q?value:name));
    b.onpointerenter=()=>highlight({side,id:item.id});
    b.onpointerleave=()=>highlight(g.focus);
    b.onfocus=()=>highlight({side,id:item.id});
    b.onblur=()=>highlight(g.focus);
    buttons.push({b,item,side});
    return b;
  }
  for(const [side,collection] of Object.entries(columns)) {
    if(side!=="question") lane(side==="source"?"question":"right");
    const col=node("div","","graph-column "+side);
    for(const item of collection) col.append(point(side,item));
    network.append(col);
  }
  const present=new Set(edges.map(e=>e.type));
  for(const [key,name] of Object.entries(types)) if(present.has(key)) legend.append(node("span",name,key));
  if(g.focus) legend.append(button("Clear selection",()=>{g.focus=null;g.page=g.rightPage=0;redraw();},"jump"));
  function highlight(choice) {
    const item=choice && columns[choice.side].find(p=>p.id===choice.id);
    const side=choice?.side;
    const primary=edges.filter(e=>side==="source"?e.source===item:e.side===side && e.item===item);
    const neighbors=new Set(primary.map(e=>e.source));
    const visible=new Set([item,...neighbors]);
    for(const {edge,line} of lines) {
      const lit=neighbors.has(edge.source) && (edge.side!==side || edge.item===item);
      if(lit) visible.add(edge.item);
      line.classList.toggle("dim",!!item&&!lit);
      line.classList.toggle("lit",lit);
    }
    for(const t of buttons) t.b.classList.toggle("dim",!!item&&!visible.has(t.item));
    const q=side==="question" && item || questions.at(-1);
    let name="Question "+((q?.id ?? g.task.turn)+1), text=q?.text;
    if(item && side==="source") {
      name="Document "+item.id;
      text=item.label+" — "+item.text;
    } else if(item && side==="right") {
      const edge=primary.find(e=>e.key) || primary[0];
      name=searching?"Q"+(item.turn+1)+(item.id.startsWith("recall-")?" recall":" search"):item.label;
      const key=edge?.key || edge?.link?.ids?.[0];
      text=searching?item.label:g.data.entries.get(key)?.text || edge?.link?.text || "";
      if(key) name+=" ("+key+")";
    }
    detail.classList.toggle("pinned",!!g.focus);
    detail.replaceChildren(node("strong",name),node("span",text || ""));
    detail.title=name+"\n"+(text||"");
  }
  highlight(g.focus);
  body.append(headings,network,legend,detail);
}
function searchScores(run) {
  const m=run.manifest,p=run.search||{};
  const group=node("section","","scoreboard");
  const head=node("div","","section-title");
  const amount=node("div","","outcome-title");
  amount.append(node("h3","Final accuracy"));
  if(p.tasks) amount.append(node("strong",percent(p.success,p.tasks)),node("span",`${p.success} of ${p.tasks} correct`,"subtle"));
  else amount.append(node("strong","Awaiting finals"));
  head.append(amount,jumpButton("View outcomes",()=>showTab("outcomes")));
  group.append(head);
  const rows=outcomeData(run,null,null).rows;
  const sorted=(m.task_ids || rows.map(r=>r.id)).map(id=>rows.find(r=>r.id===id)||{id,count:0});
  if (sorted.length) {
    const strip=node("div","","task-track");
    const buttons=Math.min(sorted.length,state.taskLimit)+(sorted.length>state.taskLimit?1:0);
    strip.style.setProperty("--half", Math.ceil(buttons/2));
    if(buttons>14)strip.classList.add("many");
    for(const row of sorted.slice(0,state.taskLimit)){
      const style=row.final!=null?row.final?"passed":"missed":row.blocked!=null?"blocked":row.active?"running":"waiting";
      const title=`Task ${row.id}, ${{passed:"correct",missed:"incorrect",blocked:"blocked",running:"in progress",waiting:"pending"}[style]}`;
      const task=state.graph?.tasks.find(t=>t.id===row.id);
      const mark=button(String(row.id),()=>chooseGraphTask(row.id,task?.turn),style);
      mark.disabled=!task;
      mark.title=task?"Show memory graph for task "+row.id:title;
      mark.setAttribute("aria-pressed",state.graph?.id===row.id);
      mark.setAttribute("aria-label",title);
      mark.dataset.key="task-"+row.id;
      if(task?.active && row.count && m.max_steps) {
        mark.append(progressSegment("Progress for task "+row.id,
          task.turn*m.max_steps+(task.step||0), row.count*m.max_steps));
        mark.title="Task "+row.id+", question "+(task.turn+1)+" of "+row.count+", step "+(task.step||0);
      }
      strip.append(mark);
    }
    if(sorted.length>state.taskLimit)strip.append(button("Show more",()=>{state.taskLimit+=24;renderResults()},"quiet"));
    group.append(strip);
  }
  const lines=node("div","","run-facts");
  const fact=(key,value)=>{const entry=node("span");entry.append(node("span",key),node("strong",value));lines.append(entry)};
  fact("Tasks scored",ratio(p.tasks,m.total_tasks));
  if(!m.replay_from) fact("Questions",ratio(p.questions,m.total_questions));
  if(m.target_passes!=null) fact("Target",ratio(m.target_passes,m.total_tasks));
  if(p.requests) {
    fact("Recorded cost",rubles(p.known_rub));
    if(Number.isFinite(p.tokens)) fact("Tokens",p.tokens.toLocaleString("en-US"));
    fact("Requests",p.requests.toLocaleString("en-US"));
    if(p.unpriced) lines.lastElementChild.append(node("span","("+p.unpriced+" unpriced)","warning"));
  }
  if (m.retain_passes?.length) {
    const previous=rows.filter(r=>m.retain_passes.includes(r.id)&&r.final!=null);
    const retained=previous.filter(r=>r.final).length;
    const lost=previous.filter(r=>!r.final).map(r=>r.id);
    fact("Retained",ratio(retained,m.retain_passes.length));
    if (lost.length) fact("Lost",lost.join(", "));
  }
  group.append(lines);
  return group;
}
// Read-only comparison. Only fully scored tasks enter either side.
function matchedFinals(run, baseline) {
  const ids = run.manifest.task_ids;
  if (!baseline || !ids?.length || new Set(ids).size !== ids.length) return null;
  for (const key of ["model","route","dataset_sha256","search_env_sha256","index_sha256",
    "pcms_read_mode","memory_tokens","seed","temperature","max_steps","embedding_model","jev_model"]) {
    if (JSON.stringify(run.manifest[key]) !== JSON.stringify(baseline.manifest[key])) return null;
  }
  const finished = r => new Map((r.search?.taskRows || []).filter(t => t.count && t.scores.length===t.count)
    .map(t=>[t.id, t.scores.at(-1)]));
  const before = finished(baseline), after = finished(run);
  if (!ids.every(id=>before.has(id))) return null;
  const paired = ids.filter(id=>after.has(id));
  const passes = ids.filter(id=>before.get(id));
  return {
    paired, passes, wins:paired.filter(id=>after.get(id)),
    previous:paired.filter(id=>before.get(id)),
    gained:paired.filter(id=>!before.get(id) && after.get(id)),
    lost:paired.filter(id=>before.get(id) && !after.get(id)),
  };
}

function searchControl(run) {
  if (run.manifest.retention_control) return state.runs.find(r=>r.id===run.manifest.retention_control);
  if (run.manifest.progress_from) return state.runs.find(r=>r.id===run.manifest.progress_from);
  if (run.manifest.replay_from) return state.runs.find(r=>r.id===run.manifest.replay_from);
  if (run.id !== comparisonRun || baselineRuns.length !== 1) return null;
  return state.runs.find(r=>r.id===baselineRuns[0] && r.manifest.kind==="websearch");
}

async function loadMatchedCosts(run) {
  const baseline = searchControl(run);
  const match = matchedFinals(run,baseline);
  if (!match) return;
  const costs = state.searchCosts;
  for (const id of match.paired) {
    if (costs.has(id) || state.selected !== run.id) continue;
    try {
      const ledgers = await Promise.all([baseline,run].map(async r=>{
        const {rows,incomplete} = recordedRows(await artifactText(r.id,"task-"+id+"/usage.jsonl"));
        if (incomplete || !rows.length) throw new Error("Missing usage");
        if (run.manifest.replay_from && !run.manifest.progress_from && r.id === baseline.id) {
          const turn = r.search.taskRows.find(t=>t.id===id).count - 1;
          const operations = run.manifest.matrix ? ["agent","search-embedding","system-one"] : ["agent","search-embedding"];
          const final = rows.filter(x=>x.traveler===turn && operations.includes(x.operation));
          if (!final.length) throw new Error("Missing final usage");
          return summarizeUsage(final);
        }
        return summarizeUsage(rows);
      }));
      costs.set(id,ledgers);
    } catch { return; } // Leave the cost pending and retry on the next poll.
  }
}

function replayLabel(run) {
  if (run.manifest.eligible_rival) return "First eligible rival";
  if (run.manifest.question_first) return "Independent first search";
  if (run.manifest.preview_intersection) return "Preview intersection";
  if (run.manifest.constraint_evidence) return "Constraint evidence";
  if (run.manifest.linked_fields) return "Linked fields";
  if (run.manifest.supported_constraints) return "Supported constraints";
  if (run.manifest.constraint_pairs) return "Constraint pairs";
  if (run.manifest.corroborated_answers) return "Two-source comparison";
  if (run.manifest.independent_entities) return "Independent entity discovery";
  if (run.manifest.adaptive_intersections) return "A + B + C · Adaptive intersections";
  if (run.manifest.role_interpretations) return "Competing source roles";
  if (run.manifest.entity_discovery) return "H1 + H2 + H4 · Entity discovery";
  if (run.manifest.independent_answers) return "D + E + F · Independent answers";
  if (run.manifest.evidence_challenge) return "Evidence challenge";
  if (run.manifest.matrix) return "A + B · Candidate checks";
  if (run.manifest.actor_protocol === "candidate-check-v1") return "Candidate check";
  if (run.manifest.constraint_retrieval) return "Independent Jev rankings";
  if (run.manifest.efficient_indexing) return "Efficient indexing · v2 retrieval";
  if (run.manifest.persistent_subspaces) return "Persistent subspaces";
  if (run.manifest.entity_subspaces) return "Request entities";
  if (run.manifest.memberships_first) return "Memberships first";
  if (run.manifest.overlap) return "Overlapping subspaces";
  if (run.manifest.relational_sets) return "Relational intersections";
  if (run.manifest.concept_sets) return "Concept sets";
  if (run.manifest.linked_recall) return "Linked recall";
  if (run.manifest.semantic) return "Jev semantic discovery";
  if (run.manifest.multihop) return "Multi-hop discovery";
  if (run.manifest.candidate_memory) return "Candidate memory";
  if (run.manifest.independent_clues) return "Independent clues";
  if (run.manifest.epistemic) return "Epistemic memory";
  if (run.manifest.contradiction_review) return "Contradiction review";
  if (run.manifest.progress_from) return "Progress-aware recall";
  if (run.manifest.archive_sha256) return "Historical evidence";
  return run.manifest.branches ? "Competing candidates" : "Constraint ledger";
}

function pairedResults(main,run,match) {
  const n = match.paired.length, total = run.manifest.total_tasks;
  const ledgers = match.paired.map(id=>state.searchCosts.get(id)).filter(Boolean);
  const ready = n > 0 && ledgers.length === n;
  const cost = [0,1].map(side=>ledgers.reduce((sum,pair)=>sum+pair[side].totals.cost_rub.sum,0));
  const unknown = ledgers.some(pair=>pair.some(l=>l.totals.cost_rub.known !== l.requests));
  const money = i => ready ? rubles(cost[i]) : "—";
  const success = count=>n ? ratio(count,n)+" ("+percent(count,n)+")" : "—";
  const tasks = ids=>ids.length ? ids.join(", ") : "—";
  main.append(node("h3",`Matched finals for ${n} of ${total} tasks`),resultTable(
    run.manifest.replay_from ? ["Metric",...[searchControl(run),run].map(r=>replayLabel(r).split(" · ").join(" "))] : ["Metric","Original PCMS","Candidate check"], [
      ["Final success",success(match.previous.length),success(match.wins.length)],
      ["Recorded cost",money(0),money(1)],
      ["Passed task IDs",tasks(match.previous),tasks(match.wins)]
    ]));
  let note = "Only completed pairs count. Costs exclude setup.";
  if (run.manifest.replay_from) note = "Frozen final questions only. Both columns include actor and search embeddings, excluding setup. "+note;
  if (run.manifest.progress_from) note = "Both runs use identical archives. Costs cover completed finals including Jev and embeddings, excluding setup.";
  else if (run.manifest.branches || run.manifest.archive_sha256) note += " Jev ranking is included in the trial cost.";
  if (run.manifest.matrix) note = "v2 includes its final retrieval. The replay reuses the saved starting read and includes new Jev and Qwen checks. Both exclude setup and earlier sessions.";
  if (run.manifest.linked_fields) note = "Both replays start from identical frozen v2 reads. Costs include Qwen, Jev and embeddings for scored finals, excluding setup.";
  if (run.manifest.replay_from && Number.isInteger(run.manifest.prefix_steps)) {
    note = `The replay reused the first ${run.manifest.prefix_steps} actions. Its cost covers only the new actions and review. The control cost covers the whole final question. Both exclude setup.`;
  }
  if (run.manifest.evidence_challenge && !run.manifest.linked_fields && !run.manifest.screen_ids) {
    const retained = match.previous.length - match.lost.length;
    const full = n === total && total === 11 && match.passes.length === 4;
    const costReady = !run.manifest.adaptive_intersections ||
      (run.search?.unpriced === 0 && run.search?.known_rub < run.manifest.replay_limit_rub);
    const status = !full ? "Waiting for all finals" : match.wins.length >= 7 && retained === 4 && costReady
      ? "Score threshold reached · separate scorer verification required" : "Fresh run withheld";
    main.append(node("p", status + " · " + ratio(match.wins.length,total) + " correct · " +
      ratio(retained,match.passes.length) + " previous successes retained so far.", "subtle"));
  }
  if (run.manifest.contradiction_review) note += " Review calls are included in the trial cost.";
  if (run.manifest.independent_clues) note += " Planning and clue ranking are included. Each search spends one action.";
  if (unknown) note += " Some requests are unpriced.";
  if (n) note += " Recovered tasks "+tasks(match.gained)+". Lost tasks "+tasks(match.lost)+".";
  if (total===11 && match.passes.length===2 && run.manifest.actor_protocol==="candidate-check-v1") {
    const outcome = n<total ? "Pending" : match.wins.length<5 || match.lost.length ?
      "Accuracy target missed" : !ready || unknown ? "Cost unverified" :
      cost[1]<cost[0]*1.2 ? "Targets met" : "Cost target missed";
    note = outcome+" · Aim for 5/11 or better, retain both passes and keep cost growth below 20%. "+note;
  }
  main.append(node("p",note,"subtle"));
}

function linkedFieldStatus(run) {
  const m = run.manifest;
  if (!Array.isArray(m.task_ids)) return null;
  if (m.replay_from && Number.isInteger(m.prefix_steps)) {
    const total = run.search?.actions;
    const added = Number.isInteger(total) && total >= m.prefix_steps ? " · " + (total-m.prefix_steps) + " new actions" : "";
    return "Decision replay · " + m.prefix_steps + " saved actions" + added;
  }
  if (!Number.isInteger(m.target_passes)) return null;
  const prior = Array.isArray(m.retain_passes) ? m.retain_passes : [];
  const rows = new Map((run.search?.taskRows || []).filter(t =>
    t.scores?.length > 0 && t.scores.length === (m.fresh_linked ? t.count : 1))
    .map(t => [t.id, t.scores.at(-1)]));
  const wins = m.task_ids.filter(id => rows.get(id)).length;
  const retained = prior.filter(id => rows.get(id)).length;
  const missed = prior.filter(id => rows.has(id) && !rows.get(id));
  const pending = m.task_ids.filter(id => !rows.has(id)).length;
  const gate = pilotGate(m);
  if (gate && !gate.unlocked) {
    const {id, left} = gate;
    const status = !rows.has(id) ? "Awaiting final answer" :
      rows.get(id) ? "Final passed · Verifying saved result" : "Final missed · No follow-up";
    return "Pilot task " + id + " · " + status + " · " + left + " tasks locked";
  }
  const requireRetention = !m.fresh_linked || m.preview_intersection;
  const progress = pending ? pending + " pending" :
    wins >= m.target_passes && (!requireRetention || !missed.length) ? (m.search_stability ? "Accuracy target met" : "Target met") : "Target missed";
  if (m.search_stability && Array.isArray(m.first_wave)) {
    const first = m.first_wave;
    const done = first.filter(id => rows.has(id)).length;
    const saved = first.filter(id => rows.get(id)).length;
    return (rows.size ? wins + "/" + rows.size + " scored finals correct" : "Awaiting first final") + " · Target " + m.target_passes + "/" + m.task_ids.length +
      " · First wave " + done + "/" + first.length + " scored, " + saved + " recovered · " +
      retained + "/" + prior.length + " retained · " + progress +
      (missed.length ? " · Lost " + missed.join(", ") : "");
  }
  return wins + "/" + m.task_ids.length + " correct · Target " + m.target_passes +
    (prior.length ? " · " + retained + "/" + prior.length + " retained" : "") +
    " · " + progress +
    (missed.length ? " · Lost " + missed.join(", ") : "");
}

function entityScreenStatus(run) {
  const m = run.manifest;
  const rows = new Map((run.search?.taskRows || []).filter(t => t.scores?.length === 1)
    .map(t => [t.id, t.scores[0]]));
  const wins = ids => ids.filter(id => rows.get(id)).length;
  const done = ids => ids.filter(id => rows.has(id)).length;
  const recovered = wins(m.screen_ids);
  const remaining = m.screen_ids.length - done(m.screen_ids);
  let note = recovered + "/" + m.screen_ids.length + " recovered · ";
  const required = m.required_recoveries || [];
  const missed = required.filter(id => rows.has(id) && !rows.get(id));
  if (required.length) note += required.map(id =>
    id + " " + (!rows.has(id) ? "pending" : rows.get(id) ? "passed" : "missed")).join(" · ") + " · ";
  if (m.retention_unlocked) {
    const pending = m.retention_ids.length - done(m.retention_ids);
    return note + wins(m.retention_ids) + "/" + m.retention_ids.length +
      " retained" + (pending ? " · " + pending + " retention checks left" : "");
  }
  if (!remaining) return note + (recovered < m.recovery_minimum || missed.length ?
    "Target missed · retention skipped" : "Verifying scores before retention");
  if (required.length) return note + remaining + " unscored · " + (missed.length ?
    "Required pass missing · retention locked" :
    "Need " + m.recovery_minimum + " including " + required.join(" and ") + " for retention");
  return note + remaining + " unscored · " + m.recovery_minimum +
    " recoveries unlock " + m.retention_ids.length + " retention checks";
}


function searchResults(view,run) {
  const p=run.search || {}, m=run.manifest;
  const setup=p.workers?.find(w=>w.id==="setup");
  const workers=(p.workers||[]).filter(w=>w.id!=="setup");
  prepareTaskGraph(run);
  const split=node("div","","monitor");
  const main=node("div","","monitor-main");
  const aside=node("div","","monitor-side");
  if (m.error) main.append(node("p",m.error,"error"));
  if (setup || (!terminal.has(run.status)&& p.phase!=="Evaluating")) {
    const start=node("section","","setup-phase");
    start.append(node("h3",p.phase || "Starting search"));
    if(setup) renderSearchRetry(start,run,setup);
    if(p.bytes_total) start.append(progressSegment("Index download",p.bytes_done,p.bytes_total),
      node("p",`${(p.bytes_done/1e9).toFixed(2)} of ${(p.bytes_total/1e9).toFixed(2)} GB`));
    const note=gateNote(run);
    if(note) start.append(note);
    main.append(start);
  } else if (m.total_tasks===1) {
    view.append(pilotView(run,workers[0],p.taskRows?.[0]));
    if(p.requests) {
      const usage=node("div","","audit-facts");
      usage.append(...runMetadata(rubles(p.known_rub)+" recorded", (p.tokens||0).toLocaleString("en-US")+" tokens",
        p.requests+" requests",p.unpriced?p.unpriced+" unpriced":null));
      view.append(usage);
    }
  } else {
    view.append(searchScores(run));
    const note=gateNote(run);
    if(note) view.append(note);
    if (workers.length) {
      const group=node("section","","active-workers");
      group.append(node("h3","Workers"));
      for(const w of workers) group.append(workerLine(run,w));
      main.append(group);
    }
  }
  if(p.blocked?.length) {
    const list=node("section","","holds");
    list.append(node("h3","Provider blocks"));
    for(const t of p.blocked) {
      const row=jumpButton(`Task ${t.id}, question ${t.turn+1} at step ${t.step}. ${t.reason}`,()=>inspectCase(t.id,t.turn));
      list.append(row,node("p",`${t.remaining} pending questions excluded from scores and finish time.`));
    }
    view.append(list);
  }
  if(state.graph) {
    const graph=node("section","","task-graph");
    graph.setAttribute("aria-label","Task memory graph");
    graph.dataset.readingAnchor="graph";
    view.append(graph);
  }
  const activity=activityFeed(run);
  if(activity) (main.childElementCount?aside:main).append(activity);
  split.append(main);
  if(aside.childElementCount) split.append(aside);
  if(main.childElementCount) view.append(split);
  const match=matchedFinals(run,searchControl(run));
  if (match?.paired.length) {
    const pairs=node("section","","pairs");
    pairedResults(pairs,run,match);
    view.append(pairs);
  }
  if (p.tasks || p.questions) {
    const box=node("section","","diagnostics");
    const rows=[];
    if(p.tasks) {
      rows.push(["Official final match",ratio(p.success,p.tasks),percent(p.success,p.tasks),searchReference[0]+"%"],
        ["Exact final match",ratio(p.strict,p.tasks),percent(p.strict,p.tasks),"—"]);
    }
    if (!m.replay_from && p.questions) rows.push(["All questions",ratio(p.correct,p.questions),percent(p.correct,p.questions),searchReference[1].toFixed(2)+"%"]);
    box.append(node("h3","Scoring"));
    if (rows.length) box.append(resultTable(m.replay_from?["Measure","Matches","PCMS"]:["Measure","Matches","PCMS","Published MAGE"],
      m.replay_from?rows.map(r=>r.slice(0,3)):rows));
    if(!m.replay_from) box.append(node("p","Only final answers count toward the target. Published MAGE scores cover a separate evaluation.","subtle"));
    const facts=node("div","","audit-facts");
    if (p.actions!=null) facts.append(node("span",`${p.rejected || 0} of ${p.actions} actions rejected`));
    facts.append(node("span",`${p.timeouts || 0} timeouts`));
    if(p.elapsed>0)facts.append(node("span",`${Math.round(p.elapsed/60)} min active`));
    box.append(facts);
    view.append(box);
  }
  const goal=finalTargetStatus(run,searchTargets.get(run.id));
  const report=m.linked_fields ? linkedFieldStatus(run) : m.screen_ids?entityScreenStatus(run):null;
  if (goal || report || m.recovered_tasks || p.recoveries) {
    const details=node("details","","score-details");
    details.dataset.keep="checks";
    details.append(node("summary","Evaluation details"));
    for(const line of [goal,report].filter(Boolean)){
      const facts=node("div","","audit-facts");
      facts.append(...runMetadata(...line.split(" · ")));
      details.append(facts);
    }
    for (const packet of Object.values(p.recoveries || {})) {
      details.append(node("p", recoveryNote(packet.row.id, packet)));
    }
    for (const [id,rec] of Object.entries(m.recovered_tasks || {})) {
      details.append(node("p", recoveryNote(id, rec)));
    }
    if(details.childElementCount>1)view.append(details);
  }
}

function recoveryNote(id, receipt) {
  if (receipt.hold?.stage === "independent_review") {
    const n = receipt.unavailable_reviews || 1;
    return `Task ${id} continued with ${n} unavailable independent proposal${n === 1 ? "" : "s"} after a provider refusal.`;
  }
  const n = (receipt.unlabeled ?? receipt.passage_ids ?? []).length;
  return n ? `Task ${id} retained ${n} passages without inferred labels after a provider refusal.`
           : `Task ${id} is restoring saved evidence.`;
}

function outcomeData(run, benchmark, reference) {
  const m = run.manifest;
  if (m.kind === "websearch") {
    const p = run.search || {};
    const blocked = new Map((p.blocked || []).map(t => [t.id,t.turn]));
    const active = new Set((p.workers || []).map(w => w.id));
    const byId = new Map((p.taskRows || []).map(t => [t.id,t]));
    for (const w of p.workers || []) {
      if (w.id !== "setup" && !byId.has(w.id)) byId.set(w.id,{id:w.id,count:w.count,scores:[]});
    }
    // Include the experiment's queued tasks in the inspector only. Never infer
    // a subset from the full dataset, or write preview rows to run.search.
    if (matchesSearchRelease(m,reference)) {
      const all = Object.keys(reference.final_questions || {}).map(Number);
      const ids = m.task_ids ?? (m.total_tasks === all.length ? all : []);
      for (const id of ids) {
        const answers = reference.answers?.[id];
        if (byId.has(id) || !Array.isArray(answers) || !answers.length || !reference.final_questions?.[id]) continue;
        byId.set(id,{id,count:m.replay_from ? 1 : answers.length,scores:[]});
      }
    }
    const rows = [...byId.values()].sort((a,b) => a.id-b.id).map(t => ({
      ...t, blocked:blocked.get(t.id), active:active.has(t.id),
      final:t.scores.length === t.count && !blocked.has(t.id) ? Boolean(t.scores.at(-1)) : null
    }));
    if (m.replay_from) {
      for (const row of rows) row.originalFinal = originalFinal(run,row.id) ??
        (matchesSearchRelease(m,reference) ? reference.answers?.[row.id]?.length : null);
      return {rows,unit:"Task",item:"Final question",replay:true};
    }
    return {rows, unit:"Task", item:"Question"};
  }
  if (m.kind === "webshop") {
    const rows = (run.webshop?.bundles || []).map(b => {
      const count = m.product_counts?.[b.id] ?? m.products_per_bundle;
      const scores = Array.from({length:count}, (_,i) => b.outcomes.find(o => o.product === i+1)?.passed);
      return {id:b.id,count,scores,final:count === m.products_per_bundle && scores.every(v=>v!=null) ? scores.every(Boolean) : null};
    });
    return {rows, unit:"Bundle", item:"Product"};
  }
  const rows = (benchmark?.groups || []).map(g => ({
    id:g.group, count:g.travelers, active:g.status === "running", path:g.path,
    scores:g.status === "complete" ? g.pcms?.sub_successes || [] : [],
    final:g.status === "complete" ? g.pcms?.task_success : null
  }));
  return {rows, unit:"Group", item:"Traveler"};
}

function matrixCell(row, turn) {
  if (turn >= row.count) return "absent";
  if (row.blocked === turn) return "blocked";
  return row.scores[turn] == null ? "pending" : row.scores[turn] ? "correct" : "incorrect";
}

function matchesCase(row, filter) {
  switch (filter) {
    case "miss": return row.final === false;
    case "mixed": return row.final === true && row.scores.some(n => n === false || n === 0);
    case "blocked": return row.blocked != null;
    case "timeout": return row.timeouts > 0;
    case "partial": return row.scores.some((n,i)=>n && row.strict?.[i] === 0);
    default: return true;
  }
}

function outcomeGrid(data) {
  const container = node("div", "", "matrix-left");
  const heading = node("div", "", "matrix-heading");
  const filter = node("select");
  filter.setAttribute("aria-label","Filter outcomes");
  filter.dataset.key = "filter";
  filter.add(new Option("All " + data.unit.toLowerCase() + "s", ""));
  filter.add(new Option(data.unit === "Task" ? "Missed final" : "Unsolved", "miss"));
  if (data.unit==="Task") {
    if (!data.replay) filter.add(new Option("Passed final with earlier misses", "mixed"));
    filter.add(new Option("Official pass, exact miss", "partial"));
    filter.add(new Option("With timeouts", "timeout"));
    filter.add(new Option("Provider blocked", "blocked"));
  }
  filter.value = state.caseFilter;
  filter.onchange = () => {
    state.caseFilter = filter.value;
    setParameters({filter:filter.value,case:null,turn:null});
    state.caseSelection = null;
    renderOutcomes(info());
    $("outcomes").querySelector("select").focus({preventScroll:true});
  };
  heading.append(node("h3", data.item+" outcomes"),filter);
  container.append(heading);
  const wrap = node("div", "", "matrix-scroll");
  const table = node("table");
  const width = Math.max(0, ...data.rows.map(r => r.count));
  const pad = String;
  const header = table.createTHead().insertRow();
  const labels = data.replay ? ["Original question","Replay"] : Array.from({length:width},(_,i)=>pad(i+1));
  for (const label of [data.unit,...labels,"Final",...(data.unit==="Task"?["Timeouts"]:[])]) {
    const th = node("th",label);
    th.scope = "col";
    header.append(th);
  }
  const body = table.createTBody();
  for (const row of data.rows) {
    const tr = body.insertRow();
    const label = node("th",pad(row.id));
    label.scope = "row";
    tr.append(label);
    const inspect = turn => {
      state.caseSelection = {id:row.id,turn};
      setParameters({case:row.id,turn:turn+1});
      renderOutcomes(info());
      if (matchMedia("(max-width:960px)").matches) $("outcomes").querySelector(".matrix-side").scrollIntoView({block:"start"});
    };
    tr.className="inspect-row";
    tr.onclick=event=>{ if(!event.target.closest("button")) inspect(Math.max(0,row.count-1)); };
    label.replaceChildren(button(String(row.id),()=>inspect(Math.max(0,row.count-1)),"row-link"));
    label.firstChild.title="Inspect "+data.unit.toLowerCase()+" "+row.id;

    if (data.replay) tr.insertCell().textContent = row.originalFinal ? "Q"+row.originalFinal+" of "+row.originalFinal : "Final";
    for (let turn=0;turn<width;turn++) {
      const cell = tr.insertCell();
      const status = matrixCell(row,turn);
      if (status === "absent") continue;
      const title = `${data.unit} ${row.id}, ${data.item} ${row.originalFinal ?? (data.replay ? "" : turn+1)} (${status})`;
      const mark = button("", () => inspect(turn));
      mark.className = "cell " + status;
      mark.title = "Inspect "+title;
      mark.setAttribute("aria-label",mark.title);
      mark.dataset.key = row.id + "-" + turn;
      cell.append(mark);
    }
    const outcome = tr.insertCell();
    const status = row.final != null ? (row.final ? "Pass" : "Miss") :
      row.blocked != null ? "Blocked" : row.active ? "Running" : "Unscored";
    const symbol = status;
    outcome.className = "final "+status.toLowerCase();
    if (data.unit==="Task" && row.count) {
      const number = data.replay && !row.originalFinal ? "Final" : "Q"+(row.originalFinal ?? row.count);
      const open = button(symbol, () => inspect(row.count-1), "open-final");
      open.title = `View final question ${number} in task ${row.id} (${status})`;
      open.setAttribute("aria-label",open.title);
      open.dataset.key = row.id + "-final";
      outcome.append(open);
    } else {
      outcome.textContent = symbol;
      outcome.title = status;
      outcome.setAttribute("aria-label",status);
    }
    if (data.unit==="Task") tr.insertCell().textContent = row.timeouts ?? 0;
  }
  wrap.append(table);
  const legend = node("div", "", "matrix-legend");
  for (const key of ["correct","incorrect","pending","blocked"]) {
    if (key==="blocked" && data.unit!=="Task") continue;
    const item = node("span");
    item.append(node("i","","cell "+key),key);
    legend.append(item);
  }

  container.append(legend,wrap);
  if (!data.rows.length) container.append(node("p",state.caseFilter ? "No cases match this filter." : "Waiting for recorded outcomes…","subtle"));
  return container;
}

function matchesSearchRelease(manifest, key) {
  return manifest.kind === "websearch" && Boolean(manifest.dataset_sha256 && manifest.search_env_sha256) &&
    key?.dataset_sha256 === manifest.dataset_sha256 && key.search_env_sha256 === manifest.search_env_sha256;
}

function searchGold(manifest, row, turn, key) {
  if (!matchesSearchRelease(manifest,key)) return null;
  const answers = key.answers?.[row.id];
  if (!Array.isArray(answers) || !Number.isInteger(turn) || turn < 0 || turn >= row.count) return null;
  // Frozen finals are stored as local turn zero, even when the source task has many turns.
  const replay = Boolean(manifest.replay_from);
  if (row.count !== (replay ? 1 : answers.length) ||
      (replay && row.originalFinal != null && row.originalFinal !== answers.length)) return null;
  const index = replay ? answers.length - 1 : turn;
  const answer = answers[index];
  if (typeof answer !== "string" || !answer.trim()) return null;
  const gold = {answer, sameAsFinal:index < answers.length - 1 && answer === answers.at(-1)};
  const final = key.final_questions?.[row.id];
  if (index === answers.length - 1 && typeof final === "string" && final.trim()) gold.finalQuestion = final;
  return gold;
}

let webSearchKey, loadingSearchKey = false;
function loadSearchKey() {
  // This is a separate dashboard asset. Neither worker nor timeline reads it.
  if (webSearchKey || loadingSearchKey) return;
  loadingSearchKey = true;
  void artifactText("concept-subspaces-references","websearch.json")
    .then(JSON.parse).then(key => {
      webSearchKey = key;
      if (state.tab === "results" && info()?.manifest.kind === "websearch") renderResults();
      if (state.tab === "outcomes" && info()?.manifest.kind === "websearch") renderOutcomes(info());
    }, () => { /* Keep recorded questions accessible if the dataset is unavailable. */ })
    .finally(() => { loadingSearchKey = false; });
}

function answerComparison(content, result, status, gold) {
  const pair = node("div", "", "answer-pair");
  const recorded = node("div");
  const reference = node("div");
  const empty = status === "pending" ? "Awaiting answer" :
    status === "blocked" ? "Blocked" : result ? "No answer recorded" : "Answer unavailable";
  recorded.append(node("h4","PCMS answer"),node("p",result?.answer || empty,result?.answer ? "case-answer" : "subtle"));
  reference.append(node("h4","Gold answer"),
    node("p",gold?.answer || "Reference unavailable",gold ? "case-answer" : "subtle"));
  pair.append(recorded,reference);
  content.append(pair);
  if (gold?.sameAsFinal) content.append(node("p","The dataset uses the same answer for the final question.","gold-note subtle"));
}

function renderOutcomes(run) {
  if (!run) return;
  const view = $("outcomes");
  if (run.manifest.kind === "websearch") loadSearchKey();
  const data = outcomeData(run, state.benchmark, webSearchKey);
  data.rows = data.rows.filter(row => matchesCase(row,state.caseFilter));
  const key = JSON.stringify([run.id,data.rows,state.caseFilter]);
  if (state.matrixKey !== key) {
    const same = view.dataset.run === run.id;
    const old = view.querySelector(".matrix-scroll");
    const scrollLeft = old?.scrollLeft || 0, scrollTop = old?.scrollTop || 0;
    const focus = document.activeElement?.dataset.key;
    const left = outcomeGrid(data);
    if (same) view.firstElementChild.replaceWith(left);
    else {
      view.replaceChildren(left,node("div","","matrix-side"));
      view.dataset.run = run.id;
      view.scrollTop = 0;
    }
    if (same) {
      left.querySelector(".matrix-scroll").scrollLeft = scrollLeft;
      left.querySelector(".matrix-scroll").scrollTop = scrollTop;
      if (focus) [...left.querySelectorAll("button")].find(b=>b.dataset.key===focus)?.focus({preventScroll:true});
    }
    state.matrixKey = key;
  }
  const side = view.lastElementChild;
  const row = data.rows.find(r => r.id === state.caseSelection?.id) || data.rows[0];
  if (!row) {
    side.replaceChildren();
    state.inspectionKey = null;
    return;
  }
  let turn = state.caseSelection?.id === row.id ? state.caseSelection.turn : 0;
  if (state.caseSelection?.id !== row.id) {
    if(data.unit==="Task" && row.count>0) turn = row.count - 1;
    if(data.unit==="Task" && row.active) turn=run.search?.workers?.find(w=>w.id===row.id)?.turn ?? turn;
    if (state.caseFilter === "blocked") turn = row.blocked;
    if (state.caseFilter === "miss" && row.count) turn = row.count - 1;
    if (state.caseFilter === "mixed") turn = row.scores.findIndex(n => !n);
    if (state.caseFilter === "partial") turn = row.scores.findIndex((n,i)=>n && row.strict?.[i] === 0);
    state.caseSelection = {id:row.id,turn};
  }
  turn=Math.max(0,Math.min(turn,row.count-1));
  const picked = row.id + "-" + turn;
  const old = view.querySelector(".cell[aria-pressed=true]");
  if (old?.dataset.key !== picked) {
    old?.setAttribute("aria-pressed","false");
    view.querySelector(`.cell[data-key="${picked}"]`)?.setAttribute("aria-pressed","true");
  }
  const status = matrixCell(row,turn);
  const eventKey = data.unit + " " + row.id + "/" + turn;
  const start = state.scoreIndex.get("start:" + eventKey);
  const end = state.scoreIndex.get((status==="blocked" ? "block:" : "") + eventKey);
  const recovery = run.search?.recoveries?.[row.id];
  const receipt = recovery ?? run.manifest.recovered_tasks?.[row.id];
  const recoveryInfo = receipt && recoveryNote(row.id, receipt);
  const inspection = JSON.stringify([run.id,picked,status,row.path,start?.seq,end?.seq,
    recovery?.requests?.[turn]?.query, recoveryInfo, recovery?.indexPending,
    row.count,row.originalFinal,matchesSearchRelease(run.manifest,webSearchKey)]);
  if (state.inspectionKey === inspection) return;
  state.inspectionKey = inspection;
  // Replace only the selected case. Late reads can only populate a detached
  // article, never the next case or the next run.
  const article = node("article", "", "inspection");
  const heading = node("div", "", "matrix-heading");
  heading.append(node("h3", `${data.unit} ${row.id}, ${data.item.toLowerCase()} ${row.originalFinal ?? (data.replay ? "" : turn+1)}`),
    node("strong",status,"verdict "+status));
  article.append(heading);
  if (recoveryInfo) article.append(node("p", recoveryInfo, "subtle"));
  if (recovery?.indexPending && turn === recovery.hold.turn)
    article.append(node("p", "Saved answer scored. Memory indexing is still pending.", "subtle"));
  const content = node("div","","case-content");
  article.append(content);
  side.replaceChildren(article);
  side.scrollTop = 0;
  if (data.unit==="Group") {
    if (!row.path || status==="pending") {
      content.append(node("p","No scored itinerary has been recorded.","subtle"));
      return;
    }
    const path = row.path + "/pcms/result.json";
    content.append(node("p","Loading the recorded itinerary…","subtle"));
    void artifactText(run.id,path).then(text => {
      const traveler = JSON.parse(text).active?.find(t => t.turn_index===turn);
      content.replaceChildren(node("h4",traveler?.traveler_name || "Recorded plan"));
      for (const day of traveler?.plan_json || []) {
        content.append(block("Day " + day.days,day));
      }
      content.append(button("Open result file",async () => {
        showTab("files");
        await refreshFiles();
        if (state.selected===run.id) await selectFile(path);
      }));
    }).catch(error => content.replaceChildren(node("p",error.message,"error")));
    return;
  }
  if (status==="blocked") {
    const hold = run.search?.blocked?.find(t=>t.id===row.id);
    article.append(node("p",`${hold?.reason} at step ${hold?.step}. This question has no score.`,"retrying"));
  }
  const actions = node("div","","case-actions");
  if(supportsDebugger(run.manifest) && graphTasks(run).some(t=>t.id===row.id && t.turn>=turn))
    actions.append(button("Debug question",()=>debugQuestion(row.id,turn),"primary"));
  if (start) actions.append(button("Open request",()=>openTrace(start)));
  if (end) actions.append(button(status==="blocked" ? "Open error" : "Open score event",()=>openTrace(end)));
  article.append(actions);
  const load = e => e ? get("event",{run:run.id,offset:e.offset}).then(result=>{
    if (result.seq!==e.seq) throw new Error("Timeline changed. Reload this run to refresh the trace.");
    return result.data;
  }) : null;
  content.append(node("p","Loading case…","subtle"));
  const gold = searchGold(run.manifest,row,turn,webSearchKey);
  void Promise.all([load(start) ?? recovery?.requests?.[turn],load(end) ?? recovery?.results?.[turn]]).then(([request,result])=>{
    content.replaceChildren();
    if (request?.query) {
      const question = node("p",request.query,"case-question");
      if (data.unit==="Bundle") {
        const details = node("details");
        details.append(node("summary","Shopping instruction"),question);
        content.append(details);
      } else {
        content.append(node("h4",request.final ? "Final question" : "Question"),question);
      }
    } else if (gold?.finalQuestion) {
      content.append(node("h4","Final question preview"),node("p",gold.finalQuestion,"case-question"));
    }
    if (data.unit==="Task") answerComparison(content,result,status,gold);
    if (status==="blocked") return;
    if (status==="pending") {
      content.append(node("p",request ? "No score yet." : "This item has no recorded attempt yet.","subtle"));
      return;
    }
    if (!result) {
      content.append(node("p","The score is recorded. No matching timeline event is loaded.","subtle"));
      return;
    }
    if (data.unit==="Bundle") {
      const purchase = result.purchase;
      content.append(node("h4","Purchase"),node("p",purchase?.title || purchase?.asin || "No purchase","case-answer"));
      if (purchase) content.append(block("Recorded selection",purchase));
      content.append(node("p",result.steps+" steps","subtle"));
      return;
    }
    const lines = [
      ["Official match",result.passed ? "Pass" : "Miss"],
      ["Exact match",result.exact == null ? "—" : result.exact ? "Pass" : "Miss"],
      ["Steps",ratio(result.steps,run.manifest.max_steps)],
      ["Rejected actions",result.rejected ?? "—"]
    ];
    content.append(fieldList(lines));
    if (result.citations?.length) {
      content.append(node("h4","Cited evidence ("+result.citations.length+")"));
      const byDocument = new Map();
      for (const {docid,quote} of result.citations) {
        if (!byDocument.has(docid)) byDocument.set(docid,[]);
        byDocument.get(docid).push(quote);
      }
      for (const [docid,quotes] of byDocument) {
        const quote = node("details");
        quote.append(node("summary",`Document ${docid} (${quotes.length} excerpt${quotes.length===1?"":"s"})`));
        for (const text of quotes) quote.append(node("p",text));
        content.append(quote);
      }
    } else content.append(node("p","No citations recorded.","subtle"));
  }).catch(error => content.replaceChildren(node("p",error.message,"error")));
}

function renderResults() {
  const view = $("results");
  const run = info();
  const next = document.createDocumentFragment();
  fillResults(next, run);
  const sameRun = view.dataset.run === (run?.id ?? "");
  if (sameRun) {
    for (const el of view.querySelectorAll("details[open][data-keep]")) {
      const copy=next.querySelector('details[data-keep="'+el.dataset.keep+'"]');
      if(copy)copy.open=true;
    }
  }
  view.dataset.run = run?.id ?? "";
  const graph=next.querySelector(".task-graph");
  // Keep the interactive diagram mounted while the scoreboard and activity feed poll.
  const mounted=sameRun && graph && view.querySelector(".task-graph");
  if(!mounted)view.querySelector(".task-graph")?.releaseMap?.();
  if (mounted) refreshTaskGraph(mounted,state.graph);
  if (sameRun && view.childNodes.length === next.childNodes.length &&
      [...view.childNodes].every((child, i) => (child===mounted && next.childNodes[i]===graph)
        || child.isEqualNode(next.childNodes[i]))) return;
  const top = view.scrollTop;
  const left = view.scrollLeft;
  const viewportTop = Math.max(0, view.getBoundingClientRect().top);
  const anchors = [...view.querySelectorAll("[data-reading-anchor]")];
  const anchor = sameRun && anchors.find(item => {
    const rect = item.getBoundingClientRect();
    return rect.top <= viewportTop && rect.bottom > viewportTop;
  });
  const offset = anchor ? anchor.getBoundingClientRect().top - viewportTop : 0;
  const focus = view.contains(document.activeElement) && document.activeElement.dataset.key;
  if(mounted) {
    for(const child of [...view.children]) if(child!==mounted) child.remove();
    while(next.firstChild!==graph) mounted.before(next.firstChild);
    graph.remove();
    mounted.after(next);
  } else {
    view.replaceChildren(next);
    if(graph) refreshTaskGraph(graph,state.graph);
  }
  if (focus) [...view.querySelectorAll("[data-key]")].find(el=>el.dataset.key===focus)?.focus({preventScroll:true});
  view.scrollTop = sameRun ? top : 0;
  view.scrollLeft = sameRun ? left : 0;
  if (anchor) {
    const replacement = view.querySelector(`[data-reading-anchor="${anchor.dataset.readingAnchor}"]`);
    if (replacement) {
      const shift = replacement.getBoundingClientRect().top - viewportTop - offset;
      if (top === 0 && view.getBoundingClientRect().top < 0) window.scrollBy(0, shift);
      else view.scrollTop += shift;
    }
  }
}

function fillResults(view, run) {
  if (run?.manifest.kind === "websearch") {
    searchResults(view,run);
    return;
  }
  if (run?.manifest.kind === "webshop") {
    renderWebshopResults(view, run);
    return;
  }
  if (run?.manifest.benchmark) {
    renderBenchmarkResults(view, run);
    return;
  }
  if (!run || !terminal.has(run.status)) {
    view.append(node("p", "Results will appear when the run ends.", "subtle"));
    return;
  }
  if (!state.resultData) {
    view.append(node("div", "", "loading-panel"));
    return;
  }
  const {arms, diagnostics, usage} = state.resultData;
  if (run.status !== "complete") view.append(node("p", "Showing recorded results only.", "subtle"));
  if (run.manifest.error) view.append(node("p", run.manifest.error, "error"));
  if (arms.length) {
    const names = {mage: "MAGE", pcms: "PCMS", mage_plus_concepts: "MAGE + PCMS"};
    const headers = arms.map(({arm}) => names[arm] || arm);
    const counts = arms.map(({result}) => result?.sub_successes);
    const prefix = run.manifest.turns < run.manifest.full_turns;
    view.append(resultTable(["Metric", ...headers], [
      ["Traveler success", ...counts.map((scores) => scores?.length ?
        `${scores.filter(Boolean).length}/${scores.length} (${Math.round(100 * scores.filter(Boolean).length / scores.length)}%)` : "Unscored")],
      [prefix ? "Prefix success" : "Full-group success", ...arms.map(({result}) => {
        const passed = result?.[prefix ? "prefix_success" : "task_success"] ??
          (result?.sub_successes?.length === run.manifest.turns ? result.sub_successes.every(Boolean) : null);
        return typeof passed === "boolean" ? (passed ? "Pass" : "Fail") : "Unscored";
      })],
      ...usageRows(arms.map((arm) => summarizeUsage(arm.usage.rows))),
      ["Elapsed wall time", ...arms.map(({arm}) => armElapsed(arm))],
    ]));
    const total = Math.max(0, ...counts.map((scores) => scores?.length ?? 0));
    if (total) view.append(node("h3", "Traveler outcomes"), resultTable(["Traveler", ...headers],
      Array.from({length: total}, (_, index) => [`${index + 1}`, ...counts.map((scores) =>
        scores?.[index] === undefined ? "—" : scores[index] ? "Pass" : "Fail")])));
  } else {
    if (diagnostics.rows.length) view.append(resultTable(["Case", "Mode", "Checkpoint", "Outcome", "Memory tokens"],
      diagnostics.rows.map((row) => [row.case, row.mode, row.checkpoint,
        typeof row.passed === "boolean" ? (row.passed ? "Correct decision" : "Incorrect decision") :
          `Predecessor ${row.predecessor_present ? "found" : "missing"}, balance ${row.remaining_present ? "found" : "missing"}`,
        String(row.tokens ?? "—")])));
    else view.append(node("p", "No score was recorded.", "subtle"));
    if (usage.rows.length) view.append(node("h3", "Run usage"),
      resultTable(["Metric", "Total"], usageRows([summarizeUsage(usage.rows)])));
  }
  const incomplete = diagnostics.incomplete + usage.incomplete + arms.reduce((sum, arm) => sum + arm.usage.incomplete, 0);
  if (incomplete) view.append(node("p", `${incomplete} incomplete log row(s) omitted.`, "subtle"));
}

async function sync() {
  if (state.polling) return;
  state.polling = true;
  try {
    if (!state.config || $("notice").dataset.source === "poll") await loadConfig();
    state.runs = await api("/api/runs");
    const selected = state.runs.find(r => r.id === (state.selected || comparisonRun)) || state.runs[0];
    if(!selected && !state.selected) {
      $("loading").hidden=true;
      $("run-title").textContent="No runs yet";
      $("run-summary").textContent="Start a new run to track progress and inspect its memory.";
      $("run-status").hidden=true;
      clearNotice("poll");
      return;
    }
    $("run-status").hidden=false;
    void loadFinalTarget(selected);
    // Keep Recent runs and Run history consistent when viewing another run.
    await Promise.all(state.runs.filter(r => r === selected ||
      (r.status === "blocked" && r.search?.blocked?.length)).map(loadSearchRecoveries));
    if (!state.selected && state.runs.length) {
      const target = new URLSearchParams(location.search).get("run");
      selectRun(state.runs.find((run) => run.id === target)?.id || state.runs[0].id);
    }
    renderRuns();
    renderHeader();
    const current = info();
    if (current?.manifest.benchmark) {
      const benchmark = await get("benchmark", {run: current.id});
      if (current.id === comparisonRun && baselineRuns.length && !state.pcmsBaseline) {
        const baselines = await Promise.allSettled(baselineRuns.map((run) => get("benchmark", {run})));
        if (state.selected === current.id) {
          state.pcmsBaseline = new Map(baselines.flatMap((response) => response.status === "fulfilled" ? response.value.groups
            .filter((group) => group.status === "complete" && group.pcms?.sub_successes)
            .map((group) => [group.group, group.pcms.sub_successes]) : []));
        }
      }
      if (state.selected === current.id) {
        const changed = JSON.stringify(benchmark) !== JSON.stringify(state.benchmark);
        state.benchmark = benchmark;
        renderHeader();
        if (state.tab === "results" && changed) renderResults();
        if (state.tab === "results" && !terminal.has(current.status)) {
          await refreshWorkers(current.id, benchmark.groups);
          if (state.selected === current.id && state.tab === "results") renderWorkerProgress(current, benchmark.groups);
        }
      }
    }
    await refreshEvents();
    if (state.tab === "results" && current?.manifest.kind === "websearch" && current.id === state.selected) {
      await loadRetryDetails(current);
      await Promise.all([loadMatchedCosts(current),loadOverviewEvidence(current)]);
      if (current.id === state.selected && state.tab === "results") renderResults();
    }
    if (state.tab === "results" && current?.manifest.kind === "webshop") {
      // Older live lab services expose new artifacts through their file endpoint.
      if (current.webshop && !("mage" in current.webshop) &&
          (state.mageRun !== current.id || Date.now() >= state.mageNextPoll)) {
        const response = await fetch(`/api/file?${new URLSearchParams({run: current.id, path: "mage/comparison.json"})}`);
        if (!response.ok && response.status !== 404) throw new Error(`MAGE comparison HTTP ${response.status}`);
        const comparison = response.ok ? JSON.parse((await response.json()).text) : null;
        if (state.selected === current.id) {
          state.mageComparison = comparison;
          state.mageRun = current.id;
          state.mageNextPoll = Date.now() + (comparison ? 1500 : 30000);
        }
      }
      const mage = current.webshop?.mage || (state.mageRun === current.id ? state.mageComparison : null);
      if (state.selected === current.id) await refreshMageActivity(current, mage);
      if (state.selected === current.id) renderResults();
    }
    if (state.tab === "results" && current?.id === state.selected && terminal.has(current.status)) await refreshResults();
    if (state.tab === "outcomes" && current && current.id === state.selected) renderOutcomes(current);
    if (state.tab === "debug" && current?.id === state.selected) void searchDebugger.refresh(current);
    if (state.tab === "files") await refreshFiles();
    if (state.tab === "memory") void memoryReplay.refresh(current);
    clearNotice("poll");
  } catch (error) { notice(error.message, "poll"); }
  finally { state.polling = false; }
}

async function control(action) {
  if (state.busy || !state.selected) return;
  if (action === "terminate" && !confirm("Terminate the worker now? A provider request already sent may still incur a charge, and its final response may be missing.")) return;
  state.busy = true;
  notice("");
  renderHeader();
  try {
    const data = {run: state.selected, action};
    if (action === "run_to") data.target = $("breakpoint").value;
    const result = await post("control", data);
    state.runs = state.runs.map((run) => run.id === result.id ? {...run, ...result} : run);
    await sync();
  } catch (error) { notice(error.message); }
  finally { state.busy = false; renderHeader(); renderRuns(); }
}

function showExperiment() {
  const choice = $("experiment").value;
  const benchmark = choice === "benchmark";
  const webshop = choice === "webshop";
  const paired = choice === "paired" || benchmark;
  $("memory-budget-field").hidden = webshop;
  $("launch").textContent = webshop ? "Queue pilot" : "Start paused";
  $("launch-note").textContent = webshop ?
    "The pilot uses a 1,024-token memory budget and starts Polza calls automatically after storefront verification." :
    "The worker starts paused before any model request. Resume and Step can incur Polza charges.";
  $("paired-fields").hidden = !paired;
  $("group-fields").hidden = benchmark;
  $("worker-field").hidden = !benchmark;
  $("pcms-read-field").hidden = !benchmark;
  $("repair-checks-field").hidden = !benchmark;
  $("pcms-only-field").hidden = !benchmark;
  if (benchmark) {
    const form = $("experiment").form;
    form.elements.max_steps.value = 40;
    form.elements.memory_tokens.value = 256;
    form.elements.thinking.checked = false;
  }
  $("experiment-description").textContent = {
    shopping: "Use the released Product 4 instruction and the published purchase prefix. Inspect retrieval and budget reconstruction.",
    webshop: "Run 15 MemoryArena shopping bundles with PCMS, shadow checkout reviews and the released storefront scorer.",
    travel: "Inspect proposed and confirmed updates, then compare live travel decisions across memory reads.",
    paired: "Run official MAGE and standalone PCMS against the same travel tools, catalog, scorer, and Polza route.",
    benchmark: "Run all 270 Travel Planning groups. Use the published MAGE score or run a matched MAGE arm.",
  }[choice];
  const missing = (choice === "shopping" && !state.config.shopping_ready) ||
    (choice === "webshop" && !state.config.webshop_ready) || (paired && !state.config.paired_ready);
  $("launch").disabled = missing;
  $("launch-error").hidden = !missing;
  $("launch-error").textContent = missing ? "Required local benchmark files are missing. See the console setup instructions." : "";
}

async function launch(event) {
  event.preventDefault();
  const fields = new FormData(event.target);
  const data = {experiment: fields.get("experiment"), memory_tokens: Number(fields.get("memory_tokens"))};
  if (data.experiment === "paired" || data.experiment === "benchmark") {
    data.max_steps = Number(fields.get("max_steps"));
    data.thinking = fields.has("thinking");
    if (data.experiment === "benchmark") {
      data.workers = Number(fields.get("workers"));
      data.pcms_only = fields.has("pcms_only");
      data.pcms_read_mode = fields.get("pcms_read_mode");
      data.repair_checks_only = fields.has("repair_checks_only");
    } else {
      data.group = Number(fields.get("group"));
      data.turns = fields.get("turns") ? Number(fields.get("turns")) : null;
    }
  }
  $("launch").disabled = true;
  try {
    const result = await post("start", data);
    $("setup").close();
    state.runs = await api("/api/runs");
    selectRun(result.run);
  } catch (error) {
    $("launch-error").textContent = error.message;
    $("launch-error").hidden = false;
  } finally { $("launch").disabled = false; }
}

async function copy(text) {
  try { await navigator.clipboard.writeText(text); }
  catch (error) { notice(`Clipboard unavailable: ${error.message}`); }
}

async function loadConfig() {
  state.config = await api("/api/config");
  $("groups").replaceChildren(...state.config.groups.map(group => new Option(`Group ${group}`, group)));
}

// Read-only Web Search debugger. Joins are confined to one task and question.
// In particular, a later history read never counts as part of the initial prompt.
function webSearchDebug({events=[],actions=[],deltas=[],turn,limit,snapshot}) {
  const prior=snapshot || subspaceSnapshot(deltas,events,turn);
  const local=new Map(),reads=new Map(),progress=new Map(),checks=new Map(),decisions=[];
  let collecting=false;
  for(const {title,data:d} of events) {
    if(!d) continue;
    if(title==="Search question started") collecting=d.turn===turn;
    // Verification events have no turn. Admit only the initial read, and only
    // literal requirement probes (discovery and later recalls use other schemas).
    if(collecting && title==="Jev relevance response" && typeof d.concept==="string") {
      let probe;
      try {probe=JSON.parse(d.concept);} catch {continue;}
      if(typeof probe?.requirement!=="string" || !Object.hasOwn(probe,"owner")) continue;
      for(const [id,value] of Object.entries(d.result?.answers||{})) {
        if(!Number.isFinite(value?.noul))continue;
        if(!checks.has(id)) checks.set(id,new Map());
        checks.get(id).set(d.concept,{...probe,score:value.noul});
      }
    }
    if(d.turn!==turn)continue;
    if(["Packed actor context","Question scored","PCMS indexed intersections"].includes(title)) collecting=false;
    if(title==="Historical evidence retrieved")reads.set(d.step,d);
    if(title==="Recall progress")progress.set(d.step,d);
    if(["Supported constraints decision","Linked field decision","Candidate ranking"].includes(title))decisions.push({title,data:d});
    local.set(title,d);
  }
  const start=local.get("Search question started"), result=local.get("Question scored");
  const index=local.get("PCMS indexed intersections"), pack=local.get("Packed actor context");
  const groups=index?.groups||[], discovery=index?.discovery||{};
  const ranked=Object.entries(discovery).filter(([,score])=>Number.isFinite(score))
    .map(([id,score])=>({id,score})).sort((a,b)=>b.score-a.score);
  const routes=groups.flatMap(g=>g.unresolved_route||[]);
  const owners=new Set(groups.flatMap(g=>g.verified?.intersection||[]));
  const shared=new Set(groups.flatMap(g=>g.passage_intersection||[]));
  const packed=Array.from(new Set(pack?.delivered_ids??index?.selected??[]));
  const omitted=[...new Set(pack?.initial_ids||[])].filter(k=>!packed.includes(k));
  const committed=new Map(),queries=new Map(),hitsById=new Map();
  for(const row of actions) {
    const d=row?.data??row;
    if(d?.turn===turn && Number.isInteger(d.step) && d.step>0)committed.set(d.step,d);
  }
  const steps=[...committed.values()].sort((a,b)=>a.step-b.step).map(d=>{
    const action=d.decision||{},obs=d.observation,read=reads.get(d.step);
    const hits=Object.keys(read?.hits||{});
    for(const id of hits){
      if(!hitsById.has(id))hitsById.set(id,[]);
      hitsById.get(id).push(d.step);
    }
    const query=action.action==="search"?String(action.argument||"").trim().replace(/\s+/g," ").toLowerCase():"";
    const original=queries.get(query);
    if(query && Array.isArray(obs) && !original)queries.set(query,d.step);
    return {step:d.step,type:action.action||"unknown",arg:String(action.argument??""),action,obs,
      err:obs?.error||action.error,original,read,hits,progress:progress.get(d.step)};
  });
  const loops=[];
  for(const s of steps) {
    if(!s.original || !s.err)continue;
    const last=loops.at(-1);
    if(last && last.original===s.original && last.end===s.step-1){last.count++;last.end++;}
    else loops.push({original:s.original,start:s.step,end:s.step,count:1});
  }
  const loop=loops.sort((a,b)=>b.count-a.count || b.end-a.end)[0];
  const docs=new Map();
  for(const [id,p] of prior.entries){
    const doc=String(p.docid);
    if(!docs.has(doc)) {
      const title=prior.docs.get(doc)?.match(/^title:[ \t]*(.+)$/im)?.[1]?.trim();
      docs.set(doc,{doc,title:title||"Document "+doc,ids:[]});
    }
    docs.get(doc).ids.push(id);
  }
  for(const doc of docs.values())doc.ids.sort((a,b)=>(discovery[b]??-1)-(discovery[a]??-1));
  const tokens=pack?.tokens??index?.tokens??null;
  return {turn,limit,prior,sourceCount:prior.entries.size,docs,steps,loop,ranked,packed,omitted,
    tokens,query:start?.query||"",answer:result?.answer??null,result,index,groups,pack,owners,shared,
    routes,checks,hitsById,decisions,discovery,delta:deltas.find(d=>d.session?.turn===turn)};
}

// Optional post-run comparison. Suggest sentences from different returned
// sources only for explicit same-year requests. Never consult reference answers.
function debugYears(data,step) {
  if(!/\bsame (?:calendar )?year\b/i.test(data.query))return [];
  const words=text=>new Set((text.toLowerCase().match(/[\p{L}]{4,}/gu)||[])
    .filter(x=>!["this","that","same","year","when","what","with","from","have","were","which","then"].includes(x)));
  const clause=data.query.split(/[.!?]/).find(s=>/\bsame (?:calendar )?year\b/i.test(s));
  const clues=words(data.query), required=words(clause||data.query), options=[];
  for(const [id,times] of data.hitsById){
    const p=data.prior.entries.get(id);
    if(!p || times[0]>step)continue;
    const body=p.text.replace(/^---\s.*?\s---\s/s,"");
    for(const fragment of body.split(/(?<=[.!?])\s+|[\r\n]+|,\s+(?:and|but)\s+/i)){
      const matches=[...new Set(fragment.match(/\b[12]\d{3}\b/g)||[])];
      if(matches.length!==1)continue;
      const n=[...words(fragment)].filter(w=>clues.has(w)).length;
      const overlap=[...words(fragment)].filter(w=>required.has(w)).length;
      if(n<2||!overlap)continue;
      options.push({id,doc:String(p.docid),year:matches[0],text:fragment.trim(),n:n+overlap});
    }
  }
  options.sort((a,b)=>b.n-a.n||(data.discovery[b.id]??0)-(data.discovery[a.id]??0));
  const first=options[0],second=options.find(x=>x.doc!==first?.doc);
  return second?[first,second].sort((a,b)=>Number(a.year)-Number(b.year)):[];
}

function supportsDebugger(manifest){
  return manifest?.kind==="websearch" && manifest.online_protocol==="online-persistent-subspaces-v2";
}

if(typeof module!=="undefined")Object.assign(module.exports,{webSearchDebug,debugYears,supportsDebugger});

function debugQuestion(id,turn) {
  state.caseSelection={id,turn};
  state.caseFilter="";
  setParameters({case:id,turn:turn+1,filter:null});
  showTab("debug");
}

function createSearchDebugger(){
  const root=$("debug"), board=$("pc-board"), side=$("pc-inspect");
  const taskPicker=$("pc-task"), questionPicker=$("pc-question");
  const stages=["scores","route","join","pack","actor"];
  const byAttr=key=>[...root.querySelectorAll("["+key+"]")];
  const titles=new Set(["Search question started","Question scored","PCMS indexed intersections",
    "Historical evidence retrieved","Packed actor context","Recall progress","Persistent source index",
    "Linked field decision","Candidate ranking","Supported constraints decision","Memory write committed",
    "Source labels unavailable after provider refusal","Recovered incomplete indexing JSON"]);
  const paths={
    doc:'M6 2h8l5 5v15H5V2zM14 2v6h5M9 12h6M9 16h6',
    concept:'M9 10a3 3 0 1 1-6 0 3 3 0 0 1 6 0M21 5a2 2 0 1 1-4 0 2 2 0 1 1 4 0M20 18a3 3 0 1 1-6 0 3 3 0 0 1 6 0M9 9l8-3M8 12l6 5',
    right:'m9 6 6 6-6 6',left:'m15 6-6 6 6 6',down:'m6 9 6 6 6-6',
    clock:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 7v5l3 2',
    alert:'M10.3 4.5a2 2 0 0 1 3.4 0l8.1 14A1.7 1.7 0 0 1 20.3 21H3.7a1.7 1.7 0 0 1-1.5-2.5zM12 9v5M12 17v.4',
    repeat:'m16 2 4 4-4 4M20 6H8a5 5 0 0 0-5 5v1M8 22l-4-4 4-4M4 18h12a5 5 0 0 0 5-5v-1',
    play:'M7 4v16l13-8z',pause:'M7 5v14M17 5v14',
    find:'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0M15 15l6 6',
    archive:'M3 4h18v5H3zM5 9v11h14V9M10 13h4',
    timeout:'M19 4v3l-5 5 5 5v3M5 4v3l5 5-5 5v3M4 3h16M4 21h16',
    jump:'M5 12h14m-6-6 6 6-6 6',back:'M19 12H5m6-6-6 6 6 6',
    fail:'M12 5v9M12 18v1',neq:'M5 9h14M5 15h14M16 4 8 20'
  };

  const view={};
  let source,data,timer,previous,task,turn;
  const count=(n,label)=>n+" "+label+(n===1?"":"s");
  const compact=s=>String(s??"").replace(/\s+/g," ").trim();
  const cut=(s,n)=>s.length>n?s.slice(0,n-1)+"…":s;
  const number=v=>Number.isFinite(v)?v.toFixed(2):"—";
  const tint=(el,key)=>{el.style.setProperty("--key",key);return el;};
  const lavender="var(--lilac)",mint="var(--aqua)",blue="var(--blue)",warn="var(--amber)",red="var(--hot)";
  const origin=id=>String(data.prior.entries.get(id)?.docid??"");
  const color=id=>data.packed.includes(id)?mint:data.hitsById.has(id)?lavender:blue;
  const pageSize=8;
  const spinner=(text)=>{ $("pc-loading").hidden=false;$("pc-loading").textContent=text; };
  function picture(key,size=16){
    const svg=svgNode("svg",{viewBox:"0 0 24 24",width:size,height:size,fill:key==="play"?"currentColor":"none",
      stroke:"currentColor","stroke-width":key==="pause"?3:1.75,"stroke-linecap":"round","stroke-linejoin":"round","aria-hidden":"true"});
    svg.append(svgNode("path",{d:paths[key] || glyphs[key]}));return svg;
  }
  function tool(name,key,fn){
    const b=button("",fn); b.append(picture(key)); b.title=name;b.setAttribute("aria-label",name);return b;
  }
  function textLink(name,fn,key="arrow"){
    const b=button(name,fn,"pc-source");b.append(picture(key,14));return b;
  }
  function optionList(el,items,value){
    const k=JSON.stringify(items);
    if(k!==el.dataset.items){
      el.replaceChildren(...items.map(([v,label])=>new Option(label,v)));
      el.dataset.items=k;
    }
    el.value=String(value);
  }
  function stop(){
    if(timer)clearInterval(timer);
    timer=null;
    $("pc-play").replaceChildren(picture("play"));$("pc-play").setAttribute("aria-label","Play actions");
  }
  function clear(){
    stop();source=null;data=null;previous=null;
    side.replaceChildren();board.replaceChildren();$("pc-replay").hidden=true;
  }
  function params(){
    setParameters({case:task.id,turn:turn+1,at:view.follow?null:view.step,inspect:view.panel,
      evidence:view.pid||null,map:view.mode,groupPage:view.groupPage||null,rankPage:view.rankPage||null});
  }
  function selectTask(id,q){
    state.caseSelection={id,turn:q};state.caseFilter="";
    setParameters({case:id,turn:q+1,filter:null});
    void refresh(info());
  }
  function currentStep(){return data.steps.find(r=>r.step===view.step);}
  function pick(patch,playing=false){
    if(!playing)stop();
    if(patch.panel==="passage" && view.panel!=="passage")previous={...view};
    Object.assign(view,{pid:"",rankPage:0},patch);
    params();render();
  }
  function go(step,playing=false){
    if(!data.steps.some(s=>s.step===step))return;
    pick({step,mode:"all",panel:"step",groupPage:0,follow:false},playing);
  }
  function move(by,playing=false){
    const next=data.steps[data.steps.findIndex(s=>s.step===view.step)+by];
    if(next)go(next.step,playing);
    if(!next || next===data.steps.at(-1))stop();
  }
  function toGraph(key){
    const n=view.mode==="changes"?turn+1:turn;
    const space=key||"";
    state.caseSelection={id:task.id,turn};state.graph=null;
    setParameters({case:task.id,turn:turn+1,graph:"subspaces",space,asof:n||null,browse:null,lookup:null,find:null});
    showTab("results");
    $("results").querySelector(".graph-header")?.scrollIntoView({block:"start"});
  }
  function choose(id){
    if(!passage(id))return;
    pick({panel:"passage",pid:id,follow:false});
  }
  function mainView(mode){
    const panel=mode==="year"?"compare":mode==="changes"?"changes":"scores";
    pick({panel,mode,groupPage:0});
  }
  function back(){
    if(view.panel==="passage"&&previous){const prior=previous; previous=null;pick(prior);}
    else if(view.mode==="changes")mainView("changes");
    else if(data.years.length)mainView("year");
    else mainView("all");
  }
  function showStage(panel){
    pick({panel,mode:"all",groupPage:0});
  }
  function wire(){
    byAttr("data-i").forEach(e=>e.append(picture(e.dataset.i)));
    byAttr("data-stage").forEach(b=>b.onclick=()=>showStage(b.dataset.stage));
    byAttr("data-map").forEach(b=>b.onclick=()=>mainView(b.dataset.map));
    taskPicker.onchange=()=>{
      const next=graphTasks(info()).find(x=>x.id===Number(taskPicker.value));
      if(next)selectTask(next.id,next.turn);
    };
    questionPicker.onchange=()=>selectTask(task.id,Number(questionPicker.value));
    $("pc-outcome").onclick=()=>inspectCase(task.id,turn);
    $("pc-prev").onclick=()=>move(-1);
    $("pc-next").onclick=()=>move(1);
    $("pc-play").onclick=()=>{
      if(timer){stop();return;}
      if(!data?.steps.length)return;
      go(data.steps.at(-1).step===view.step?data.steps[0].step:view.step,true);
      $("pc-play").replaceChildren(picture("pause"));$("pc-play").setAttribute("aria-label","Pause actions");
      timer=setInterval(()=>move(1,true),1800);
    };
    $("pc-follow").onclick=()=>pick({follow:!view.follow,step:data.steps.at(-1)?.step??0,panel:"step",mode:"all",groupPage:0});
    $("pc-loop").onclick=()=>{
      const {start,end}=data.loop;
      go(view.panel==="step"&&view.step>=start&&view.step<end?view.step+1:start);
    };
    new ResizeObserver(()=>{if(data&&state.tab==="debug"){drawGraph();columns();}}).observe(board);
  }

  // Read the same files as Overview. Fetch only complete lines and signed-off
  // index deltas, never worker input or a later question's memory as prior state.
  async function load(g){
    let batch;
    do{
      batch=await get("memory",{run:g.run,case:"task-"+g.id,after:g.offset});
      if(g!==source)return;
      for(const row of batch.events){
        if(titles.has(row.title) || (row.title==="Jev relevance response" &&
            String(row.data?.concept).includes('"requirement"')))g.events.push(row);
      }
      g.offset=batch.next;
    }while(!batch.caught_up);
    try {await graphActions(g);} catch(e){if(e.status!==404||g.actions.length)throw e;}
    if(g!==source)return;
    for(const ev of g.events){
      const i=ev.data?.turn;
      if(ev.title!=="Persistent source index"||!Number.isInteger(i)||i>g.turn||g.deltas.has(i))continue;
      const base="task-"+g.id+"/online-"+(i+1);
      const delta=JSON.parse(await artifactText(g.run,base+"/delta.json"));
      if(g!==source)return;
      if(delta.session?.turn!==i||!delta.memberships)throw new Error("Missing membership data for Q"+(i+1));
      g.deltas.set(i,delta);
    }
    const deltas=[...g.deltas.values()].sort((a,b)=>a.session.turn-b.session.turn);
    if(deltas.some((d,i)=>d.session.turn!==i))throw new Error("A memory checkpoint is missing.");
    const key=[g.turn,g.events.length,g.actions.length,deltas.length,g.live,g.blocked].join("/");
    if(!g.error && key===g.drawn)return;
    const same=data?.turn===g.turn;
    if(!g.snapshot || g.snapshot.through!==Math.min(g.turn,deltas.length))
      g.snapshot=subspaceSnapshot(deltas,g.events,g.turn);
    const fresh=webSearchDebug({...g,deltas});
    const last=fresh.steps.at(-1)?.step??0;
    fresh.years=fresh.result?debugYears(fresh,last):[];
    if(fresh.delta){
      if(!g.after)g.after=subspaceSnapshot(deltas,g.events,g.turn+1);
      fresh.after=g.after;
      fresh.gaps=g.events.filter(e=>e.title==="Source labels unavailable after provider refusal"&&e.data.turn===g.turn)
        .flatMap(e=>e.data.passage_ids||[]);
    }
    data=fresh;
    if(!same){
      const url=new URLSearchParams(location.search);
      const at=Number(url.get("at"));
      const mode=url.get("map") || (data.years.length?"year":"all");
      const pid=url.get("evidence");
      const panel=url.get("inspect");
      const valid=mode==="year"&&data.years.length || mode==="changes"&&data.after || mode==="all";
      const chosen=valid?mode:"all";
      const defaultPanel=chosen==="year"?"compare":chosen==="changes"?"changes":data.index?"scores":"step";
      Object.assign(view,{mode:chosen,step:data.steps.some(row=>row.step===at)?at:last,
        follow:g.live&&!at,groupPage:Math.max(0,parseInt(url.get("groupPage"))||0),
        rankPage:Math.max(0,parseInt(url.get("rankPage"))||0),pid:"",
        panel:stages.includes(panel)||panel==="step"?panel:defaultPanel});
      if(pid && passage(pid)){view.pid=pid;view.panel="passage";}
      root.scrollTop=0;$("pc-details").open=false;
    }else if(view.follow||!view.step)view.step=last;
    if(!view.step&&view.panel==="step")view.panel=data.index?"scores":"actor";
    $("pc-loading").hidden=true;$("pc-replay").hidden=false;
    render(same);g.drawn=key;
  }
  async function refresh(run){
    if(state.tab!=="debug"||!supportsDebugger(run?.manifest))return;
    const tasks=graphTasks(run).sort((a,b)=>a.id-b.id);
    $("pc-outcome").hidden=!tasks.length;
    if(!tasks.length){
      clear();spinner("No question has started yet.");taskPicker.replaceChildren();questionPicker.replaceChildren();
      delete taskPicker.dataset.items;delete questionPicker.dataset.items;return;
    }
    const selected=state.caseSelection;
    task=tasks.find(t=>t.id===selected?.id)||tasks.find(t=>t.active)||tasks[0];
    turn=task.id===selected?.id?Math.min(selected.turn,task.turn):task.turn;
    const live=!!task.active && task.turn===turn,blocked=!!task.blocked && task.turn===turn;
    optionList(taskPicker,tasks.map(t=>[t.id,"Task "+t.id+(t.active?" (active)":"")]),task.id);
    optionList(questionPicker,Array.from({length:task.turn+1},(_,i)=>[i,"Question "+(i+1)]),turn);
    $("pc-current").textContent=blocked?"Provider blocked":live?"Live trace":"Saved replay";
    if(!source || source.run!==run.id || source.id!==task.id || source.turn!==turn){
      clear();spinner("Loading recorded evidence…");
      state.caseSelection={id:task.id,turn};
      setParameters({case:task.id,turn:turn+1});
      source={id:task.id,run:run.id,turn,limit:run.manifest.max_steps,offset:0,actions:[],events:[],deltas:new Map()};
    }
    const g=source;
    g.hold=blocked?run.search.blocked.find(b=>b.id===task.id && b.turn===turn):null;
    const signature=[live,blocked,live?task.step:"",live?task.operation:"",task.done,run.status].join("/");
    if(g.busy || (!g.error && g.signature===signature && (!live || Date.now()<g.refreshAt)))return;
    Object.assign(g,{live,blocked,busy:true});
    try{
      await load(g);
      g.error=false;g.signature=signature;g.refreshAt=Date.now()+6500;
    }catch(error){
      if(source!==g)return;
      g.error=true;
      spinner(error.status===404&&live?"Waiting for the first saved event…":"Could not read the recorded evidence. "+error.message);
      $("pc-loading").append(button("Retry",()=>void refresh(info())));
    }finally{g.busy=false;}
  }
  function passage(id){
    const snapshot=view.mode==="changes"?data.after:data.prior;
    return snapshot?.entries.get(id)||snapshot?.archive.get(id);
  }
  function titleFor(id){
    const p=passage(id);
    return data.docs.get(String(p?.docid))?.title ||
      data.after?.docs.get(String(p?.docid))?.match(/^title:[ \t]*(.+)$/im)?.[1]?.trim() ||
      (p?.docid?"Document "+p.docid:p?.kind||id);
  }
  function textRow(title,text){
    side.append(node("div",title,"pc-caption"),node("div",text,"pc-text"));
  }
  function expand(name,value){
    const d=node("details");
    d.append(node("summary",name),node("pre",typeof value==="string"?value:pretty(value)));
    side.append(d);
  }
  function list(ids,extra=()=>"",target=side){
    const box=node("div","","pc-list");
    let offset=0;
    function more(){
      const next=ids.slice(offset,offset+8);
      for(const id of next){
        const p=passage(id);
        const b=tint(button("",()=>choose(id),"pc-listrow"),color(id));
        const title=titleFor(id);
        const text=node("span",cut(title,32),"pc-rname");
        text.append(node("small",id));b.title=title+(p?"\n"+p.text:"");
        b.append(text,node("b",extra(id)),picture("right",13));b.disabled=!p;
        box.append(b);
      }
      offset+=next.length;
      if(offset<ids.length){
        const b=button("Show more",()=>{b.remove();more();},"pc-source");box.append(b);
      }
    }
    more();target.append(box);
  }
  function pager(offset,total,size,change){
    const page=node("div","","pc-pager");
    const a=tool("Previous page","left",()=>change(offset-1)),b=tool("Next page","right",()=>change(offset+1));
    a.disabled=!offset;b.disabled=(offset+1)*size>=total;
    page.append(a,node("span",(offset*size+1)+"–"+Math.min((offset+1)*size,total)+" of "+total),b);
    return page;
  }
  function heading(title,allowBack=true){
    const h=node("div","","pc-heading");
    h.append(node("h3",title));
    if(allowBack)h.append(tool("Back to evidence","back",back));
    side.append(h);
  }
  function inspectPassage(){
    const id=view.pid,p=passage(id);
    if(!p){heading("Evidence unavailable");return;}
    const doc=String(p.docid);
    const title=titleFor(id);
    heading(cut(title,70));
    side.querySelector("h3").title=title;
    const line=tint(node("div","","pc-line"),color(id));
    line.append(node("span",id),node("strong",Number.isFinite(data.discovery[id])?"Jev "+number(data.discovery[id]):p.kind));
    const quote=tint(node("blockquote",p.text,"pc-passage-text"),ink(doc));
    const year=data.years.find(f=>f.id===id)?.year;
    if(year && view.mode==="year"){
      const i=p.text.indexOf(year);
      if(i>=0)quote.replaceChildren(p.text.slice(0,i),node("mark",year),p.text.slice(i+year.length));
    }
    side.append(line,quote);
    const saved=(p.turns||[p.turn]).filter(Number.isInteger).map(q=>"Q"+(q+1));
    if(saved.length)side.append(node("div","Saved in "+saved.join(", "),"pc-caption"));
    if(p.kind==="source" && view.mode!=="changes"){
      if(data.pack||data.index)side.append(node("div",data.packed.includes(id)?"In initial prompt":
        data.omitted.includes(id)?"Selected but omitted during packing":"Absent from initial prompt","pc-hint"));
      const hits=data.hitsById.get(id)||[];
      if(hits.length)side.append(textLink("First returned at step "+hits[0],()=>go(hits[0])));
    }
    if(p.kind==="source") {
      const n=turn+Number(view.mode==="changes");
      if(n)side.append(textLink("Open in subspaces",()=>toGraph("passage:"+id)));
      if(view.mode!=="changes")for(const c of data.checks.get(id)?.values()||[])
        expand("Requirement score "+number(c.score),c.requirement);
      if(p.labels?.size)expand(count(p.labels.size,"linked concept"),[...p.labels].join("\n"));
      const ids=view.mode==="changes"?[...data.after.entries].filter(([,row])=>String(row.docid)===doc).map(([k])=>k):
        data.docs.get(doc)?.ids;
      if(ids?.length>1 && ids.includes(id)){
        const page=pager(ids.indexOf(id),ids.length,1,i=>choose(ids[i]));
        page.querySelector("span").textContent="Passage "+(ids.indexOf(id)+1)+" of "+ids.length;
        side.append(page);
      }
    }else if(p.references?.length)expand("Supporting quotes",p.references);
  }
  function compareYears(){
    const mismatch=data.years[0].year!==data.years[1].year;
    const line=node("div","","pc-compare");
    line.style.color=mismatch?red:mint;
    line.append(picture(mismatch?"neq":"check",19),node("span",mismatch?"Year mismatch":"Years match"));
    side.append(line,node("div","Post-run comparison of two recalled excerpts. Check that the dates refer to the events in the question.","pc-hint"));
    for(const fact of data.years){
      const item=tint(node("div","","pc-item"),ink(fact.doc));
      const name=node("span",cut(sourceLabel(fact.doc),32));name.title=titleFor(fact.id);
      const h=node("div","","pc-line");h.append(name,node("strong",fact.year));
      const quote=node("blockquote"),at=fact.text.indexOf(fact.year);
      const left=fact.text.slice(0,at),right=fact.text.slice(at+4);
      quote.append("“"+(left.length>78?"…"+left.slice(-76):left),node("mark",fact.year),cut(right,86)+"”");
      const b=textLink(fact.id,()=>choose(fact.id),"right");b.prepend(picture("doc",14));
      item.append(h,quote,b);side.append(item);
    }
  }
  function ranked(){
    const ids=data.ranked.map(r=>r.id);
    heading(ids.length?"Jev ranking":"Source passages",!!data.years.length);
    if(!ids.length){
      side.append(node("div",!turn?"This question started with empty memory.":data.index?
        "No full-archive discovery scores were recorded.":data.sourceCount?
        "No discovery scores recorded for this question.":"No prior source passages were recorded.","pc-hint"));
      ids.push(...data.prior.entries.keys());
    }else if(Number.isFinite(data.index.checked))
      side.append(node("div",count(data.index.checked,"verification check")+" across requirements","pc-hint"));
    if(!ids.length)return;
    const n=6;
    view.rankPage=Math.min(view.rankPage,Math.floor((ids.length-1)/n));
    list(ids.slice(view.rankPage*n,view.rankPage*n+n),k=>number(data.discovery[k]));
    if(ids.length>n)side.append(pager(view.rankPage,ids.length,n,p=>pick({panel:"scores",rankPage:p})));
  }
  function routing(){
    heading(data.routes.length?"Unresolved route":"Routing");
    if(data.routes.length){
      side.append(node("div","PCMS checked the original question after rejecting "+count(data.routes.length,"route")+".","pc-hint"));
      for(const why of new Set(data.routes))textRow("Recorded reason",why);
    }
    if(!data.groups.length)side.append(node("div","No indexed route recorded.","pc-hint"));
    for(const g of data.groups){
      if(g.unresolved_route?.length)continue;
      textRow("Target",g.target);
      if(g.owner)textRow("Owner",g.owner);
      for(const [condition,labels] of Object.entries(g.conditions||{})){
        textRow(condition,labels?.length?labels.join(", "):"No concept labels");
      }
    }
    side.append(textLink("Inspect intersection",()=>showStage("join")));
  }
  function joins(){
    heading("Intersection");
    if(!data.index){side.append(node("div","No recorded intersection.","pc-hint"));return;}
    for(const g of data.groups){
      const shared=g.passage_intersection||[],owners=g.verified?.intersection||[];
      textRow(count(Object.keys(g.conditions||{}).length,"condition"),g.target);
      side.append(node("div",count(owners.length,"shared owner")+", "+count(shared.length,"matching passage"),"pc-caption"));
      if(owners.length)side.append(node("div",owners.join(", "),"pc-text"));
      if(shared.length)list(shared);
      if(g.gaps?.length)expand("Unsatisfied conditions",g.gaps);
      if(g.verified?.memberships)expand("Verified memberships",g.verified.memberships);
    }
    if(data.checks.size){
      const scores=new Map([...data.checks].map(([key,v])=>[key,Math.max(...Array.from(v.values(),x=>x.score))]));
      side.append(node("div","Highest recorded requirement score per passage","pc-caption"));
      list([...scores.keys()].sort((a,b)=>scores.get(b)-scores.get(a)),id=>number(scores.get(id)));
    }
  }
  function packing(){
    heading("Initial memory prompt");
    if(!data.pack&&!data.index){side.append(node("div","No prompt recorded yet.","pc-hint"));return;}
    if(data.packed.length){
      side.append(node("div",count(data.packed.length,"delivered passage"),"pc-hint"));
      list(data.packed);
    }else side.append(node("div",data.pack?.initial_ids?.length===0?
      "No passages reached packing. The token budget did not remove any.":"No passage IDs were delivered.","pc-hint"));
    if(data.omitted.length){
      side.append(node("div","Omitted during packing","pc-caption"));
      list(data.omitted);
    }
    const text=data.pack?.context??data.index?.context;
    if(text)expand("Exact memory prompt",text);
    const first=data.steps.find(s=>s.hits.length);
    if(first)side.append(textLink("First later retrieval at step "+first.step,()=>go(first.step)));
  }
  function actor(){
    heading("Actor decisions");
    if(data.result)textRow("Submitted answer",data.answer||"No answer submitted");
    const tally=(k)=>data.steps.filter(s=>s.type===k&&!s.err).length;
    textRow("Actions",tally("search")+(tally("search")===1?" search, ":" searches, ")+
      count(tally("get_document"),"document")+" opened, "+data.steps.filter(s=>s.err).length+" rejected");
    const recalled=data.steps.filter(s=>s.hits.length);
    if(recalled.length)textRow("Later history reads",count(recalled.length,"read")+", "+
      count([...data.hitsById.keys()].filter(k=>data.prior.entries.has(k)).length,"distinct source passage"));
    if(data.loop)side.append(textLink("First repeat in longest sequence",()=>go(data.loop.start)));
    if(data.result?.citations?.length)expand("Citations",data.result.citations);
    for(const {title,data:record} of data.decisions)expand(title,record);
    for(const s of data.steps.filter(s=>s.type==="recall")){
      side.append(textLink("Recall at step "+s.step+(s.progress?.new?" ("+s.progress.new.length+" new)":""),()=>go(s.step)));
    }
    if(data.steps.length)side.append(textLink("Inspect final recorded step",()=>go(data.steps.at(-1).step)));
  }
  function changes(){
    heading("After question "+(turn+1),false);
    const patch=data.delta.memberships,session=data.delta.session;
    const newIds=Object.keys(session.entries||{}).filter(k=>data.after.entries.has(k));
    textRow("Source passages",data.sourceCount+" before, "+data.after.entries.size+" after");
    textRow("Memory records",Object.keys(patch.added||{}).length+" added, "+(patch.retired||[]).length+" retired");
    if(data.gaps.length){
      side.append(node("div","Saved without inferred labels","pc-note"));list(data.gaps);
    }
    if(newIds.length){
      side.append(node("div",count(newIds.length,"new passage"),"pc-caption"));
      list(newIds);
    }
    if(Object.keys(patch.added||{}).length)expand("New record links",patch.added);
    if(patch.retired?.length)expand("Retired records",patch.retired);
    side.append(textLink("Open checkpoint in subspaces",()=>toGraph("")));
  }
  function inspectStep(){
    const s=currentStep();
    if(!s){heading("Awaiting a saved action");return;}
    const [ic,name,key]=stepStyle(s);
    heading("Step "+s.step);
    const status=node("div","","pc-meta");status.style.color=key;status.append(picture(ic),name);side.append(status);
    if(s.arg)textRow(s.type==="search"?"Search query":"Argument",s.arg);
    if(s.err)textRow("Tool response",String(s.err));
    if(s.original)side.append(textLink("Original search at step "+s.original,()=>go(s.original)));
    if(s.step===data.limit && !data.answer && data.loop)side.append(textLink("Go to repeated searches",()=>go(data.loop.start)));
    if(s.type==="get_document"&&s.obs?.text){
      textRow("Opened document",s.obs.text.match(/^title:[ \t]*(.+)$/im)?.[1]||s.obs.docid);
      expand("Document text",s.obs.text);
    }
    if(Array.isArray(s.obs))expand(count(s.obs.length,"search result"),s.obs);
    if(s.hits.length){
      const next=s.progress?.new||[];
      side.append(node("div",count(s.hits.length,"history hit")+(s.progress?", "+next.length+" new":""),"pc-caption"));
      list(s.hits,id=>number(s.read.scores?.[id]));
    }
    if(s.action.note)textRow("Actor note",s.action.note);
    expand("Recorded action",s.action);
    if(!Array.isArray(s.obs)&&!s.obs?.text&&s.obs)expand("Recorded observation",s.obs);
  }
  function inspect(preserve){
    const old=side.scrollTop;
    const key=[task.id,turn,view.panel,view.pid,view.panel==="step"?view.step:""].join("/");
    const keep=preserve && side.dataset.key===key;
    const open=keep?[...side.querySelectorAll("details[open] summary")].map(s=>s.textContent):[];
    side.dataset.key=key;
    side.replaceChildren();
    const hold=source.hold;
    if(hold&&!data.result)
      side.append(node("div",(hold.reason||"Provider request blocked")+" at step "+hold.step+
        ". This question is unscored.","pc-note"));
    const handlers={scores:ranked,route:routing,join:joins,pack:packing,actor,compare:compareYears,
      changes,step:inspectStep,passage:inspectPassage};
    handlers[view.panel]();
    for(const d of side.querySelectorAll("details"))if(open.includes(d.querySelector("summary")?.textContent))d.open=true;
    side.scrollTop=keep?old:0;
  }
  function ink(doc){
    const i=data.years.findIndex(y=>y.doc===doc);
    return i===0?lavender:i===1?mint:blue;
  }
  function sourceLabel(doc){
    const fact=data.years.find(y=>y.doc===doc);
    const entry=data.prior.entries.get(fact?.id);
    for(const label of entry?.labels||[]){
      const owners=data.prior.spaces.get(label)?.passages.get(fact.id)?.owners;
      if(owners?.size===1)return [...owners][0].replace(/ \[\d+\]$/,"");
    }
    return data.docs.get(doc)?.title||doc;
  }
  function satellites(doc){
    const list=[],seen=new Set([sourceLabel(doc)]);
    for(const id of data.docs.get(doc).ids)for(const label of data.prior.entries.get(id)?.labels||[]){
      for(const name of data.prior.spaces.get(label)?.passages.get(id)?.owners||[]){
        const text=name.replace(/ \[\d+\]$/,"");
        if(seen.has(text))continue;
        seen.add(text);list.push({id,text});
      }
    }
    return list.slice(0,2);
  }

  function drawGraph(){
    const w=board.clientWidth,h=board.clientHeight,foot=$("pc-legend");
    if(!w||!h||!data)return;
    const small=w<440,tight=w<550;
    const prev=document.activeElement?.dataset?.point;
    const drawing=svgNode("svg",{class:"pc-drawing","aria-hidden":"true"});
    board.replaceChildren(drawing);foot.replaceChildren();
    function line(a,b,key,alpha=.5,width=1,dash="none"){
      drawing.append(svgNode("line",{x1:a[0],x2:b[0],y1:a[1],y2:b[1],stroke:key,opacity:alpha,
        "stroke-width":width,"stroke-dasharray":dash}));
    }
    function point(at,kind,key,size,label,content,what,fn,id,slot="",pressed=false){
      const b=tint(button("",fn,"pc-point pc-"+kind),key);
      b.dataset.point=id;b.title=what;
      Object.assign(b.style,{left:at[0]+"px",top:at[1]+"px",width:size[0]+"px",height:size[1]+"px"});
      b.setAttribute("aria-label",what);b.setAttribute("aria-pressed",String(pressed));
      const disc=node("span","","pc-disc");disc.append(content);b.append(disc);
      if(label)b.append(node("span",label,"pc-label "+slot));
      board.append(b);return b;
    }
    function dot(pos,id,key,size,dim=false){
      const b=point(pos,"dot",key,[15,15],"","",id+" "+cut(compact(passage(id)?.text),120),()=>choose(id),
        "passage-"+id,"",view.pid===id);
      b.style.setProperty("--size",size+"px");if(dim&&view.pid!==id)b.style.opacity=".4";
      if(view.pid===id)b.style.zIndex=3;
      return b;
    }
    function tag(key,text,dash=false){
      const el=node("span","","pc-tag");
      el.append(tint(node("i","",dash?"pc-dash":""),key),text);foot.append(el);
    }
    if(view.mode==="year"&&data.years.length){
      const cy=Math.round(h*.49),offset=Math.min(w*(small?.16:.131),95),centers=[];
      data.years.forEach(({id,doc,year},index)=>{
        const col=ink(doc),sign=index?1:-1;
        const yearPos=[w/2+sign*offset,cy],hub=[w/2+sign*w*(small?.29:.315),small?cy-70:cy];
        centers.push(yearPos);
        line(hub,yearPos,col,.55,1.4);
        const leaves=satellites(doc);
        const pins=[[w/2+sign*w*(small?.235:.246),small?53:h*.17],
          [w/2+sign*w*(small?.252:.248),small?h-56:h*.827]];
        const positions=small?
          [[.13,.37],[.172,.683],[.375,.192],[.41,.295],[.39,.68],[.34,.775],[.155,.246],[.057,.36],[.427,.126],[.086,.735],[.398,.566],[.088,.246]]:
          [[-.086,-.111],[-.043,.219],[.079,-.181],[.115,.1],[.041,-.242],[.102,.22],
           [-.041,-.25],[.107,-.049],[.146,-.226],[-.103,.183],[.012,-.15],[.031,.247]];
        const subset=[...new Set([id,...leaves.map(x=>x.id),...data.docs.get(doc).ids])].slice(0,positions.length);
        subset.forEach((pid,j)=>{
          const [x,y]=positions[j];
          const pos=small?[w/2+sign*w*x,h*y]:[hub[0]+sign*w*x,cy+h*y];
          line(hub,pos,col,view.pid===pid?.95:.36,view.pid===pid?1.8:1);
          if(pid===id)line(pos,yearPos,col,.38);
          leaves.forEach((leaf,k)=>{if(leaf.id===pid)line(pos,pins[k],col,.45);});
          dot(pos,pid,col,4+Math.round((data.discovery[pid]??.5)*6));
        });
        const size=tight?40:48;
        const main=point(hub,"main",col,[size,size],sourceLabel(doc),picture("doc",tight?21:24),
          titleFor(id),()=>choose(id),"doc-"+doc,"under");
        main.style.setProperty("--labelw",Math.min(w*.31,172)+"px");
        leaves.forEach((leaf,i)=>{
          line(hub,pins[i],col,.58,1.4);
          const size=tight?27:31;
          const b=point(pins[i],"minor",col,[size,size],leaf.text,picture("concept",16),leaf.text,()=>choose(leaf.id),
            "owner-"+doc+"-"+i,i?"":"above",view.pid===leaf.id);
          b.style.setProperty("--labelw",Math.min(192,w*.43)+"px");
        });
        point(yearPos,"year",col,[tight?49:62,tight?34:39],id,year,"Inspect "+id,()=>choose(id),"date-"+doc,"",view.pid===id);
      });
      const radius=tight?25:32,match=data.years[0].year===data.years[1].year,emphasis=match?mint:red;
      line([centers[0][0]+radius,cy],[centers[1][0]-radius,cy],emphasis,.9,1.6,"4 4");
      point([w/2,cy],"cross",emphasis,[24,24],"Same year?",picture(match?"check":"neq",16),"Compare the two years",()=>mainView("year"),"year","above");
      tag(lavender,"Source 1");tag(mint,"Source 2");tag(emphasis,"Post-run check",true);
    }else{
      const changed=view.mode==="changes";
      const panel=view.panel==="passage"?previous?.panel:view.panel;
      const r=panel==="step"?currentStep():null;
      const hits=new Set(r?r.hits:panel==="pack"?data.packed:panel==="join"?data.shared:
        panel==="route"?data.checks.keys():panel==="actor"?data.hitsById.keys():[]);
      const hitLabel=r?"Step "+r.step+" hits":panel==="join"?"Intersection":panel==="route"?"Checked":"Later retrieval";
      const docs=new Map();
      const add=(id,doc)=>{
        if(!docs.has(doc))docs.set(doc,[]);
        docs.get(doc).push(id);
      };
      if(changed){
        for(const [id,p] of data.after.entries)add(id,String(p.docid));
      }else for(const [doc,g] of data.docs)docs.set(doc,g.ids);
      function status(id){
        if(!changed){
          if(hits.has(id)&&panel!=="pack")return "hit";
          if(data.packed.includes(id))return "packed";
          return "saved";
        }
        const before=data.prior.entries.get(id),after=data.after.entries.get(id);
        if(!before)return "added";
        if([...before.labels].some(k=>!after.labels.has(k)))return "removed";
        if([...after.labels].some(k=>!before.labels.has(k)))return "updated";
        return "saved";
      }
      const colors={saved:blue,hit:lavender,packed:mint,added:mint,removed:red,updated:warn};
      const items=Array.from(docs,([doc,ids])=>{
        const first=ids.find(k=>hits.has(k))||ids.find(k=>status(k)!=="saved")||ids[0];
        const target=ids.includes(view.pid)?view.pid:first;
        const focused=!!r?.obs?.docid && String(r.obs.docid)===doc;
        const priority=focused||ids.some(k=>hits.has(k))?2:ids.some(k=>status(k)!=="saved")?1:0;
        return {doc,ids,target,priority,focused,rank:data.discovery[first]??-1};
      });
      items.sort((a,b)=>b.priority-a.priority || b.rank-a.rank);
      if(!items.length){
        const msg=node("div","","pc-empty");
        msg.append(node("b",turn?"No prior passages recorded":"Empty starting memory"));
        if(r?.type==="search"&&Array.isArray(r.obs))msg.append(node("span",count(r.obs.length,"search result")+" at step "+r.step));
        if(data.delta)msg.append(textLink("Inspect saved changes",()=>mainView("changes")));
        board.append(msg);return;
      }
      const selected=items.findIndex(o=>o.ids.includes(view.pid));
      if(selected>=0)view.groupPage=Math.floor(selected/pageSize);
      view.groupPage=Math.min(view.groupPage,Math.floor((items.length-1)/pageSize));
      const start=view.groupPage*pageSize,page=items.slice(start,start+pageSize);
      const cells=Math.min(small?2:page.length<=6?3:4,page.length);
      const cw=w/cells,ch=h/Math.ceil(page.length/cells),radius=Math.min(80,cw*.37,ch*.33);
      page.forEach(({doc,ids,target,focused,priority},i)=>{
        const cx=(i%cells+.5)*cw,cy=(Math.floor(i/cells)+.43)*ch;
        const col=focused?mint:colors[status(target)];
        const dim=Boolean(view.pid||hits.size)&&!ids.includes(view.pid)&&!priority;
        // Keep every passage inspectable even in very large documents. The
        // visible marks are a bounded sample. The inspector lists all IDs.
        const points=[...new Set([target,...ids.filter(k=>hits.has(k)),...ids])].slice(0,Math.max(8,Math.floor(radius*radius/80)));
        points.forEach((id,j)=>{
          const angle=j*2.399963+i,d=21+(radius-21)*Math.sqrt((j+.5)/points.length);
          const pos=[cx+Math.cos(angle)*d,cy+Math.sin(angle)*d];
          const on=hits.has(id)||view.pid===id;
          const key=colors[status(id)];
          line([cx,cy],pos,key,on?.95:dim?.15:.32,on?2:1);
          dot(pos,id,key,on?9:Math.max(4,(data.discovery[id]??.65)*9),dim);
        });
        const title=titleFor(target);
        const label=title.replace(/ - Wikipedia$/i,"");
        const b=point([cx,cy],"cluster",col,[32,32],label,String(ids.length),title+", "+
          count(ids.length,"passage")+", "+points.length+" shown",()=>choose(target),"doc-"+doc,"",ids.includes(view.pid)||focused);
        b.style.setProperty("--labelw",(cw-6)+"px");b.querySelector(".pc-label").style.top=(radius+21)+"px";
      });
      if(changed){
        tag(mint,"New passage");tag(warn,"Link added");tag(red,"Link removed");tag(blue,"Unchanged");
      }else {
        tag(blue,count(data.sourceCount,"prior passage"));
        if(data.packed.length)tag(mint,"Initial prompt");
        if(panel!=="pack"&&[...hits].some(k=>data.prior.entries.has(k)))tag(lavender,hitLabel);
      }
      if(items.length>pageSize){
        const el=pager(view.groupPage,items.length,pageSize,n=>pick({panel:panel||"scores",groupPage:n,rankPage:view.rankPage}));
        el.className="pc-turn-page";foot.append(el);
      }
    }
    if(prev)Array.from(board.querySelectorAll("[data-point]")).find(b=>b.dataset.point===prev)?.focus({preventScroll:true});
  }
  function stepStyle(s) {
    if(s.step===data.limit && data.result&&!data.answer)return ["timeout","Timed out",red];
    if(s.err)return s.original?["repeat","Repeated search",red]:["fail","Rejected action",warn];
    if(s.type==="finish")return data.result?["check","Submitted",mint]:["clock","Awaiting score",warn];
    if(s.type==="recall")return ["archive","Memory recall",lavender];
    if(s.type==="get_document")return ["doc","Opened document",mint];
    return ["find",s.type==="search"?"Search":s.type,blue];
  }
  function columns(){
    const w=$("pc-steps").clientWidth;
    const max=data?.limit||30;
    $("pc-steps").style.setProperty("--columns",Math.min(max,w<430?10:w<670?15:30));
  }
  function transport(){
    const steps=data.steps,s=currentStep(),i=steps.indexOf(s);
    $("pc-place").value=s?"Step "+s.step+" of "+(data.limit||steps.length):"No saved steps";
    $("pc-prev").disabled=i<=0;$("pc-next").disabled=i<0||i===steps.length-1;
    $("pc-play").disabled=steps.length<2;
    $("pc-follow").hidden=!source.live;
    $("pc-follow").setAttribute("aria-pressed",String(view.follow));
    const jump=$("pc-loop"),loop=data.loop;
    jump.hidden=!loop;
    if(loop)jump.replaceChildren(picture("repeat"),node("span",loop.count===1?"Repeated search":loop.count+" repeats in a row"),picture("right"));
    const strip=$("pc-steps"),summary=$("pc-summary");
    const id=document.activeElement?.dataset?.action;
    strip.replaceChildren();summary.replaceChildren();
    for(const step of steps){
      const [symbol,name,key]=stepStyle(step);
      const b=tint(tool("Step "+step.step+", "+name,symbol,()=>go(step.step)),key);
      b.dataset.action=step.step;
      b.setAttribute("aria-pressed",String(step.step===view.step));strip.append(b);
      if(id===String(step.step))b.focus({preventScroll:true});
    }
    columns();
    if(s){
      const [,label,key]=stepStyle(s);
      const desc=s.err||(s.type==="get_document"?"Document "+s.obs?.docid:
        s.type==="recall"?count(s.hits.length,"history hit"):s.arg);
      const text=node("span",cut(compact(desc),86),"pc-description");text.title=String(desc||"");
      tint(summary,key).append(node("b",label),text);
      if(view.panel!=="step")summary.append(textLink("Inspect step",()=>go(s.step),"right"));
    }
  }
  function render(preserve=false) {
    const query=compact(data.query);
    const ask=query.split(/(?<=[.!?])\s+/).reverse().find(s=>s.endsWith("?"));
    $("pc-title").textContent=cut(ask||query,96)||"Waiting for the question";
    $("pc-full").textContent=data.query;
    $("pc-status").style.color=data.result?.passed?mint:data.result?red:warn;
    const status=data.result?(data.result.passed?"Correct":!data.answer&&data.result.steps>=data.limit?"Timed out":"Incorrect"):
      source.blocked?"Blocked":source.live?"In progress":"Unscored";
    $("pc-status").replaceChildren(picture(data.result?.passed?"check":"clock"),status);
    const pending=turn?"Not recorded":"No prior memory";
    const conditions=data.groups.reduce((n,g)=>n+Object.keys(g.conditions||{}).length,0);
    const results=[data.ranked.length?count(data.ranked.length,"passage"):data.index?"No full scan":pending,
      data.routes.length?"Unresolved":data.index?count(conditions,"condition"):pending,
      data.index?(data.owners.size?count(data.owners.size,"owner"):data.shared.size?count(data.shared.size,"passage"):"0 matches"):pending,
      data.tokens!=null?data.tokens+(data.pack?.token_limit?" / "+data.pack.token_limit.toLocaleString("en-US"):"")+" tokens":"Not recorded",
      data.steps.length+(data.limit?" / "+data.limit:"")+" actions"];
    byAttr("data-stage").forEach((b,i)=>{
      const value=b.querySelector("b"),alert=i===1&&data.routes.length;
      value.textContent=results[i];value.classList.toggle("pc-amber",!!alert);
      if(alert)value.prepend(picture("alert",14));
      b.setAttribute("aria-pressed",String(view.panel===b.dataset.stage||(view.panel==="step"&&i===4)));
    });
    byAttr("data-map").forEach(b=>{
      b.hidden=b.dataset.map==="year"?!data.years.length:b.dataset.map==="changes"?!data.after:false;
      b.setAttribute("aria-pressed",String(b.dataset.map===view.mode));
    });
    board.dataset.mode=view.mode;
    inspect(preserve);transport();drawGraph();
  }
  wire();
  return {refresh,clear};
}
const searchDebugger=typeof document==="undefined"?null:createSearchDebugger();

function boot() {
  void sync();
  setInterval(sync, 1600);
}

if (typeof document !== "undefined") {
  memoryReplay.bindControls();
  for (const tab of views) $(`${tab}-tab`).addEventListener("click", () => showTab(tab));
  for (const [id, action] of Object.entries({resume: "run", pause: "pause", step: "step", stop: "stop", terminate: "terminate"})) {
    $(id).addEventListener("click", () => { void control(action); });
  }
  $("run-to").addEventListener("click", () => { void control("run_to"); });
  try { applyTheme(localStorage.getItem("pcms.theme")); } catch { applyTheme("dark"); }
  $("theme").onclick=()=>{
    applyTheme(document.documentElement.dataset.theme==="dark"?"light":"dark");
    try { localStorage.setItem("pcms.theme", document.documentElement.dataset.theme); } catch {}
  };
  $("open-nav").onclick=()=>setDrawer(true);
  $("close-nav").onclick=$("scrim").onclick=()=>setDrawer(false);
  document.addEventListener("keydown",event=>{
    if(event.key!=="Escape")return;
    if(!$("scrim").hidden)setDrawer(false);
    else if(state.tab==="results")document.querySelector('.map-full [aria-label="Exit full screen"]')?.click();
  });
  matchMedia("(max-width: 930px)").addEventListener("change",()=>setDrawer(false));
  setDrawer(false);
  $("choose-run").addEventListener("click", () => {
    setDrawer(false);
    state.historyLimit = 30;
    $("filter-runs").value = "";
    state.runListKey = "";
    $("history").showModal();
    renderRuns();
    $("run-list").scrollTop=0;
  });
  $("close-history").addEventListener("click", () => $("history").close());
  $("filter-runs").addEventListener("input", () => {
    state.runListKey = "";
    renderRuns();
    $("run-list").scrollTop = 0;
  });
$("filter-files").oninput=()=>{
    state.fileLimit=40;
    setParameters({ledger:$("filter-files").value});
    renderFiles();
    $("file-list").scrollTop=0;
  };

  $("search").addEventListener("input", filterEvents);
  $("kind").addEventListener("change", filterEvents);
  $("events").addEventListener("scroll", () => {
    const list = $("events");
    if ($("follow").checked && list.scrollHeight - list.clientHeight - list.scrollTop > 4) {
      $("follow").checked = false;
    }
  });
  for (const type of ["wheel", "touchmove"]) {
    $("detail").addEventListener(type, () => { $("follow").checked = false; }, {passive: true});
  }
  $("follow").addEventListener("change", () => {
    setParameters({event:null});
    renderEvents();
    const event = visibleEvents().at(-1);
    if ($("follow").checked && event) void selectEvent(event);
  });
  $("raw").addEventListener("click", () => { state.raw = !state.raw; renderDetail(); });
  $("copy-event").addEventListener("click", () => { if (state.detail) void copy(pretty(state.detail)); });
  $("copy-file").addEventListener("click", () => { if (state.page) void copy(state.page.text); });
  $("older").addEventListener("click", () => { if (state.page) void selectFile(state.file, state.page.start); });
  $("latest").addEventListener("click", () => { if (state.file) void selectFile(state.file); });
  $("new-run").addEventListener("click", () => { if (state.config) { setDrawer(false); showExperiment(); $("setup").showModal(); } });
  $("close-setup").addEventListener("click", () => $("setup").close());
  $("cancel-setup").addEventListener("click", () => $("setup").close());
  $("experiment").addEventListener("change", showExperiment);
  $("launch-form").addEventListener("submit", (event) => { void launch(event); });

  void boot();
}
