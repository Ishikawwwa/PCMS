"use strict";

function memorySnapshot(events, step) {
  const records = new Map();
  const sources = new Map();
  let rows = {};
  let read = null;
  let selection = null;
  let turn = null;
  let readTurn = null;
  let comparison = null;
  let recall = null;
  let review = null;
  for (const event of events.slice(0, step)) {
    const data = event.data;
    if (["PCMS traveler turn ended", "Product scored", "Question scored"].includes(event.title)) {
      turn = data.turn + 1;
    } else if (["PCMS traveler task prepared", "Product session started", "Search question started"].includes(event.title)) {
      turn = data.turn;
    } else if (event.title === "Incoming evidence" && data.evidence) {
      sources.set(data.evidence.id, data.evidence);
    } else if (event.title === "Memory write committed") {
      for (const record of data.memories) records.set(record.id, record);
      rows = data.current_rows || {};
    } else if (["Resolved evidence references", "Selected concept evidence", "Resolved retrieval scope"].includes(event.title)) {
      selection = data;
      read = null;
    } else if (event.title === "Candidate working memory" && read) {
      read = {...read, working:data};
    } else if (event.title === "PCMS indexed intersections" && read) {
      read = {...read, indexed:data};
    } else if (event.title === "Request entity subspaces" && read?.snapshot_sha256) {
      read = {...read,requestEntities:data};
    } else if (["PCMS concept set operations", "PCMS overlapping subspaces"].includes(event.title) && read?.snapshot_sha256) {
      read = {...read, projection:data};
    } else if (event.title === "PCMS relational intersections" && read?.projection) {
      read = {...read, projection:{...data, selected:read.projection.selected, direct:read.projection.context}};
    } else if (event.title === "Independent clue plan" && read) {
      read = {...read, clues:data, rankings:[]};
    } else if (event.title === "Clue ranked" && read?.clues) {
      read = {...read, rankings:[...read.rankings, data]};
    } else if (event.title === "Combined clues" && read?.clues) {
      read = {...read, combined:data};
    } else if (event.title === "Evidence states" && read) {
      read = {...read, epistemic:data};
    } else if (event.title === "Contradiction review") {
      review = data;
    } else if (event.title === "Historical evidence retrieved") {
      recall = data;
    } else if (event.title === "Recall progress" && recall?.step === data.step) {
      recall = {...recall, progress:data};
    } else if (event.title === "Candidate comparison") {
      comparison = data;
    } else if (event.title === "Frozen final context") {
      read = data;
      readTurn = data.source_turn;
    } else if (event.title === "Packed actor context") {
      read = data;
      readTurn = turn;
    }
  }
  return {records: [...records.values()], sources, rows, read, selection, readTurn, comparison, recall, review};
}

function rowLabel(field, record) {
  return record.subject ? JSON.parse(field)[1] : field;
}

function constraintTables(rows) {
  const tables = new Map();
  for (const [owner, fields] of Object.entries(rows)) {
    const families = new Map();
    for (const [field, record] of Object.entries(fields)) {
      const family = record.constraint_family;
      if (!family || record.status !== "confirmed") continue;
      if (!families.has(family)) families.set(family, []);
      const prefix = `constraint / ${family} / `;
      const label = rowLabel(field, record);
      families.get(family).push([label.startsWith(prefix) ? label.slice(prefix.length) : label, record]);
    }
    const groups = [...families].filter(([, entries]) => entries.length >= 2);
    const legacy = Object.entries(fields).filter(([, record]) => !Object.hasOwn(record, "constraint_family"));
    if (legacy.length) groups.push(["Recorded rows", legacy]);
    const observations = Object.entries(fields)
      .filter(([, record]) => record.subject && !record.constraint_family)
      .map(([field, record]) => [rowLabel(field, record), record]);
    if (observations.length) groups.push(["Other linked rows", observations]);
    if (groups.length) tables.set(owner, groups);
  }
  return tables;
}

// Passage IDs in an indexed read identify source spans. A stored record ID
// identifies a write. Keep both identities intact, even for the same document.
function passageView(read) {
  if(!read?.indexed && !read?.source_lines?.length) return null;
  const lines=new Map();
  for(const line of read.source_lines || []) {
    const match=typeof line==="string" && line.match(/^\[source\s+([^,\]\s]+)[^\]]*\]\s*([\s\S]*)/);
    if(match) lines.set(match[1],match[2]);
  }
  const sent=new Set(read.delivered_ids || []);
  const ids=[...new Set([...(read.initial_ids || []),...sent])];
  if(!ids.length || (!read.indexed && !ids.some(id=>lines.has(id))))return null;
  const conditions=[];
  for(const group of read.indexed?.groups || []) {
    for(const name of Object.keys(group.conditions || {})){
      conditions.push({target:group.target,name,scores:group.passage_scores?.[name] || {}});
    }
  }
  return {ids,sent,lines,conditions};
}

if (typeof module !== "undefined") module.exports = {memorySnapshot, constraintTables, passageView};

const memoryReplay = (() => {
  let run, activeCase, generation = 0, busy = false, loaded = false;
  let events = [], offset = 0, step = 0, error = "", concept = "", search = "", limit = 40;
  let focusedRecord = null, focusedPassage=null, layer="records";
  let tablesOpen = false, tableOwner = "", mapFilter="", mapPart=0, rowLimit=30, requestedStep=null;
  const make = (tag, text, cls) => node(tag, text, cls);
  // Only format generated captions. Raw notes and evidence stay verbatim.
  const caption=(tag,fields,cls="")=>{
    const item=make(tag,"",cls);
    item.classList.add("caption");
    item.append(...runMetadata(...fields.split(" · ")));
    return item;
  };

  function detail(title, value) {
    const section = make("details");
    section.append(make("summary", title), make("pre", typeof value === "string" ? value : pretty(value)));
    return section;
  }

  function showIndexed(card, result) {
    const list = items => items.length ? items.join(", ") : "None";
    const separate=result.groups.some(g=>g.constraint_rankings);
    card.append(make("h3","Passage and entity intersections"),
      caption("p",result.checked+" evidence checks · "+result.tokens+" tokens · "+
        (separate?"Independent Jev rankings":result.expanded?"Expanded search for missing clues":"Used stored links"),"subtle"));
    if (result.coverage) {
      const c=result.coverage;
      if (c.new != null) {
        card.append(caption("p",c.new+" new passages · "+c.reused+" reused · "+c.relinked+
          " with updated links · "+c.examined+" sent for indexing","subtle"));
      } else {
        card.append(caption("p",c.previous+" sources with existing owners · "+c.assigned+" newly assigned · "+
          (c.examined-c.assigned)+" without owners","subtle"));
      }
    }
    result.groups.forEach((g, i) => {
      const row = make("details");
      row.open = i === 0;
      row.append(caption("summary",g.target+" · "+g.verified.intersection.length+" verified owners"),
        caption("p","Same passage · "+list(g.passage_intersection)),
        caption("p","Candidate owners · "+list(g.candidates.entities.intersection)),
        caption("p","Same owner after Jev · "+list(g.verified.intersection)));
      for (const b of g.bundles) {
        const sent=result.delivered.some(x=>x.group===i && x.owner===b.owner);
        row.append(make("strong",b.owner+" → "+list(b.ids)+(sent?" · sent together":" · incomplete in prompt")));
      }
      if (g.unresolved_route) row.append(make("p","Routing failed. Jev received the entire request as one condition."));
      for (const b of g.partial_bundles || []) {
        row.append(caption("p","Partial · "+b.owner+" · "+b.matched.length+"/"+Object.keys(g.conditions).length+
          " conditions · "+list(b.ids)+(b.ids.every(id=>result.selected.includes(id))?" · sent together":" · incomplete in prompt")));
      }
      for (const [condition, labels] of Object.entries(g.conditions)) {
        const clue = make("details");
        clue.append(make("summary",condition),
          caption("p","Concepts · "+list(labels)),
          caption("p","Stored passages · "+list(g.candidates.passages[condition])),
          caption("p","Matching passages · "+list(Object.keys(g.passage_scores[condition]))));
        const ranking=g.constraint_rankings?.[condition];
        if (ranking) {
          const top=Object.entries(ranking.top).sort((a,b)=>b[1]-a[1]);
          clue.append(make("p","Jev scanned "+ranking.scanned+" passages for this condition"),
            caption("p","Shortlist · "+list(top.map(([id,score])=>id+" ("+score.toFixed(2)+")"))),
            caption("p","Shortlisted, verified and sent · "+list(top.map(([id])=>id)
              .filter(id=>result.selected.includes(id) && g.passage_scores[condition][id]>0.5))));
        }
        for (const [owner, evidence] of Object.entries(g.verified.memberships[condition])) {
          clue.append(make("p",owner+" → "+list(evidence.support||[])));
        }
        row.append(clue);
      }
      card.append(row);
    });
    card.append(detail("Initial memory sent to the actor",result.context || "Empty context"));
  }

  function showEntities(card, {entities,spans}, projection) {
    const rows = Object.entries(entities).sort((a,b)=>Number(Boolean(b[1].wanted.length))-Number(Boolean(a[1].wanted.length)));
    const block=make("details");
    block.open=!projection;
    block.append(make("summary",rows.length+" request entities and their clues"));
    card.append(make("h3","Request entity subspaces"));
    for (const [id,row] of rows) {
      const field=row.wanted.join(", ");
      const count=projection?.memberships?.matches[id];
      const label=row.existing_key ? "Stored · "+id+(id===row.mention?"":" ("+row.mention+")") : (row.references?"Request only · ":"")+id+" · "+row.mention;
      if(field) card.append(make("p",label+"  →  "+field));
      const info=make("details");
      const status=count===undefined?"":count?" · "+count+" source matches":" · unresolved";
      info.append(make("summary",label+status));
      if(field) info.append(caption("strong","Requested · "+field));
      if(row.record_ids?.length) info.append(caption("p","Original records · "+row.record_ids.join(", ")));
      if(row.source_ids?.length) info.append(caption("p","Linked passages · "+row.source_ids.join(", ")));
      if(row.references?.length>1) info.append(caption("p","Mentions · "+row.references.join(", ")));
      if(row.attributes?.length) info.append(caption("p","Attributes · "+row.attributes.join(", ")));
      for(const key of row.spans) info.append(make("p",spans[key]));
      block.append(info);
    }
    card.append(block);
  }

  function showOverlap(card, {view, selected, observations, tokens, context, memberships, request}, query) {
    const display = id => request ? id+" · "+request.entities[id].mention : id;
    const spaces = Object.entries(view.spaces);
    const shared = ids => spaces.filter(([,members]) => ids.every(id=>members.includes(id))).map(([label])=>label).join(" · ");
    const groups = Object.entries(view.groups);
    const shown = groups.filter(([g,ids])=>view.judgments[g]>0.5 && ids.every(id=>selected.includes(id)));
    card.append(make("h3","Overlapping subspaces"),
      caption("p",shown.length+" verified pairs shown · "+selected.length+" excerpts · "+tokens+"/1024 tokens","subtle"));
    const coverage = make("details");
    coverage.append(make("summary",request ? "Evidence by entity" : "Request and "+view.focus.length+" retrieval clues"),make("p",query));
    const wrap = make("div","","concept-sets");
    const table = make("table","","memory-state-table");
    const head = table.createTHead().insertRow();
    head.append(make("th","Query concept"));
    if (memberships) head.append(make("th","Archive matches"));
    head.append(make("th","Shortlist matches"),make("th","In prompt"));
    const rows = table.createTBody();
    for (const clue of view.focus) {
      const row = rows.insertRow();
      row.append(make("th",display(clue)));
      if (memberships) row.insertCell().textContent = String(memberships.matches[clue]);
      const matches = view.matches[clue];
      row.insertCell().textContent = String(matches.filter(k=>observations[k].kind==="source").length);
      const cell = row.insertCell();
      const ids = selected.filter(k=>matches.includes(k) && observations[k].kind==="source");
      cell.dataset.state = ids.length ? "supported" : "unknown";
      if (ids.length) {
        const info = make("details");
        info.append(make("summary",String(ids.length)));
        for (const id of ids) info.append(caption("p",id+" · Jev "+view.scores[clue][id].toFixed(2)+" · "+observations[id].text));
        cell.append(info);
      } else cell.textContent = "0";
    }
    wrap.append(table);
    coverage.append(wrap,make("p","Counts include source passages scoring above 0.5 for each query concept. Previews and carried-over context are excluded.","subtle"));
    card.append(coverage);
    if (memberships) {
      const arrived = memberships.promoted.filter(id=>selected.includes(id));
      card.append(make("h4","Memberships before selection"),
        caption("p",memberships.sources+" sources · "+memberships.checks+" Jev checks · "+memberships.chosen.length+" sources shortlisted"),
        caption("p",memberships.promoted.length+" sources promoted · "+arrived.length+" reached the actor","subtle"),
        detail("Which sources changed?",{...memberships, in_prompt:arrived}));
    }
    for (const [g,ids] of shown) {
      card.append(make("p",ids.join(" ↔ ")+"   ·   "+shared(ids)+"   ·   Jev "+view.judgments[g].toFixed(2)));
    }
    for (const id of selected) {
      const row = observations[id];
      const prefix = memberships?.promoted.includes(id) ? "Promoted · " : "";
      card.append(detail(prefix+id+" · "+(row.kind==="source"?"source":"unverified preview")+" · "+shared([id]),row.origin+"\n"+row.text));
    }
    card.append(detail("Initial memory sent to the actor",context),
      detail("Shortlisted concept memberships",view.spaces),
      detail("Query matches and scores",{matches:view.matches,scores:view.scores}),
      detail("All pair checks",groups.map(([g,ids])=>({ids,shared:shared(ids),score:view.judgments[g]}))),
      detail("Original candidate observations",observations));
  }

  function showSets(card, {sets, plan, context, tokens, selected, candidates, direct}) {
    const subjects = [...plan.order, ...sets.excluded];
    const labels = ids => ids.map(id => sets.names[id]).join(", ") || "none";
    const match = sets.complete_conditions ? labels(sets.intersection) : "unresolved (incomplete conditions)";
    card.append(caption("h3", sets.paths ? "Relational intersections" : "Concept sets · initial recall"),
      caption("p", `Possible union · ${labels(sets.union)}`),
      caption("p", `Supported intersection · ${match}     /     Excluded · ${labels(sets.excluded)}`));
    if (sets.paths) card.append(make("p",
      sets.paths.filter(p=>!p.rejected).length+" new links from "+sets.paths.length+" proposed paths", "subtle"));
    if (subjects.length) {
      const wrapper = make("div", "", "concept-sets");
      const table = make("table", "", "memory-state-table");
      const head = table.createTHead().insertRow();
      head.append(make("th", "Condition"));
      for (const id of subjects) head.append(make("th", id+" · "+sets.names[id]));
      const rows = table.createTBody();
      for (const [k, clue] of Object.entries(sets.clues)) {
        const row = rows.insertRow();
        row.append(make("th", k+" · "+clue));
        for (const id of subjects) {
          const cell = row.insertCell();
          const state = sets.states[id][k];
          cell.dataset.state = state;
          const links = sets.rows.filter(link => link.clue === k && link.entity === id);
          if (!links.length) { cell.textContent = state; continue; }
          const info = make("details");
          info.append(make("summary", state+(links.some(link=>link.via) ? " · joined" : "")));
          for (const link of links) {
            const via=link.via;
            if (via) info.append(make("p",sets.names[id]+" → "+via.role+" → "+via.owner),
              caption("p",via.edge+" · Relationship "+via.edge_score.toFixed(2)),
              detail("Relationship source",candidates[via.edge].text));
            info.append(caption("p",link.record + (link.score == null ? "" : " · Jev "+link.score.toFixed(2)) + " · " + link.quote));
            if (via) info.append(detail("Fact source",candidates[link.record].text));
          }
          cell.append(info);
        }
      }
      wrapper.append(table);
      card.append(wrapper);
    } else {
      card.append(make("p","No subject could be linked to a condition.", "subtle"),
        detail("Indexed conditions", sets.clues));
    }
    for (const target of plan.targets.slice(0,3)) {
      if (context.includes("[Missing link "+target.entity+" / "+target.clue+"] "+target.query))
        card.append(caption("p", `Suggested lookup · ${target.entity} / ${target.clue} · ${target.query}`));
    }
    if (sets.paths) card.append(detail("Path checks and rejection reasons",sets.paths),
      detail("Before relational intersections",direct));
    if (sets.rejected.length) card.append(detail("Rejected direct links or conditions ("+sets.rejected.length+")",
      {rejected:sets.rejected, proposed:selected}));
    card.append(detail("Initial PCMS context · "+tokens+" tokens", context));
  }

  function passageGraph(data) {
    const {ids,sent,lines,conditions}=data;
    const container=make("section","","memory-graph evidence");
    const area=make("div","","memory-map");
    const inspector=make("aside","","memory-node-detail");
    const scroller=make("div","","memory-map-rows");
    const table=make("table","","membership passage-table");
    table.setAttribute("aria-label","Jev relevance by condition and source passage");
    const head=table.createTHead().insertRow();
    head.append(make("th",conditions.length?"Request condition":"Passage"));
    const show=id=>{
      focusedPassage=id;
      inspector.replaceChildren(make("h3","Passage inspector"),make("code",id,"subtle"),
        make("span",sent.has(id)?"Delivered":"Omitted","memory-mark "+(sent.has(id)?"delivered":"omitted")));
      const line=lines.get(id);
      inspector.append(line?make("pre",line):make("p","No passage text was recorded in this context.","subtle"));
      for(const b of table.querySelectorAll("button"))b.setAttribute("aria-pressed",String(b.dataset.passage===id));
    };
    const cell=(id,label,title,kind)=>{
      const pick=button(label,()=>{
        $("memory-follow").checked=false;
        setParameters({memory:activeCase,step,layer:"passages",passage:id});
        show(id);
      },kind);
      pick.dataset.passage=id;
      pick.title=title;
      pick.setAttribute("aria-label",title);
      return pick;
    };
    for(const id of ids) {
      const col=make("th");
      col.scope="col";
      col.append(cell(id,id,"Inspect passage "+id,"record-key"));
      head.append(col);
    }
    const grid=table.createTBody();
    for(const {target,name,scores} of conditions) {
      const tr=grid.insertRow();
      const label=make("th",name);
      label.scope="row";
      label.title=[target,name].filter(Boolean).join("\n");
      tr.append(label);
      for(const id of ids) {
        const td=tr.insertCell();
        const score=scores[id];
        if(!Number.isFinite(score)) {
          td.textContent="—";
          td.title="No Jev score recorded for this pair";
          continue;
        }
        td.append(cell(id,score.toFixed(2),name+", passage "+id+", Jev "+score,"score-cell"));
      }
    }
    const disposition=grid.insertRow();
    disposition.append(make("th","Actor context"));
    for(const id of ids) {
      const td=disposition.insertCell();
      td.append(cell(id,sent.has(id)?"Sent":"Omitted","Passage "+id+(sent.has(id)?" delivered":" omitted"),
        sent.has(id)?"good":"warning"));
    }
    scroller.append(table);
    const heading=make("div","","section-title");
    heading.append(make("h3",conditions.length?"Jev relevance":"Retrieved passages"));
    if(conditions.length)heading.append(make("span","Dashes indicate no recorded score","subtle"));
    area.append(heading,scroller);
    container.append(area,inspector);
    show(ids.includes(focusedPassage)?focusedPassage:ids[0]);
    return container;
  }

  function render() {
    const event = events[step - 1];
    const body = $("memory-body");
    const select = $("memory-case");
    $("memory-slider").max = events.length;
    $("memory-slider").value = step;
    $("memory-prev").disabled = step === 0;
    $("memory-next").disabled = step >= events.length;
    $("memory-status").textContent = error || (event
      ? `Step ${step} of ${events.length}   ${event.title} (#${event.seq})`
      : loaded ? (events.length ? "Initial state" : "No memory events recorded for this case yet.")
        : (select.options.length ? "Loading memory history…" : "Waiting for a case trace…"));
    const wasOpen=body.querySelector(".intersections")?.open;
    const rawOpen=body.querySelector(".memory-raw-details")?.open;
    body.replaceChildren();
    if (!events.length) return;

    if (event?.title === "MAGE execution state") {
      const snapshot = make("section", "", "memory-card");
      snapshot.append(make("h3", `MAGE active node ${event.data.active_node ?? "—"}`));
      const button = make("button", "Load recorded tree and context");
      const selectedRun = run, selectedCase = activeCase;
      button.onclick = async () => {
        button.disabled = true;
        try {
          const row = await get("memory-event", {run: selectedRun, case: selectedCase, offset: event.offset});
          if (!snapshot.isConnected) return;
          for (const [label, value] of Object.entries({
            "Tree nodes": row.data.nodes, "Summaries": row.data.summaries,
            "Stored context": row.data.stored_context, "Recent context": row.data.raw_context,
          })) snapshot.append(detail(label, value));
          button.remove();
        } catch (e) { button.textContent = e.message; button.disabled = false; }
      };
      snapshot.append(button);
      body.append(snapshot);
      return;
    }

    const {records, sources, rows, read, selection, readTurn, comparison, recall, review} = memorySnapshot(events, step);
    if (read?.snapshot_sha256) {
      const card = make("section", "", "memory-card");
      if (read.indexed) showIndexed(card, read.indexed);
      if (read.requestEntities) showEntities(card, read.requestEntities, read.projection);
      if (read.projection?.view) showOverlap(card,read.projection,read.query);
      else if (read.projection) showSets(card,read.projection);
      if (read.working) {
        const {step: at, pins, rows: candidates} = read.working;
        card.append(caption("h3","Candidate memory · step "+at+" · "+pins.length+"/5 pins"));
        if (!candidates.length) card.append(make("p","No linked candidates yet."));
        for (const candidate of candidates) {
          card.append(caption("strong",candidate.id+" · "+candidate.subject));
          if (!candidate.evidence.length) card.append(caption("p","Stored · available through recall"));
          for (const cell of candidate.evidence) {
            card.append(caption("p",cell.clue+" · "+cell.relation+" · "+cell.passage));
          }
        }
      }
      if (read.clues) {
        card.append(make("h3","Independent clues"));
        read.clues.queries.forEach((query,index)=>{
          const ranking = read.rankings.find(r=>r.step===index+1);
          card.append(make("strong",(index+1)+" · "+query));
          if (ranking) card.append(make("p",ranking.ranked.slice(0,3).map(h=>
            h.id+" · "+h.score.toFixed(2)).join("   ") || "No matches"));
        });
        if (read.combined) {
          card.append(make("h3","Shared phrases"));
          for (const hit of read.combined.shared_phrases) card.append(
            caption("p",hit.phrase+" · clues "+hit.clues.join(", ")+" · documents "+hit.documents.join(", ")));
          if (!read.combined.shared_phrases.length) card.append(make("p","No shared phrases across distinct documents"));
        }
      }
      if (read.epistemic) {
        const view = read.epistemic;
        card.append(caption("h3", "Evidence states · step "+view.step),
          make("pre", view.context || "No packed evidence"));
        for (const b of view.beliefs) card.append(
          caption("strong", b.subject+" · "+b.state), make("p",b.check));
      }
      if (review) {
        const v=review.verdict;
        card.append(caption("h3","Contradiction review · step "+review.step),
          caption("strong",review.answer+" · "+v.status+(review.blocked?" · blocked":"")),
          make("p",v.reason));
        if (v.requirement) card.append(caption("p","Required · "+v.requirement));
        if (v.quote) card.append(caption("p",v.source+" · "+v.quote));
        card.append(caption("p","Next action · "+review.next_action+" · "+review.argument));
      }
      if (recall) {
        card.append(caption("h3","Historical evidence · step "+recall.step+(recall.cached?" · cached":"")),
                    make("p",recall.focus));
        if (recall.progress) {
          const progress = recall.progress;
          card.append(make("p",progress.new.length+" of "+progress.returned+" records new"+
            (progress.stalled?" · Recall paused until another action succeeds":"")));
        }
        const hops = recall.multihop;
        const path = hops?.paths[hops.selected];
        const semantic = hops?.mode === "semantic";
        if (semantic) {
          card.append(caption("h3","Jev semantic discovery · "+hops.scanned+" passages scanned"),
                      make("p",Object.keys(hops.paths).length+" pairs ranked · "+
                        (path ? path.start+" → "+path.end+" · Jev pair "+path.score.toFixed(2) : "Kept direct evidence")));
        } else if (hops) {
          card.append(caption("h3","Multi-hop discovery · "+Object.keys(hops.paths).length+" paths ranked"),
                      caption("p",path ? path.start+" → "+path.concept+" → "+path.end+" · Jev pair "+path.score.toFixed(2)
                                    : "Kept direct evidence"));
        }
        for (const [id,hit] of Object.entries(recall.hits)) {
          const status = read.epistemic?.states?.[id];
          const label = status ? hit.kind+" · "+status : hit.kind === "decision" ? "unverified decision" : hit.kind;
          const rank = semantic && path?.start === id ? "first hop · Jev "+path.start_score.toFixed(2)
            : semantic && path?.end === id ? "second hop · Jev "+path.end_score.toFixed(2)
            : path?.end === id ? "second hop" : "Jev "+recall.scores[id].toFixed(2);
          card.append(make("strong","Q"+(hit.turn+1)+" · "+label+" · "+id+" · "+rank),
                      make("p",hit.text.slice(0,400)));
        }
      }
      if (comparison) {
        const table = (labels,rows) => {
          const el = make("table","","memory-state-table");
          const head = el.createTHead().insertRow();
          for (const label of labels) head.append(make("th",label));
          const body = el.createTBody();
          for (const cells of rows) {
            const tr = body.insertRow();
            for (const text of cells) tr.insertCell().textContent = text || "—";
          }
          return el;
        };
        card.append(caption("h3", "Independent searches · step "+comparison.step),
          table(["Route","Search","Candidate","Source"],Object.entries(comparison.branches).map(
            ([route,b])=>[route,b.query,b.candidate,b.document])));
        if (comparison.rows.length) card.append(make("h3","Evidence by candidate"),
          table(["Candidate","Constraint","Assessment","Passage"],comparison.rows.map(
            r=>[r.candidate,r.constraint,r.status,r.passage])));
        if (comparison.selected) card.append(caption("h3","Selected subject · "+comparison.selected));
      }
      card.append(caption("h3", "Frozen input · original question " + (readTurn + 1)),
        make("p", read.query));
      if (read.projection || read.indexed) {
        const {projection, indexed, ...original} = read;
        card.append(detail("Original context and hash before set operations", original));
      } else card.append(caption("h3", comparison ? "Frozen context · memory route and comparison" : "Frozen memory context"),
        make("pre", read.context.replace(/^\[confirmed\]/gm, "[source]") || "Empty context"),
        make("p", "Recall is frozen for this replay. Follow disputed clues in Timeline under Search action.", "subtle"),
        detail("Original packed context and input hash", read));
      if (event.title !== "Frozen final context") card.append(detail(event.title, event.data));
      body.append(card);
      return;
    }
    const concepts = new Map();
    for (const record of records) for (const name of new Set(record.concepts)) {
      if (!concepts.has(name)) concepts.set(name, []);
      concepts.get(name).push(record);
    }
    const selected = new Set([...(selection?.required_ids || []), ...(read?.initial_ids || [])]);
    const delivered = new Set(read?.delivered_ids || []);
    const added = new Set(event?.title === "Memory write committed" ? event.data.memories.map(r => r.id) : []);
    const passages=passageView(read);
    const overview=make("div","","memory-overview");
    const count=(n,label)=>{
      const part=make("span");
      part.append(make("b",n)," "+label);
      overview.append(part);
    };
    count(concepts.size, concepts.size===1?"concept":"concepts");
    count(records.length,records.length===1?"record":"records");
    if (selection || read) count(passages?new Set(read.initial_ids || []).size:selected.size,passages?"passages selected":"selected");
    if (read) count(delivered.size,"delivered");
    if(read?.token_limit>0) {
      const meter=progressSegment("Actor memory budget used",read.tokens,read.token_limit);
      meter.className="memory-budget";
      overview.append(meter,make("span",`${read.tokens} of ${read.token_limit.toLocaleString()} tokens`));
    }
    body.append(overview);
    const graph = make("section", "", "memory-graph");
    const map = make("div", "", "memory-map");
    const mapHeader = make("div", "", "memory-map-header");
    mapHeader.append(make("h3", "Concept map"));
    const tablePanel = make("section", "", "memory-card memory-table-view");
    tablePanel.hidden = !tablesOpen || !rows || !Object.keys(rows).length;
    const tableButton = make("button", "Concept tables");
    const tables=constraintTables(rows);
    tableButton.hidden=!tables.size;
    if(!tables.size)tablePanel.hidden=true;
    tableButton.setAttribute("aria-expanded", String(tablesOpen));
    tableButton.onclick = () => {
      tablesOpen = !tablesOpen;
      tablePanel.hidden = !tablesOpen;
      tableButton.setAttribute("aria-expanded", String(tablesOpen));
      if (tablesOpen) tablePanel.scrollIntoView({block: "nearest"});
    };
    mapHeader.append(tableButton);
    const mapSearch = make("input");
    mapSearch.type = "search";
    mapSearch.value=mapFilter;
    mapSearch.placeholder = "Find a concept or record";
    mapSearch.setAttribute("aria-label", "Find a concept or record on the map");
    mapHeader.append(mapSearch);
    const legend = make("div", "", "memory-legend");
    const colors = {stored: "Stored", added: "New write", selected: "Selected",
      delivered: "Delivered", omitted: "Omitted", superseded: "Superseded"};
    for (const [key, label] of Object.entries(colors)) legend.append(make("span", label, `memory-mark ${key}`));
    const mapRows = make("div", "", "memory-map-rows");
    const pager=make("div","","map-pager");
    const card = make("aside", "", "memory-node-detail");
    const routed = new Set(selection?.concepts || read?.concepts || []);

    function recordState(record) {
      if (delivered.has(record.id)) return "delivered";
      if (selected.has(record.id)) return read ? "omitted" : "selected";
      if (added.has(record.id)) return "added";
      const current = rows[record.table]?.[record.row];
      return current && current.id !== record.id && ["confirmed", "withdrawn"].includes(record.status)
        ? "superseded" : "stored";
    }

    function showRecord(record) {
      focusedRecord = record?.id ?? null;
      card.replaceChildren(make("h3", "Record inspector"));
      for (const marker of mapRows.querySelectorAll("button[data-record]")) {
        marker.setAttribute("aria-pressed", String(marker.dataset.record === focusedRecord));
      }
      if (!record) {
        card.append(make("p", "Select a record on the map to see its content and concept links.", "subtle"));
        return;
      }
      card.append(make("code", record.id, "subtle"), make("span",record.status,"subtle"),
        make("span", colors[recordState(record)], `memory-mark ${recordState(record)}`),
        make("pre", record.text));
      if (record.subject) {
        card.append(make("p", [...new Set([record.subject,record.table,rowLabel(record.row,record)].filter(Boolean))].join(", "), "subtle"));
      }
      const links = make("div", "", "memory-concept-links");
      for (const name of new Set(record.concepts)) links.append(button(name,()=>filterMap(name),"row-link"));
      if(links.childElementCount)card.append(make("h4","Linked concepts"),links);
      const score = selection?.scores?.[record.id];
      if (typeof score === "number") card.append(make("p", `Jev relevance ${score.toFixed(2)}`, "subtle"));
      if (sources.has(record.source)) card.append(detail("Original evidence", sources.get(record.source).text));
    }

    const statuses=new Set(records.map(recordState));
    for (const mark of [...legend.children]) {
      if(![...statuses].some(status=>mark.classList.contains(status))) mark.remove();
    }
    const position=new Map(records.map((record,i)=>[record.id,i+1]));
    function pin(record) {
      $("memory-follow").checked=false;
      setParameters({memory:activeCase,step,record:record.id});
      showRecord(record);
    }
    function filterMap(value) {
      mapFilter=mapSearch.value=value;
      mapPart=0;
      rowLimit=30;
      $("memory-follow").checked=false;
      setParameters({concept:value,memory:activeCase,step,record:null});
      drawMap();
    }
    const pageSize=24;
    function drawMap(restore=false) {
      const term=mapFilter.toLowerCase().trim();
      const ordered=[...concepts].sort(([a],[b])=> Number(routed.has(b))-Number(routed.has(a))||a.localeCompare(b));
      const shown=ordered.filter(([name,members])=>!term||name.toLowerCase().includes(term)||
        members.some(r=>`${r.id} ${r.text}`.toLowerCase().includes(term)));
      const linked=new Set(shown.flatMap(([,members])=>members.map(r=>r.id)));
      const matches=records.filter(r=>linked.has(r.id));
      if(restore) {
        const pos=matches.findIndex(r=>r.id===focusedRecord);
        const focus=matches.findIndex(r=>delivered.has(r.id));
        const recent=Math.max(0,matches.length-1);
        mapPart=Math.floor((!$("memory-follow").checked && pos>=0 ? pos :
          focus>=0 && !added.size ? focus : recent)/pageSize);
      }
      const pages=Math.ceil(matches.length/pageSize);
      mapPart=Math.max(0,Math.min(mapPart,pages-1));
      const page=matches.slice(mapPart*pageSize,(mapPart+1)*pageSize);
      const subset=new Set(page.map(r=>r.id));
      const visible=shown.filter(([,members])=>members.some(r=>subset.has(r.id)));
      mapRows.replaceChildren();
      pager.replaceChildren();
      if(!visible.length) {
        showRecord(null);
        mapRows.append(make("p",records.length?"No matching concepts or records.":"No records have been written yet.","subtle"));
        return;
      }
      const table=make("table","","membership");
      if(page.length>14) table.classList.add("dense");
      table.setAttribute("aria-label","Concept membership by record");
      const headings=table.createTHead().insertRow();
      const first=make("th","Concept");
      first.scope="col";
      headings.append(first);
      for(const record of page) {
        const cell=make("th");
        cell.scope="col";
        const open=button(String(position.get(record.id)),()=>pin(record),"record-key");
        open.dataset.record=record.id;
        open.setAttribute("aria-label","Record "+record.id);
        open.title=record.id;
        cell.append(open);
        headings.append(cell);
      }
      const body=table.createTBody();
      for(const [name,members] of visible.slice(0,rowLimit)){
        const ids=new Set(members.map(r=>r.id));
        const tr=body.insertRow(), label=make("th");
        label.scope="row";
        if(routed.has(name))tr.className="routed";
        const choose=button(name,()=>filterMap(mapFilter===name?"":name),"concept-name");
        choose.title=(routed.has(name)?"Routed concept. ":"")+"Filter by "+name;
        label.append(choose);
        tr.append(label);
        for (const record of page) {
          const td=tr.insertCell();
          if(!ids.has(record.id))continue;
          const status=recordState(record);
          const marker=button("",()=>pin(record),"memory-node "+status);
          marker.dataset.record=record.id;
          marker.title=`${record.id} (${colors[status]})\n${record.text.slice(0,180)}`;
          marker.setAttribute("aria-label",`${name}, record ${position.get(record.id)}, ${colors[status]}`);
          td.append(marker);
        }
      }
      mapRows.append(table);
      if(visible.length>rowLimit)mapRows.append(button("Show more concepts",()=>{
        rowLimit+=30;
        drawMap();
      },"show-more"));
      if(pages>1) {
        function change(by){
          mapPart+=by;
          rowLimit=30;
          $("memory-follow").checked=false;
          drawMap();
          setParameters({record:focusedRecord,memory:activeCase,step});
        }
        const prev=button("Previous",()=>change(-1),"quiet");
        const next=button("Next",()=>change(1),"quiet");
        prev.disabled=!mapPart;
        next.disabled=mapPart===pages-1;
        pager.append(prev,make("span",`Records ${mapPart*pageSize+1}–${mapPart*pageSize+page.length} of ${matches.length}`),next);
      }
      const current=page.find(r=>r.id===focusedRecord)
        || page.find(r=>delivered.has(r.id)) || page.find(r=>added.has(r.id)) || page.at(-1);
      showRecord(current);
      if(restore && current) {
        const head=table.querySelector(".record-key[aria-pressed=true]");
        requestAnimationFrame(()=>{
          if(!head?.isConnected || !head.matches('[aria-pressed=true]'))return;
          if(head.offsetParent?.offsetLeft>mapRows.clientWidth-34) mapRows.scrollLeft=head.offsetParent.offsetLeft-mapRows.clientWidth/2;
        });
      }
    }
    mapSearch.oninput=()=>filterMap(mapSearch.value);
    mapSearch.onfocus=()=>{$("memory-follow").checked=false;};
    drawMap(true);
    if(!records.length)card.hidden=true;
    map.append(mapHeader,legend,mapRows,pager);
    graph.append(map, card);
    if(passages) {
      const choices=make("div","","switches map-layers");
      const sourceGrid=passageGraph(passages);
      const syncLayer=()=>{
        const showing=layer==="passages";
        graph.hidden=showing;
        sourceGrid.hidden=!showing;
        tablePanel.hidden=showing || !tablesOpen || !tables.size;
        for(const control of choices.children)control.setAttribute("aria-pressed",String(control.dataset.layer===layer));
      };
      for(const [key,name] of [["records","Stored records"],["passages","Retrieved passages"]]){
        const toggle=button(name,()=>{
          layer=key;
          $("memory-follow").checked=false;
          setParameters({memory:activeCase,step,layer:key==="records"?null:key,passage:null});
          syncLayer();
        });
        toggle.dataset.layer=key;
        choices.append(toggle);
      }
      body.append(choices,graph,sourceGrid);
      syncLayer();
    } else body.append(graph);

    const owners = [...tables.keys()].sort((a, b) => a.localeCompare(b));
    tablePanel.append(make("h3", "Concept tables"));
    if (!owners.length) tablePanel.append(make("p", "No grouped constraints or subject-linked rows at this step.", "subtle"));
    else {
      const picker = make("select");
      picker.setAttribute("aria-label", "Table owner");
      picker.append(...owners.map(owner => new Option(owner, owner)));
      if (owners.includes(tableOwner)) picker.value = tableOwner;
      const table = make("table", "", "memory-state-table");
      const head = make("thead");
      const headings = make("tr");
      for (const name of ["Subject", "Scope or field", "Source evidence", "Status"]) {
        const heading = make("th", name);
        heading.scope = "col";
        headings.append(heading);
      }
      head.append(headings);
      table.append(head);
      const renderTable = () => {
        table.replaceChildren(head);
        for (const [family, entries] of tables.get(picker.value)) {
          const group = make("tbody");
          const headingRow = make("tr");
          const heading = make("th", family);
          heading.scope = "rowgroup";
          heading.colSpan = 4;
          headingRow.append(heading);
          group.append(headingRow);
          for (const [field, record] of entries) {
            const row = make("tr");
            const subject = make("td", record.subject || "—");
            if (record.subject) {
              const link = make("button", record.subject);
              link.type = "button";
              link.onclick = () => {
                filterMap(record.subject);
                pin(record);
                map.scrollIntoView({block: "nearest"});
              };
              subject.replaceChildren(link);
            }
            const cell = make("td");
            cell.append(detail(record.text, `${record.id}\n${record.source}`));
            row.append(subject, make("td", field), cell, make("td", record.status));
            group.append(row);
          }
          table.append(group);
        }
      };
      picker.onchange = () => { tableOwner = picker.value; renderTable(); };
      renderTable();
      tablePanel.append(picker, table);
    }
    if(tables.size)body.append(tablePanel);
    if(read?.indexed) {
      const summary=make("details","","intersections");
      const indexCard=make("section","","memory-card");
      showIndexed(indexCard,read.indexed);
      const title=indexCard.querySelector("h3");
      summary.append(make("summary",title?.textContent || "Indexed evidence"),indexCard);
      title?.remove();
      summary.open=!!wasOpen;
      body.append(summary);
    }

    const columns = make("div", "", "memory-columns");
    const inventory = make("section", "", "memory-card memory-inventory");
    const header = make("h3", "Memory records");
    const filters = make("div", "", "memory-filters");
    const selector = make("select");
    selector.setAttribute("aria-label", "Filter by concept");
    selector.append(new Option("All concepts", ""));
    for (const [name, members] of [...concepts].sort(([a], [b]) => a.localeCompare(b))) {
      selector.append(new Option(`${name} (${members.length})`, name));
    }
    selector.value = concepts.has(concept) ? concept : "";
    const input = make("input");
    input.type = "search";
    input.placeholder = "Search memory records";
    input.setAttribute("aria-label", "Search memory records");
    input.value = search;
    const stage = make("select");
    stage.setAttribute("aria-label", "Filter by retrieval outcome");
    stage.append(new Option("All records", ""));
    if (added.size) stage.append(new Option("Added at this step", "added"));
    if (!passages && selected.size) stage.append(new Option("Selected", "selected"));
    if (!passages && read) stage.append(new Option("Delivered", "delivered"), new Option("Selected and omitted", "omitted"));
    stage.hidden=stage.options.length<2;
    filters.append(selector, stage, input);
    const list = make("div", "", "memory-records");
    function renderRecords() {
      const needle = search.trim().toLowerCase();
      const stageMatches = {"": () => true, added: id => added.has(id), selected: id => selected.has(id),
        delivered: id => delivered.has(id), omitted: id => selected.has(id) && !delivered.has(id)};
      const matching = records.filter(r => stageMatches[stage.value](r.id) &&
        (!selector.value || r.concepts.includes(selector.value)) &&
        (!needle || [r.id, r.source, r.text, ...r.concepts].join(" ").toLowerCase().includes(needle)));
      matching.sort((a,b) => Number(added.has(b.id)) - Number(added.has(a.id)) ||
        Number(selected.has(b.id)) - Number(selected.has(a.id)) || b.step - a.step);
      list.replaceChildren();
      if (!matching.length) list.append(make("p", "No matching records.", "subtle"));
      for (const r of matching.slice(0, limit)) {
        const item = make("details", "", "memory-record");
        const summary = make("summary");
        const text = r.text.replace(/\s+/g, " ");
        summary.append(make("span", text.length > 150 ? `${text.slice(0, 147)}…` : text));
        const tags = [r.status];
        const current = rows[r.table]?.[r.row];
        if (current && current.id !== r.id && ["confirmed", "withdrawn"].includes(r.status)) tags.push("superseded");
        if (added.has(r.id)) tags.push("added");
        if (delivered.has(r.id)) tags.push("delivered");
        else if (selected.has(r.id)) tags.push(read ? "selected and omitted" : "selected");
        summary.append(caption("small", tags.join(" · "), delivered.has(r.id) ? "memory-delivered" : "subtle"));
        item.append(summary, make("pre", r.text),
          caption("p", `${r.id} · ${r.concepts.join(", ")}`, "subtle"));
        const source = sources.get(r.source);
        if (source) item.append(detail(`Source ${r.source}`, source.text));
        list.append(item);
      }
      if (matching.length > limit) {
        const more = make("button", `Show more (${matching.length - limit} remaining)`);
        more.onclick = () => { limit += 40; renderRecords(); };
        list.append(more);
      }
    }
    selector.onchange = () => { concept = selector.value; limit = 40; renderRecords(); };
    stage.onchange = () => { limit = 40; renderRecords(); };
    input.oninput = () => { search = input.value; limit = 40; renderRecords(); };
    renderRecords();
    inventory.append(header, filters, list);

    const why = make("aside", "", "memory-card memory-step");
    why.append(make("h3", "Step details"));
    if (event?.data.query) why.append(detail("Request", event.data.query));
    if (read) {
      const session = activeCase?.startsWith("task-") ? "question" : activeCase?.startsWith("bundle-") ? "product session" : "traveler";
      why.append(make("h3", readTurn === null ? "What reached the actor" : `What reached ${session} ${readTurn + 1}`),
        make("pre", read.context || "No recalled evidence was delivered."));
      const omitted = [...selected].filter(id => !delivered.has(id));
      if (omitted.length) why.append(detail(`Selected and omitted (${omitted.length})`, omitted));
      if (read.packing_decisions) why.append(detail("Packing decisions", read.packing_decisions));
    } else if (selection) {
      why.append(make("p", "Selection recorded. Continue to the packing step to see what reached the actor.", "subtle"));
    }
    if (event) why.append(detail("Recorded event", event.data));
    if (sources.size) why.append(detail(`Source evidence (${sources.size})`, [...sources.values()]));
    if (Object.keys(rows).length) why.append(detail("Current table rows", rows));
    columns.append(inventory, why);
    const recordedDetails = make("details", "", "memory-raw-details");
    recordedDetails.append(make("summary", "Actor context, records, and raw events"), columns);
    recordedDetails.open=!!rawOpen;
    body.append(recordedDetails);
  }

  function reset(caseId) {
    activeCase = caseId;
    events = [];
    offset = step = 0;
    loaded = false;
    error = concept = search = "";
    focusedRecord = focusedPassage = null;
    layer="records";
    tableOwner = "";
    tablesOpen=false;
    mapFilter="";mapPart=0;rowLimit=30;requestedStep=null;
    limit = 40;
    generation++;
    $("memory-follow").checked = true;
    $("memory-jump").replaceChildren(new Option("Jump to…", ""));
  }

  async function refresh(info) {
    if (!info) return;
    if (run !== info.id) {
      run = info.id;
      reset(undefined);
      $("memory-case").replaceChildren();
      render();
    }
    if (busy || (loaded && terminal.has(info.status))) return;
    busy = true;
    let version = generation;
    try {
      const cases = info.manifest.benchmark || ["webshop","websearch"].includes(info.manifest.kind) ? await get("memory-cases", {run}) : [""];
      if (version !== generation) return;
      const selector = $("memory-case");
      if (JSON.stringify(cases) !== JSON.stringify([...selector.options].map(o => o.value))) {
        selector.replaceChildren(...cases.map(id => {
          const match = id.match(/group-(\d+)\/attempt-(\d+)/);
          const label = id.startsWith("task-") ? "Task " + id.slice(5) : id.startsWith("bundle-") ? `Bundle ${id.slice(7)}` : "Run timeline";
          return new Option(match ? `Group ${Number(match[1])}, attempt ${match[2]}` : label, id);
        }));
      }
      if (!cases.length) { render(); return; }
      if (!cases.includes(activeCase)) {
        const params=new URLSearchParams(location.search);
        const requested=params.get("memory");
        reset(cases.includes(requested)?requested:cases[0]);
        if(!requested || requested===activeCase) {
          mapFilter=params.get("concept") || "";
          focusedRecord=params.get("record") || null;
          focusedPassage=params.get("passage") || null;
          layer=params.get("layer")==="passages"?"passages":"records";
          if(/^\d+$/.test(params.get("step"))) {
            requestedStep=Number(params.get("step"));
            $("memory-follow").checked=false;
          }
        }
        version = generation;
      }
      selector.value = activeCase;
      let changed = false;
      for (let page = 0; page < 12; page++) {
        const data = await get("memory", {run, case: activeCase, after: offset});
        if (version !== generation) return;
        offset = data.next;
        const start = events.length;
        events.push(...data.events);
        data.events.forEach((event, i) => {
          if (["Memory write committed", "Packed actor context", "Frozen final context", "PCMS indexed intersections", "Request entity subspaces", "PCMS concept set operations", "PCMS relational intersections", "PCMS overlapping subspaces", "Historical evidence retrieved", "Recall progress", "Evidence states", "Candidate working memory", "Independent clue plan", "Clue ranked", "Combined clues", "Clue handoff", "Contradiction review", "Candidate comparison", "PCMS traveler turn ended", "Product scored", "Question scored"].includes(event.title)
              || event.kind === "error") {
            $("memory-jump").append(new Option(`#${event.seq}  ${event.title}`, start + i + 1));
          }
        });
        changed ||= data.events.length > 0;
        loaded = data.caught_up;
        if (loaded) break;
      }
      if(requestedStep!=null && (loaded || events.length>=requestedStep)) {
        step=Math.min(events.length,requestedStep);
        requestedStep=null;
        render();
        return;
      }
      if ($("memory-follow").checked) step = events.length;
      if (changed && !$("memory-follow").checked && !error && $("memory-body").firstChild) {
        $("memory-slider").max = events.length;
        $("memory-next").disabled = step >= events.length;
      } else if (changed || error || !$("memory-status").textContent.includes("Step")) {
        error = "";
        render();
      }
    } catch (e) {
      if (version === generation) { error = e.message; render(); }
    } finally { busy = false; }
  }

  function seek(value) {
    $("memory-follow").checked = false;
    step = Math.max(0, Math.min(events.length, value));
    requestedStep=null;
    setParameters({step,memory:activeCase,record:null,passage:null});
    render();
  }

  function bindControls() {
    $("memory-case").onchange = () => {
      reset($("memory-case").value);
      setParameters({step:null,memory:activeCase,concept:null,record:null,layer:null,passage:null});
      render(); void refresh(info());
    };
    $("memory-prev").onclick = () => seek(step - 1);
    $("memory-next").onclick = () => seek(step + 1);
    $("memory-slider").oninput = event => seek(Number(event.target.value));
    $("memory-jump").onchange = event => {
      if (event.target.value) seek(Number(event.target.value));
      event.target.value = "";
    };
    $("memory-follow").onchange = () => {
      setParameters({memory:activeCase,step:$("memory-follow").checked?null:step,record:null,passage:null});
      if ($("memory-follow").checked) { requestedStep=null;step = events.length; render(); }
    };
    $("memory-body").addEventListener("click",event=>{
      if(event.target.closest("details,button,input,select")) {
        $("memory-follow").checked=false;
        setParameters({memory:activeCase,step});
      }
    });
    for (const type of ["wheel", "touchmove"]) {
      $("memory").addEventListener(type, () => { $("memory-follow").checked = false; }, {passive: true});
    }
  }

  return {refresh, bindControls};
})();
