"""G. One fixed intersection rule on actual Jev matrices at their logged step.

Use the sum of all pairwise products of nonnegative above-median relevance.
Scale each condition by its observed headroom over the median. Equal weight
per field or condition, no guessed scores. Ties follow recorded column order.
Spend exactly the original block's number of opens, always leave room to
submit. Do not mix in any search, new model output, candidate text or gold.
Consensus here means score overlap, not demonstrated joint entailment.

After freezing all ranks, look up local documents at the benchmark cutoff.
Compute added evidence over the entire baseline. Displaced evidence means
only baseline opens displaced in this block (no assumptions about downstream
branches), not everything in later decisions. Scenario conventions follow A.
Report all feasible unseen source ranks even when not chosen. Seeing an
answer span, particularly a short alias, does not imply a correct answer.
"""
import json
import re
from hashlib import sha256
from itertools import combinations
from math import fsum
from statistics import median
from a_sim import RUNS, HOME, lines, read, engine, distribution


def rank(review):
    rows=list(review["scores"].values())
    docs=list(rows[0])
    assert len(docs)==review["pool_size"] and all(r.keys()==rows[0].keys() for r in rows)
    weights=[]
    for r in rows:
        middle=median(r.values())
        delta=max(r.values())-middle
        if delta>0:
            weights.append({d:max(0,r[d]-middle)/delta for d in docs})
    def support(doc):
        return fsum(a[doc]*b[doc] for a,b in combinations(weights,2))
    return sorted(docs,key=lambda d:-support(d))


def freeze(t):
    queries=(e["data"] for e in lines(t/"timeline.jsonl") if e["title"]=="Search question started")
    turn=next(q["turn"] for q in queries if q["final"])
    step=read(t/f"step-{turn}.json")
    rev=step.get("lead_review")
    events=[e["data"] for e in lines(t/"timeline.jsonl") if e["title"]=="Unread sources ranked by constraint" and e["data"]["turn"]==turn]
    if not rev:
        assert not events
        return dict(trigger=False,turn=turn,selected=[],original=[],ranked=[])
    assert len(events)==1 and {k:v for k,v in events[0].items() if k!="turn"}==rev
    n=len(rev["selected"])
    assert 0<n<=rev["open_budget"]==30-rev["step"]
    ranked=rank(rev)
    return dict(trigger=True,turn=turn,step=rev["step"],open_budget=rev["open_budget"],
                original=list(rev["selected"]),ranked=ranked,selected=ranked[:n])


def evaluate(i,t,plan,row,document,mod):
    turn=plan["turn"]
    states=[read(t/f"step-{j}.json") for j in range(turn+1)]
    fin=states[-1]
    original=plan["original"]
    new=plan["selected"]
    ranked=plan.pop("ranked")
    if original:
        start=plan["step"]-1
        block=fin["history"][start:start+len(original)]
        assert all(h["action"]=="get_document" and not h["error"] for h in block)
        assert [h["argument"] for h in block]==original
    opened={d:txt for s in states for d,txt in s["docs"].items()}
    raw=row["answers"][-1]
    gold=mod.extract_exact_answer(raw)
    ans=mod.extract_exact_answer(fin["answer"])
    passed=bool(ans and mod.answer_matches(ans,gold))
    assert passed==read(t/"results.json")[-1]["passed"]
    refs={d for nums in re.findall(r"\[([\d, ]+)\]",raw) for d in re.findall(r"\d+",nums)}
    alts=[mod.normalize_answer(v) for v in mod._split_gold_alternatives(gold)]
    def match(txt):
        s=" "+mod.normalize_answer(txt)+" "
        return any(len(a)>=3 and " "+a+" " in s for a in alts)
    baseline_hits=[d for d,txt in opened.items() if match(txt)]
    pool_refs={}
    pool_hits={}
    titles={}
    for rank,d in enumerate(ranked,1):
        text=document(d)
        if d in opened:
            assert opened[d]==text
        if d in refs:
            pool_refs[d]=rank
        if match(text):
            pool_hits[d]=rank
        if d in pool_refs or d in pool_hits:
            titles[d]=" ".join(text[:145].split())
    extra={d:r for d,r in pool_refs.items() if d not in opened}
    extra_hits={d:r for d,r in pool_hits.items() if d not in opened}
    new_refs=[d for d in new if d in extra]
    new_spans=[d for d in new if d in extra_hits]
    gain=bool(new_spans and not baseline_hits)
    displaced=set(original)-set(new)
    lost_refs=sorted(displaced&refs)
    lost_cited=sorted(displaced&{str(c["docid"]) for c in fin["citations"]})
    loss=fix=0.
    if passed and displaced:
        loss=.25 if lost_cited else .12 if lost_refs else .05
    if not passed and new:
        fix=(.45 if new_refs else .25) if gain else (.10 if new_refs else 0.)
        if not ans or lost_refs:
            fix/=2
    note=(f"Additional references {new_refs}, additional answer spans {new_spans}. "
          f"Unopened reference ranks {extra}. Displaced citations {lost_cited}."
          if ranked else "No saved final Jev lead matrix. No change.")
    return dict(id=i,**plan,passed=passed,evidence=note,p_fix=fix,p_loss=loss,
                pool_size=len(ranked),reference_ids=sorted(refs),pool_ref_ranks=pool_refs,
                missed_ref_ranks=extra,missed_span_ranks=extra_hits,original_answer_docs=baseline_hits,
                new_refs=new_refs,new_answer_spans=new_spans,answer_gain=gain,
                displaced_refs=lost_refs,displaced_cites=lost_cited,titles=titles)


def main():
    tasks={}
    for glob in ("*20261227*eligible-rival","*20261227*unseen-02","*20261228*unseen-03"):
        (run,)=RUNS.glob(glob)
        for key in read(run/"manifest.json")["task_ids"]:
            if key!=65:
                assert key not in tasks
                tasks[key]=run/f"task-{key}"
    assert len(tasks)==43
    plans={k:freeze(path) for k,path in sorted(tasks.items())}
    print("Frozen",sha256(json.dumps(plans,sort_keys=True).encode()).hexdigest(),flush=True)
    document,mod,env=engine()
    data={r["id"]:r for r in lines(env.STAGE/"data.jsonl")}
    rows=[evaluate(k,tasks[k],plan,data[k],document,mod) for k,plan in plans.items()]
    assert sum(r["passed"] for r in rows)==21
    (HOME/"g.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for r in rows:
        if r["trigger"]:
            print(r["id"],r["passed"],len(r["selected"]),r["pool_size"],r["evidence"],r["missed_span_ranks"])
    for name,g in [("fixes",[r for r in rows if not r["passed"]]),
                   ("losses",[r for r in rows if r["passed"]]),("net",rows)]:
        print(name,len(g),"triggers",sum(r["trigger"] for r in g),
              "opens",sum(len(r["selected"]) for r in g),
              "gain",sum(bool(r["new_refs"] or r["answer_gain"]) for r in g),
              "expected",sum(r["p_fix"]-r["p_loss"] for r in g),distribution(g))


if __name__=="__main__":
    main()
