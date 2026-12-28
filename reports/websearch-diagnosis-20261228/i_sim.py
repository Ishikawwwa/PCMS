"""I. Greedy marginal Jev coverage on the frozen pools audited by G.

Preserve the first original lead, then greedily maximize summed per-condition
maxima. Constant rows have no marginal gain. Ties follow original column order.
The complete ordering is recorded for diagnostics only. Opens stop at the size
of the original block. G's post-freeze document checks and scenario apply.
Print the separate late observation without adding it to the locked i.json.
"""
import json
from hashlib import sha256
from math import fsum
from statistics import median
from g_sim import RUNS, HOME, lines, read, engine, distribution, freeze, evaluate


def cover(scores, first):
    remaining=list(next(iter(scores.values())))
    rows=[]
    for r in scores.values():
        mid=median(r.values())
        delta=max(r.values())-mid
        if delta>0:
            rows.append({d:max(0,r[d]-mid)/delta for d in remaining})
    best=[0.0]*len(rows)
    ranked=[]
    def gain(d):
        return fsum(max(0,row[d]-v) for row,v in zip(rows,best))
    while remaining:
        d=first if not ranked else max(remaining,key=gain)
        if ranked and gain(d)==0:
            return ranked+remaining
        ranked.append(d)
        remaining.remove(d)
        best=[max(v,row[d]) for row,v in zip(rows,best)]
    return ranked


def plan_for(t):
    plan=freeze(t)
    if plan["trigger"]:
        matrix=read(t/f'step-{plan["turn"]}.json')["lead_review"]["scores"]
        order=cover(matrix,plan["original"][0])
        assert sorted(order)==sorted(plan["ranked"])
        plan.update(ranked=order,selected=order[:len(plan["original"])])
    return plan


def main():
    tasks={}
    for glob in ("*20261227*eligible-rival","*20261227*unseen-02","*20261228*unseen-03"):
        (run,)=RUNS.glob(glob)
        for i in read(run/"manifest.json")["task_ids"]:
            assert i not in tasks
            tasks[i]=run/f"task-{i}"
    assert len(tasks)==44
    plans={k:plan_for(t) for k,t in sorted(tasks.items())}
    print("Frozen",sha256(json.dumps(plans,sort_keys=True).encode()).hexdigest(),flush=True)
    document,mod,env=engine()
    data={r["id"]:r for r in lines(env.STAGE/"data.jsonl")}
    scores={i:evaluate(i,tasks[i],p,data[i],document,mod) for i,p in plans.items()}
    late=scores.pop(65)
    print("Separate",json.dumps(late))
    rows=list(scores.values())
    assert len(rows)==43 and sum(r["passed"] for r in rows)==21
    (HOME/"i.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for r in rows:
        if r["trigger"]:
            print(r["id"],r["passed"],len(r["selected"]),r["evidence"],r["displaced_refs"])
    for name,g in [("fixes",[r for r in rows if not r["passed"]]),
                   ("losses",[r for r in rows if r["passed"]]),("net",rows)]:
        print(name,len(g),"triggers",sum(r["trigger"] for r in g),
              "opens",sum(len(r["selected"]) for r in g),
              "gain",sum(bool(r["new_refs"] or r["answer_gain"]) for r in g),
              "expected",sum(r["p_fix"]-r["p_loss"] for r in g),distribution(g))


if __name__=="__main__":
    main()
