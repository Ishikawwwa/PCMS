"""One locked supplementary case, run after the original 43. Does not alter the 43-case distribution."""
from audit import M, ROWS, RUNS, audit, js, records, json
from summarize import save
import a_sim as a, b_sim as b, c_sim as c, d_sim as d, e_sim as e, f_sim as f, g_sim as g, h_sim as h
import i_sim, j_sim

def main():
    run=RUNS[-1]
    i=65
    case=run/f"task-{i}"
    turn=max(int(p.stem.split("-")[-1]) for p in case.glob("step-*.json"))
    q=js(case/f'step-{turn}.json')
    arch=js(case/f'online-{turn}'/'archive.json')
    assert turn==arch["turns"] and len(q["history"])<=30
    query=next(r["data"]["query"] for r in records(case/"timeline.jsonl")
               if r["title"]=="Search question started" and r["data"]["final"])
    env=b.env_local(M)
    acts=b.action_rows(case,turn)
    prefix=b.evidence(acts,turn,b.CUTOFF)
    active=[v for (k,s),v in acts.items() if k==turn and s<=b.CUTOFF]
    bp,bo=b.simulate(env,query,*prefix,active)
    fp,fo=f.simulate(env,query,acts,turn)
    ap=a.freeze(case)
    cp=c.choose(q,arch)
    dp=d.inspect(case)
    ep=e.gate(q,arch,cp)
    gp=g.freeze(case)
    hp=h.inspect(case)
    ip=i_sim.plan_for(case)
    route=j_sim.branch(ip['original'],ip['selected'],not ep['incumbent'].strip(),dp['trigger'],dp['step29_legal'])
    assert route=='e' and not ep['switched'] and not ip['trigger']
    def document(key):
        return json.loads(env.get_document(key))["text"]
    out=dict(a=a.evaluate(case,ap,ROWS[i],document,M), b=b.assess(dict(id=i,**bp),bo,case,ROWS,M),
        c=cp, d=d.evaluate(i,case,dp,ROWS[i],M), e=ep, f=b.assess(dict(id=i,**fp),fo,case,ROWS,M),
        g=g.evaluate(i,case,gp,ROWS[i],document,M), h=hp,
        i=g.evaluate(i,case,ip,ROWS[i],document,M), j=dict(method=route,trigger=ep['trigger'],
        evidence=ep['evidence'],prediction=ep['prediction']))
    for k,v in out.items():
        print(k,v.get("trigger"),v.get("evidence","")[:115],v.get("prediction","")[:50],flush=True)
    save('supplement-65.json',out)
    result=audit(run,i,env._lucene_searcher.backend)
    assert result['passed']==next(t['scores'][-1] for t in js(run/'progress.json')['taskRows'] if t['id']==i)
    save('late-65.json',result)
    print(result)
if __name__=="__main__":main()
