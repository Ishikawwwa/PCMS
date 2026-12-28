"""Verify interventions independently of the reviewers, then combine conditional scenarios."""
import csv, json, math
from collections import defaultdict, Counter
from audit import HERE, ROWS, RUNS, M, js, read_case, records, w
from experiments.concept_subspaces.websearch_actor import validate

def save(name, value):
    (HERE/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def countpmf(probabilities):
    a=[1.0]
    for p in probabilities:
        assert 0<=p<=1
        a=[(1-p)*x+p*y for x,y in zip(a+[0],[0]+a)]
    assert abs(sum(a)-1)<1e-10
    return {i:p for i,p in enumerate(a) if p}
def scenario(data, labels):
    # Subagent judgements are scenarios, not measurements of model probabilities.
    gain=countpmf([v["p_fix"] for i,v in data.items() if not labels[i]])
    loss=countpmf([v["p_loss"] for i,v in data.items() if labels[i]])
    net=defaultdict(float)
    target=0
    for g,pg in gain.items():
        for l,pl in loss.items():
            net[g-l]+=pg*pl
            if g-l>=3 and l<=1:target+=pg*pl
    return dict(gross=gain,loss=loss,net=dict(sorted(net.items())),
                mean_fix=sum(g*p for g,p in gain.items()),mean_loss=sum(l*p for l,p in loss.items()),
                mean_net=sum(k*p for k,p in net.items()),p_positive=sum(v for k,v in net.items() if k>0),
                p_gate=target)
def evaluate(i,which,entry):
    folder,scored,ts=read_case(next(d for d in RUNS if i in js(d/'manifest.json')['task_ids']),i)
    last=ts[-1]
    result=scored[-1]
    if which=='d':
        if not entry['backup'] or result['answer']:return None
        action=entry['backup']['action']
        assert len(last['history'])==30
        assert validate(action,last) is None
        cites=action['citations']
        answer=action['argument']
    else:
        if not entry['switched']:return None
        proposed=entry['alternatives'][0]
        if which=='e':
            x=entry['direct_evidence'][0]
            options=[(x['pid'],x['quote'])]
        else:
            options=list(zip(proposed['evidence_ids'],proposed['excerpts']))
        answer=entry['prediction']
        cites=[]
        for pid,quote in options:
            citation=dict(docid=pid.partition(':')[0],quote=quote)
            if validate(dict(action='finish',argument=answer,citations=[citation]),last) is None:
                cites=[citation];break
        # The choice is available before the existing last action, not an extra action.
        n=len(ts)-1
        order=[v for v in records(folder/'actions.jsonl') if v['title']=='Search action' and v['data']['turn']==n]
        rankings=[v for v in records(folder/'timeline.jsonl') if v['title']=='Candidate ranking' and v['data'].get('turn')==n]
        assert rankings and rankings[-1]['at']<=order[-1]['at']
    assert len(last['history'])<=30
    if not cites:
        return dict(id=i,accepted=False,reason='No verified citation in documents opened in the final. Original outcome retained.')
    assert validate(dict(action='finish', argument=answer,citations=cites),last) is None
    changed=w.score(M,dict(last,answer=answer,citations=cites),ROWS[i]['answers'][-1])
    return dict(id=i,accepted=True,source=cites[0]['docid'],step=len(last['history']),answer=answer,
                before=int(result['passed']),after=int(changed['passed']),strict_after=int(changed['exact']))
def main():
    audit=js(HERE/'audit.json')
    labels={r['id']:r['passed'] for r in audit}
    assert len(labels)==43 and sum(labels.values())==21
    all_pmf={}
    verification={}
    by_id=[]
    for key in 'abcdefghij':
        if not (HERE/(key+'.json')).exists():continue
        rows=js(HERE/(key+'.json'))
        data={r['id']:r for r in rows}
        assert data.keys()==labels.keys() and len(rows)==len(labels)
        for i,v in data.items():
            assert v.get('passed',v.get('baseline_pass',labels[i]))==labels[i],(key,i)
            by_id.append(dict(method=key.upper(),id=i,final_pass=labels[i],trigger=v['trigger'],
                            p_fix=v['p_fix'] if not labels[i] else 0,p_loss=v['p_loss'] if labels[i] else 0,
                            selected=' '.join(map(str,v['selected'])),evidence=v['evidence']))
        s=scenario(data,labels)
        s['triggered_misses']=[i for i in data if data[i]['trigger'] and not labels[i]]
        s['triggered_passes']=[i for i in data if data[i]['trigger'] and labels[i]]
        if key in 'cde':
            tests=[r for i,v in data.items() if (r:=evaluate(i,key,v))]
            verification[key]=tests
            s['replay_wins']=[r['id'] for r in tests if r['accepted'] and r['after']>r['before']]
            s['replay_losses']=[r['id'] for r in tests if r['accepted'] and r['after']<r['before']]
            s['net_replay']=len(s['replay_wins'])-len(s['replay_losses'])
            # Exact stratified empirical resampling. Only decision interventions
            # yield new scoreable submissions. This is not a forecast of the LLM.
            npos=sum(labels.values())
            nneg=len(labels)-npos
            s['resample_same_mix']=scenario({
                i:dict(p_fix=len(s['replay_wins'])/nneg, p_loss=len(s['replay_losses'])/npos)
                for i in labels},labels)
        all_pmf[key]=s
        print(key, len(s['triggered_misses']),len(s['triggered_passes']),s.get('replay_wins'),s.get('replay_losses'),s['gross'],round(s['mean_loss'],3),round(s['p_positive'],3))
    save('distributions.json',all_pmf)
    save('validated-substitutions.json',verification)
    with (HERE/'per-case.csv').open('w',newline='',encoding='utf-8-sig') as h:
        c=csv.DictWriter(h,fieldnames=by_id[0].keys()); c.writeheader();c.writerows(by_id)
if __name__=='__main__':main()
