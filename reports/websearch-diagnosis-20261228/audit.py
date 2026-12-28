"""Read-only, post-hoc diagnostics. Never import these labels into the reader."""
import csv, json, re, sys
from pathlib import Path
from collections import Counter
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from experiments.concept_subspaces import run_websearch as w
from experiments.concept_subspaces.lab_publish_recovery import records,verified
IDS = ['20261227-084407-eligible-rival','20261227-145812-unseen-02','20261228-064035-unseen-03']
RUNS=[ROOT/'runs'/('concept-subspaces-lab-websearch-'+s) for s in IDS]
M=w.load_source()
ROWS={x['id']:x for x in w.dataset()}
def js(p): return json.loads(p.read_text(encoding="utf-8-sig"))
def forms(i):
    return [M.normalize_answer(a) for a in M._split_gold_alternatives(M.extract_exact_answer(ROWS[i]['answers'][-1])) if M.normalize_answer(a)]
def refs(i):
    return set(v for block in re.findall(r'\[([\d, ]+)\]',ROWS[i]['answers'][-1]) for v in re.findall(r'\d+',block))
def matches(text,keys):
    s=" "+M.normalize_answer(text)+" "
    return any(" "+key+" " in s for key in keys)
def hits(texts,keys):return sorted(k for k,v in texts.items() if matches(v,keys))
def lucene():
    import jnius_config
    jar,=(w.STAGE/'packages/pyserini/resources/jars').glob('anserini-*-fatjar.jar')
    jnius_config.set_classpath(str(jar))
    jnius_config.add_options("-Xmx512m")
    from jnius import autoclass
    return autoclass("io.anserini.search.SimpleSearcher")(str(w.STAGE/'bm25'))
def text(searcher,key):
    doc=searcher.doc(str(key))
    return json.loads(str(doc.get("raw")))['contents'][:M.MAX_DOCUMENT_TEXT_CHARS] if doc else ''
def union(ts,key):return {k:v for t in ts for k,v in t[key].items()}
def read_case(run,i):
    folder=run/f'task-{i}'
    gold=ROWS[i]
    scored=verified(M,gold,folder)
    assert len(scored)==len(gold['questions'])
    states=[js(folder/f'step-{t}.json') for t in range(len(scored))]
    return folder, scored, states
def audit(run,i,searcher):
    f,s,ts=read_case(run,i)
    final=s[-1]
    ref=refs(i); keys=forms(i)
    opened=union(ts,'docs')
    candidates=union(ts,'seen')
    # Search hits can be overwritten by later snippet extractions in the state.
    # Recover all snippets that the tools actually returned.
    all_hits={}
    for event in records(f/'actions.jsonl'):
        data=event['data']
        if event['title']!='Search action' or data['decision'].get('action')!='search':continue
        obs=data.get('observation')
        if not isinstance(obs,list):continue
        for hit in obs:
            if 'docid' in hit:
                all_hits.setdefault(str(hit['docid']),set()).add(hit.get('snippet',''))
    seen={k:'\n'.join(v) for k,v in all_hits.items()}
    for k,v in candidates.items():seen.setdefault(k,v)
    unread=seen.keys()-opened.keys()
    unseen_answer=sorted(k for k in unread if matches(text(searcher,k),keys))
    err=Counter(h.get('error') for h in ts[-1]['history'] if h.get('error'))
    return dict(id=i,cohort=IDS[RUNS.index(run)],passed=int(final['passed']),exact=int(final['exact']),prior_hits=sum(t['passed'] for t in s[:-1]),prior_count=len(s)-1,steps=final['steps'],rejected=sum(err.values()),duplicate_query=sum(n for x,n in err.items() if "query already ran" in x),blank_action=sum(n for x,n in err.items() if "nonempty argument" in x),submitted=bool(final['answer']),answer=final['answer'],gold=M.extract_exact_answer(ROWS[i]['answers'][-1]),prior_docs=hits(union(ts[:-1],'docs'),keys),final_docs=hits(ts[-1]['docs'],keys),snippets=hits(seen,keys),answer_in_unopened=unseen_answer,reference_opened=sorted(ref & opened.keys()),reference_unopened=sorted(ref & unread),opened_count=len(opened),seen_count=len(seen),reused=final['reuse'],prior_context_has_text=matches(ts[-1]['prior'],keys),same_gold=len(set(M.extract_exact_answer(a) for a in ROWS[i]['answers']))==1)
def main():
    out=[]; seen=set()
    searcher=lucene()
    for run in RUNS:
        m=js(run/'manifest.json')
        assert m['max_steps']==30 and m['actor_protocol']=='fresh-eligible-rival-v1'
        assert m['dataset_sha256']==w.DATA_SHA and m['search_env_sha256']==w.ENV_SHA
        assert m['model']=='qwen/qwen3.6-27b'
        p=js(run/'progress.json')
        for i in sorted(m['task_ids']):
            if i==65:continue # frozen cohort boundary
            assert i not in seen
            seen.add(i)
            row=audit(run,i,searcher)
            assert row['passed']==next(t['scores'][-1] for t in p['taskRows'] if t['id']==i)
            out.append(row)
            if not row['passed']:
                print(i,'opened',row['prior_docs'][:3],row['final_docs'][:3],'snips',row['snippets'][:3],'unopened',row['answer_in_unopened'][:4],'ref',row['reference_unopened'][:4],flush=True)
    assert len(out)==43 and sum(r['passed'] for r in out)==21
    (HERE/'audit.json').write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8')
    with (HERE/'audit.csv').open('w',newline='',encoding='utf-8-sig') as h:
        c=csv.DictWriter(h,fieldnames=out[0].keys()); c.writeheader();c.writerows(out)
if __name__=='__main__':main()
