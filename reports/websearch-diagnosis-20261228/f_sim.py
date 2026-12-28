"""F. Follow an alternative source lead into an independent clue.

Single retrospective policy. The same fixed taps and offline evaluation as B,
including the lexical six that are always included in a valid hybrid response.
Concept proxies use only words in the question and this task's prefix. Queries
anchor on a rare title/name in an unopened result, independently of the actor's
current proposal. Each query pairs this anchor with a different clue absent
from that result. A returned seed document is eligible for opening only when
the new search surfaced it. Prefer cross-clue connections over anchor repeats.
No actor, dense embeddings, model probabilities or projected scoring claims.
"""
import sys
sys.dont_write_bytecode=True
import collections
import hashlib
import json
import math
import re
from b_sim import (CUTOFF, K, HERE, STAGE, DATA_SHA, load_source, env_local, action_rows,
                   cohort, evidence, norm, tokens, stem, ordered, assess, describe)

# Language-level function words, not names or benchmark-specific categories.
NOISE=set("""across along among below certain another multiple how provide identify
mentioned including individual particular question information based read learn
more career place called single about other given past following according born
wikipedia contents archive title page copyright news author date home category
publication list web online from index website these those still where when answer
that specific currently before after beginning previous prior rather""".split())
NAME=re.compile(r"\b(?:[A-ZÀ-Þ][\w’'‐-]{1,}|[A-Z]\.)(?:[ \t]+(?:(?:de|van|of|the|von|da|and|la)[ \t]+)?(?:[A-ZÀ-Þ][\w’'‐-]{1,}|[A-Z]\.)){1,4}\b")
def chunks(text):
    return [w for w in tokens(text) if w not in NOISE]

def terms(text):
    return set(map(stem,chunks(text)))

def leads(question,acts,docs,prior):
    snippets=collections.defaultdict(dict)
    for act in acts.values():
        hits=act.get("observation")
        if act["decision"]["action"]!="search" or not isinstance(hits,list):continue
        for rank,hit in enumerate(hits,1):
            ident=str(hit["docid"])
            key=norm(act["decision"]["argument"])
            snippets[ident][key]=(rank,hit["snippet"])
    texts={k:"\n".join(ordered(s for _,s in v.values()))for k,v in snippets.items()}
    keys={k:terms(v) for k,v in texts.items()}
    df=collections.Counter(w for x in keys.values() for w in x)
    words=chunks(question)
    question_terms=set(map(stem,words))
    prior_terms=terms(" ".join(sorted(prior)))|question_terms
    seen_texts=collections.Counter(w for doc in docs.values() for w in terms(doc))
    def rarity(w):
        return math.log((len(texts)+2)/(2+df[w]))*(0.5 if w[0].isdigit() else 1)
    def score(ws):
        return math.fsum(rarity(w) for w in sorted(ws))
    windows=ordered(tuple(seq[i:i+2]) for seq in [chunks(x) for x in re.split(r"[,.;:?!]",question)]
                    for i in range(len(seq)-1))
    candidates=[]
    for ident,text in texts.items():
        if ident in docs:continue
        hit=question_terms & keys[ident]
        if len(hit)<2:continue
        # A second clue must have at least one previously observed term and
        # cannot just repeat this candidate's support.
        clues=[x for x in windows if not terms(" ".join(x))&keys[ident] and
               any(df[stem(w)] for w in x) and not any(w[0].isdigit() for w in x)]
        if not clues:continue
        rank=min(r for r,_ in snippets[ident].values())
        support=score(hit)*(1+0.22*math.log(len(snippets[ident]))+0.4/math.sqrt(rank))
        heading=re.search(r"^title:\s*([^\n]+)",text,re.M|re.I)
        title=re.split(r"\s+(?:[-–—|:»]|::)\s+",heading[1])[0] if heading else ""
        names=[(m[0],m.start())for m in NAME.finditer(text)]
        if 1<=len(chunks(title))<=4: names.insert(0,(title,0))
        for name,pos in names:
            anchor=ordered(chunks(name))
            novel={stem(w)for w in anchor}-prior_terms
            if (not novel or not 1<=len(anchor)<=4 or
                not any(len(w)>=4 and not w[0].isdigit() and not seen_texts[w] for w in novel)):
                continue
            if sum(df[w] for w in novel)/len(novel) > max(4,len(texts)*0.07):continue
            local=terms(text[max(0,pos-150):pos+len(name)+150]) & hit
            strength=(support+score(local))*(1.15 if pos==0 else 1)
            strength*=min(1.15,0.65+0.22*len(novel))
            strength*=score(novel)/len(novel)
            candidates.append((ident,anchor,novel,hit,clues,strength))
    used_names,covered,taken,used_clues=set(),set(),set(),set()
    result=[]
    while len(result)<3:
        pool=[c for c in candidates if c[0] not in taken and not c[2]&used_names]
        if not pool:break
        def value(c):
            return c[5]*(0.40+0.60*(score(c[3]-covered)/(0.01+score(c[3]))))
        doc,anchor,novel,hit,clues,_=max(pool,key=value)
        taken.add(doc)
        def criterion(clue):
            ws=terms(" ".join(clue))
            return score(ws-used_clues)*(1+0.16*sum(bool(df[w])for w in ws))
        clue=max(clues,key=criterion)
        phrase=" ".join([*anchor,*clue])
        if phrase in prior:continue
        result.append(dict(query=phrase,anchor=" ".join(anchor),clue=" ".join(clue),seed=doc,terms=sorted(hit)))
        covered.update(hit)
        used_names.update(novel)
        used_clues.update(terms(" ".join(clue)))
    return result

def select_docs(question,searches,blocked):
    # At most one open per independent anchor. Require it to be a returned hit.
    target=terms(question)
    picked=[]
    for q,hits in searches:
        anchor,clue=terms(q["anchor"]),terms(q["clue"])
        scores={}
        for rank,hit in enumerate(hits,1):
            k=str(hit["docid"])
            if k in blocked or k in picked:continue
            words=terms(hit["snippet"])
            a=len(anchor&words)/len(anchor)
            b=len(clue&words)/len(clue)
            if not a:continue
            scores[k]=3*a+3*a*b+len(target&words)+2/(rank+1)
        if scores:picked.append(max(scores,key=scores.get))
    return picked

def simulate(env,query,acts,turn):
    docs,seen,prior=evidence(acts,turn,CUTOFF)
    prefix=[a for (n,step),a in acts.items()if n==turn and step<=CUTOFF]
    active=len(prefix)==CUTOFF and not any(a["decision"]["action"]=="finish" and
                                          a["observation"].get("submitted")for a in prefix)
    proposed=leads(query,acts,docs,prior) if active else []
    searches=[(q,json.loads(env.bm25_search(q["query"],K))) for q in proposed]
    ids=select_docs(query,searches,docs)
    opened={k:json.loads(env.get_document(k))["text"]for k in ids}
    assert len(ids)<=len(searches)<=3 and len(prefix)+len(ids)+len(searches)<=26
    return dict(trigger=bool(proposed),selected=ids,decision_after=CUTOFF if active else None,
                remaining_steps=30-CUTOFF-len(proposed)-len(ids) if active else None,
                searches=[dict(q,hits=[str(h["docid"])for h in hits])for q,hits in searches],
                never_seen_before=[k for k in ids if k not in seen]),opened

def select_all(env):
    selected,opened=[],{}
    for key,folder in cohort():
        final, = [rec["data"]for line in (folder/"timeline.jsonl").read_bytes().splitlines()
                  if b'"title": "Search question started"' in line and (rec:=json.loads(line))["data"]["final"]]
        turn=final["turn"]
        r,opened[key]=simulate(env,final["query"],action_rows(folder,turn),turn)
        selected.append(dict(id=key,**r))
    assert len(set(opened))==len(selected)==43
    return selected,opened

if __name__=="__main__":
    mod=load_source()
    chosen,opened=select_all(env_local(mod))
    # All choices complete before reading references or outcomes.
    raw=(STAGE/"data.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==DATA_SHA
    release={r["id"]:r for r in map(json.loads,raw.splitlines())}
    folders=dict(cohort())
    out=[assess(r,opened[r["id"]],folders[r["id"]],release,mod)for r in chosen]
    (HERE/"f.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    describe(out)
