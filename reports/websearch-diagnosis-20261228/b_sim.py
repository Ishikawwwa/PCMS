"""Offline B. Select from the first twenty final actions and earlier evidence only.
Dry lexical search uses the release's Lucene reader, fragment extraction and document cap.
The branch reserves four steps for further action incl. Finish; no simulated answer is scored.
Run with .venv\\Scripts\\python.exe -X utf8 -B reports/websearch-diagnosis-20261228/b_sim.py.
"""
from pathlib import Path
import hashlib
import json
import math
import re
import sys
import unicodedata
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from experiments.concept_subspaces.websearch_env import STAGE, load_source, DATA_SHA

HERE = Path(__file__).parent
BATCHES = ("20261227-084407-eligible-rival", "20261227-145812-unseen-02", "20261228-064035-unseen-03")
CUTOFF = 20
K = 10 // 2 + 1  # Guaranteed lexical hits in the live hybrid merge; dense branch unavailable.

def read(path):
    return json.loads(path.read_bytes())

def env_local(mod):
    import jnius_config
    jar, = (STAGE / "packages/pyserini/resources/jars").glob("anserini-*-fatjar.jar")
    jnius_config.set_classpath(str(jar))
    jnius_config.add_options("-Xmx600m")
    from jnius import autoclass
    class LocalLucene:
        def __init__(self, path):
            self.backend = autoclass("io.anserini.search.SimpleSearcher")(path)
            assert self.backend.get_total_num_docs() == 100195

        def search(self, query, k):
            return self.backend.search(query, k)

        def doc(self, docid):
            d = self.backend.doc(str(docid))
            return None if d is None else SimpleNamespace(raw=lambda:d.get("raw"))

    class LocalEnv(mod.BrowseCompPlusEnv):
        def _init_lucene_searcher(self, path):
            self._lucene_searcher = LocalLucene(path)
    return LocalEnv(bm25_index_path=str(STAGE / "bm25"), search_mode="bm25", search_top_k=K)

STOP = set("""a an the is are was were be been being have has had do does did will would shall should
may might must can could i me my we our you your he him his she her it its they them their this that
these those of in on at to for with by from as into about between through during before after and but
or not no if then so than who which what when where how all each any both few more most some such very
also same another between while until whom whose where when many several former latter other different
give provide please identify find full name answer tell known contain including according around one
first second third last following year years time inclusive exclusive only using individual person
given information based clues there two three month asked question example named called per""".split())

def norm(s):
    return ' '.join(re.findall(r"[^\W_]+",unicodedata.normalize("NFKC",s).casefold()))

def tokens(s):
    return [w for w in norm(s).split() if w not in STOP and len(w)>2]

def stem(w):
    # A lightweight equality test for support, not Lucene's query analyzer.
    return re.sub(r"(ies|ing|ed|es|s)$","",w) if len(w)>5 else w

def ordered(seq):
    return list(dict.fromkeys(seq))

def windows(question):
    # Keep terms adjacent within sentences, then offer a few cross-clue windows.
    units = [tokens(t) for t in re.split(r"[.;!?\n]+", question)]
    words = ordered(w for u in units for w in u)
    candidates = []
    for u in units+[words]:
        u = ordered(u)
        if len(u)<3:
            continue
        width = min(5,len(u))
        candidates.extend(tuple(u[i:i+width]) for i in range(len(u)-width+1))
    return words, ordered(candidates)

def select_queries(question, prefix_docs, prior_queries):
    words, choices = windows(question)
    if not choices: return []
    termset = set(map(stem,words))
    chunks = []
    for body in prefix_docs.values():
        doc = norm(body).split()
        for start in range(0,len(doc),70):
            chunks.append(set(map(stem,doc[start:start+100])) & termset)
    def weight(w):
        return 1+min(len(w),10)/10 if not w[0].isdigit() else 0.9
    def support(q):
        keys = set(map(stem,q))
        return max((len(keys & chunk)/len(keys) for chunk in chunks), default=0)
    active = [(q,support(q)) for q in choices if norm(" ".join(q)) not in prior_queries]
    active = [(q,c) for q,c in active if c < 1]
    result = []
    used = set()
    for _ in range(3):
        def priority(pair):
            q,cover = pair
            distinct = sum(weight(w) * (0.18 if w in used else 1) for w in q)
            return distinct * (1.35-cover) / math.sqrt(len(q))
        if not active: break
        best,cover = max(active, key=priority)
        result.append({"query":" ".join(best), "joint_support":round(cover,3)})
        used.update(best)
        active = [(q,c) for q,c in active if len(set(q)-used)>=2]
    return result

def choose_open(question, search_sets, blocked):
    # Only snippets and within-query ranks are visible before choosing.
    words = ordered(map(stem,tokens(question)))
    pairs = set(zip(words,words[1:]))
    features = {}
    for q,hits in search_sets:
        for rank,h in enumerate(hits,1):
            docid = str(h["docid"])
            if docid in blocked: continue
            row = features.setdefault(docid,dict(terms=set(),pairs=set(),ranks=[]))
            seq = list(map(stem,tokens(h["snippet"])))
            row["terms"].update(set(seq)&set(words))
            row["pairs"].update(set(zip(seq,seq[1:]))&pairs)
            row["ranks"].append(rank)
    chosen = []
    seen = set()
    for _ in range(min(3,len(features))):
        def score(item):
            _,v = item
            return (len(v["terms"]) + 0.70*len(v["terms"]-seen) + 1.4*len(v["pairs"])
                    + sum(4/(r+1) for r in v["ranks"]))
        key,v=max(features.items(),key=score)
        chosen.append(key)
        seen.update(v["terms"])
        del features[key]
    return chosen

def evidence(acts, final, cutoff):
    docs,seen,queries={},set(),set()
    for (turn,step),a in acts.items():
        if turn>final or (turn==final and step>cutoff): continue
        o,d = a.get("observation"),a["decision"]
        if d["action"]=="get_document" and isinstance(o,dict) and o.get("text"):
            docs[str(o["docid"])]=o["text"]
        elif d["action"]=="search" and isinstance(o,list):
            seen.update(str(h["docid"]) for h in o)
            queries.add(norm(d["argument"]))
    return docs,seen,queries

def simulate(env, question, prefix_docs, seen, prior_queries, actions):
    # No task identity, gold, prediction, score or subsequent actions in this function.
    active = (len(actions)==CUTOFF and
              not any(a["decision"]["action"]=="finish" and a["observation"].get("submitted") for a in actions))
    proposed = select_queries(question,prefix_docs,prior_queries) if active else []
    searches = [(item,json.loads(env.bm25_search(item["query"],K))) for item in proposed]
    ids = choose_open(question,searches,prefix_docs)
    opened={k:json.loads(env.get_document(k))["text"] for k in ids}
    assert CUTOFF+len(proposed)+len(opened)<=26 and not set(ids)&prefix_docs.keys()
    return dict(trigger=bool(proposed), selected=ids, decision_after=CUTOFF if active else None,
                remaining_steps=30-CUTOFF-len(proposed)-len(opened) if active else None,
                searches=[dict(q,hits=[str(h["docid"]) for h in hits])for q,hits in searches],
                never_seen_before=[k for k in ids if k not in seen]),opened

def action_rows(folder,final=None):
    results={}
    with (folder/"actions.jsonl").open("rb") as stream:
        for line in stream:
            row=json.loads(line)["data"]
            if final is not None and row["turn"]==final and row["step"]>CUTOFF:
                break
            results[row["turn"],row["step"]]=row
    return results

def cohort():
    for batch in BATCHES:
        folder=ROOT/"runs"/("concept-subspaces-lab-websearch-"+batch)
        m=read(folder/"manifest.json")
        assert m["dataset_sha256"]==DATA_SHA and m["max_steps"]==30
        for key in m["task_ids"]:
            if key!=65: yield key,folder/f"task-{key}"

def select_all(env):
    selected,opened=[],{}
    for key,folder in cohort():
        qs = {r["data"]["turn"]:r["data"] for line in (folder/"timeline.jsonl").read_bytes().splitlines()
              if b'"title": "Search question started"' in line and (r:=json.loads(line))}
        final, = [t for t,q in qs.items() if q["final"]]
        acts = action_rows(folder,final)
        prefix = evidence(acts,final,CUTOFF)
        active = [a for (turn,step),a in acts.items() if turn==final and step<=CUTOFF]
        result,opened[key] = simulate(env,qs[final]["query"],*prefix,active)
        selected.append(dict(id=key,**result))
    assert len(set(opened))==len(selected)==43
    return selected,opened

def assess(row,opened,folder,release,mod):
    # Evaluation only. Release answer strings are approximate. Source overlap
    # and answer mentions are evidence opportunities, never additional passes.
    key=row["id"]
    task=release[key]
    final=len(task["questions"])-1
    ref=task["answers"][-1]
    matches=re.findall(r"\[([0-9][0-9, ;]+)\]",ref)
    references={v for m in matches for v in re.findall(r"\d+",m)}
    answer=mod.extract_exact_answer(ref)
    variants=ordered(norm(v) for v in mod._split_gold_alternatives(answer) if len(norm(v))>1)
    def mentions(text):
        value=" "+norm(text)+" "
        return any(" "+alt+" " in value for alt in variants)
    original,seen,_=evidence(action_rows(folder),final,30)
    assert len(read(folder/"results.json"))==final+1
    passed=bool(read(folder/"results.json")[-1]["passed"])
    original_hits={k for k,v in original.items() if mentions(v)}
    selected=list(opened)
    refs=[k for k in selected if k in references]
    hits=[k for k in selected if mentions(opened[k])]
    # New under the stricter whole-history open baseline, including displaced steps.
    extra=[k for k in selected if k not in original and (k in refs or k in hits)]
    independent=[k for k in extra if k not in seen]
    strong=any(k in hits and k in refs for k in extra)
    unseen_answer=any(k in hits for k in extra) and not original_hits
    # Hand-set scenario assumptions, fixed for the full cohort. No credit for
    # unsupported evidence, no simulation of Qwen or future recovery actions.
    p_fix=(0.50 if strong and unseen_answer else 0.30 if strong else
           0.23 if unseen_answer else 0.14 if any(k in hits for k in extra) else
           0.08 if extra else 0.0)
    prefix=evidence(action_rows(folder),final,CUTOFF)[0]
    displaced=(original_hits-set(prefix)-set(selected))
    risk_lost=bool(displaced and not (original_hits & set(prefix) or hits))
    p_loss=0 if not row["trigger"] else (0.50 if risk_lost else 0.035 if hits else 0.09)
    titles={k:re.sub(r"\s+", " ", (re.search(r"^title:\s*(.+)",v,flags=re.M) or [None,v[:90]])[1])[:117] for k,v in opened.items()}
    text=("Finished before the intervention or no eligible gaps." if not row["trigger"] else
          f"Opened {len(selected)} additional documents at the fork. New vs all original opens: "
          f"{', '.join(extra) or 'no reference or answer matches'}. "
          f"New reference matches {len(set(refs)&set(extra))}, new literal answers {len(set(hits)&set(extra))}.")
    return dict(row,passed=passed,reference_hits=refs,answer_hits=hits,new_support=extra,
                newly_seen_support=independent,original_answer_docs=sorted(original_hits),
                displaced_answer_docs=sorted(displaced),new_answer_access=unseen_answer,
                strong_match=strong,at_risk=risk_lost,titles=titles,
                evidence=text,p_fix=p_fix if not passed else 0.,p_loss=p_loss if passed else 0.)

def distribution(values):
    mass=[1.0]
    for v in values:
        out=[0.0]*(len(mass)+1)
        for k,p in enumerate(mass):
            out[k]+=p*(1-v)
            out[k+1]+=p*v
        mass=out
    return mass

def describe(results):
    misses=[r for r in results if not r["passed"]]
    passes=[r for r in results if r["passed"]]
    for label,group in [("misses",misses),("passes",passes)]:
        print(label,len(group),"trigger",sum(r["trigger"] for r in group),
              "searches",sum(len(r["searches"]) for r in group),"opens",sum(len(r["selected"]) for r in group))
        for key in ["new_support","newly_seen_support","new_answer_access","strong_match","at_risk"]:
            print(key,[r["id"] for r in group if r[key]])
    pf=[r["p_fix"] for r in misses]; pl=[r["p_loss"] for r in passes]
    fixes=distribution(pf); losses=distribution(pl)
    print("Scenario only. Expected fixes",sum(pf),"losses",sum(pl))
    print("fix distribution",[(i,round(v,5))for i,v in enumerate(fixes) if v>1e-6])
    print("loss distribution",[(i,round(v,5))for i,v in enumerate(losses) if v>1e-6])
    print("P(>=3 net fixes and <=1 lost)",sum(p*q for i,p in enumerate(fixes)for j,q in enumerate(losses)if i-j>=3 and j<=1))

if __name__=="__main__":
    mod=load_source()
    chosen,opened=select_all(env_local(mod))
    # Cross the gold boundary only after all choices have been fixed.
    raw=(STAGE/"data.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==DATA_SHA
    release={r["id"]:r for r in map(json.loads,raw.splitlines())}
    folders=dict(cohort())
    out=[assess(r,opened[r["id"]],folders[r["id"]],release,mod)for r in chosen]
    (HERE/"b.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    describe(out)
