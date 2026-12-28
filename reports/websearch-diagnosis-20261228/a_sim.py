"""A. Unread source pointers. Run from repository root with .venv Python -B.

Single fixed prefix policy, with no case-specific decisions. A late stall means
the actor still has no submitted answer after 26 actions. Keep just the first 26
actions, replace the remaining work with up to 3 opens, reserve 1 submission.
This models a pointer register carrying the previously seen snippets into the
current question. The existing per-turn seen registry alone is too restrictive.
No extra search, model call, evidence from a sibling task, or gold in selection.
All result lists through action 26 may contribute, including those from previous
turns. Previous turns are complete snapshots. For the final turn the action log
is streamed only through the decision point. Opened IDs are excluded.

Use the questions/clauses as a lexical proxy for concepts. Each concept points
to its strongest unread hit, using local IDF, bigrams, cross-list support and
retrieval rank. Penalize concepts already covered by opened snippets and choose
up to three complementary pointers. No ranking with full document contents.
Ties use observation order. After freezing every selection fetch using the
release's local SimpleSearcher and 10k-character document cutoff. References
are document numbers in the released final explanation. Answer spans are
normalized alternative phrases, not proof of entailment. Count only gains over
the complete original run, including its suffix. Displaced evidence is audited.

Probability scenario: no change without intervention. For misses, assign 45%
for a newly reached cited source with a new answer string, 25% for answer
strings alone, 10% for a new cited source alone and 0 otherwise. Halve those
if the recorded final timed out, or if new reference evidence came at the
expense of a reference. For passes, allow 25% loss if final cited material
is displaced, 12% if any reference document is displaced, otherwise 5% for
distraction. These are judgment calls, not fitted probabilities or new scores.
The distribution uses independent Bernoulli draws via exact convolution.
"""
import ast
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys
import unicodedata

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
sys.path.insert(0, str(ROOT))
RUNS = ROOT / "runs"
PREFIX = 26
STOP = set("""a an and are as at be been being both by but can could did do does
for from had has have he her here him his how i if in into is it its me my of on
or our she so that the their them then there these they this those to was were
what when where which who whom whose why will with would you your also above
between before after through about during under over than same previous prior
please provide name certain one two first person individual following identify
identified question criteria given many only not more all each such some most
according among title author date""".split())


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def words(text):
    tokens = re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKD", text.casefold()))
    return [w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w
            for w in tokens if w not in STOP and len(w) > 1]


def features(text):
    ws = words(text)
    return set(ws) | {a+" "+b for a,b in zip(ws, ws[1:])}


def choose(questions, hits, opened):
    # No paths, identifiers of tasks, labels, or outcomes enter this function.
    remaining = [d for d in hits if d not in opened]
    if not remaining:
        return []
    concepts = []
    for q in questions + re.split(r"[,;:?!.]|\b(?:and|which|who|whose|where)\b", questions[-1]):
        f = features(q)
        if len(f) >= 3 and f not in concepts:
            concepts.append(f)
    docs = {d:set().union(*(features(text) for text, _, _ in seen)) for d,seen in hits.items()}
    df = Counter(term for doc in docs.values() for term in doc)
    weights = {term:(1 + math.log((len(docs)+1)/(n+1))) *
               (1.45 if " " in term else 0.6 if term.isnumeric() else 1)
               for term,n in df.items()}
    def value(terms):
        return math.fsum(weights.get(t,0) for t in sorted(terms))
    def prior(d):
        # A repeated query result cannot gain support twice from one list.
        ranks = {origin:rank for _,rank,origin in hits[d]}
        return 1 + .35 / math.sqrt(min(ranks.values())) + .18 * math.log(len(ranks))
    pointers = []
    for ix,c in enumerate(concepts):
        den = value(c)
        if not den:
            continue
        covered = max((value(c & docs[d]) for d in opened if d in docs),default=0)/den
        d = max(remaining,key=lambda d: value(c & docs[d]) * prior(d))
        shared = c & docs[d]
        if len(shared) < 2:
            continue
        merit = prior(d) * value(shared) / math.sqrt(den) / (1 + covered)
        pointers.append((d,ix,merit,shared))
    chosen, used = [], set()
    while pointers and len(chosen)<3:
        def rank(row):
            d,_,score,terms = row
            return score*(.25 + .75 * value(terms - used)/value(terms))
        best = max(pointers,key=rank)
        d,ix,score,terms = best
        chosen.append(dict(docid=d, concept=ix, matched=sorted(terms),
                           origins=[o for _,_,o in hits[d]], merit=round(rank(best),4)))
        used.update(terms)
        pointers = [p for p in pointers if p[0]!=d]
    return chosen


def freeze(task):
    events = (e["data"] for e in lines(task/"timeline.jsonl")
              if e["title"]=="Search question started")
    queries = {}
    for e in events:
        queries[e["turn"]] = e["query"]
        if e["final"]:
            break
    turn = max(queries)
    assert e["final"] and set(queries)==set(range(turn+1))
    seen = defaultdict(list)
    opened = set()
    for j in range(turn):
        state = read(task/f"step-{j}.json")
        opened.update(state["docs"])
        for doc, snippet in state["seen"].items():
            seen[doc].append((snippet, 1, f"q{j+1}"))
    # Restore the actual search ranks and all snippet variants from earlier
    # action observations (the saved seen dictionary retains only the latest).
    history = defaultdict(list)
    prefix_len = 0
    submitted = False
    current_hits = set()
    for event in lines(task/"actions.jsonl"):
        row = event["data"]
        j,step = row["turn"],row["step"]
        observation = row["observation"]
        if j==turn:
            assert step==prefix_len+1
            prefix_len = step
            if isinstance(observation,dict):
                if observation.get("submitted"):
                    submitted = True
                    break
                if "text" in observation and "docid" in observation:
                    opened.add(str(observation["docid"]))
        if isinstance(observation,list):
            for rank,hit in enumerate(observation,1):
                d = str(hit["docid"])
                if j==turn:
                    current_hits.add(d)
                else:
                    assert d in seen
                history[d].append((hit["snippet"],rank,f"q{j+1}.s{step}"))
        if j==turn and step==PREFIX:
            break
    assert all(d in history for d in seen)
    trigger = prefix_len==PREFIX and not submitted
    picks = choose(list(queries.values()),history,opened) if trigger else []
    ids = [r["docid"] for r in picks]
    assert all(d not in opened and d in history for d in ids)
    assert not trigger or prefix_len+len(ids)+1<=30
    return dict(trigger=trigger,selected=ids, pointers=picks,
                earlier_only=[d for d in ids if d not in current_hits],
                prefix_steps=prefix_len,turn=turn, pool_size=len(set(history)-opened),
                opened_before=sorted(opened))


def engine():
    from experiments.concept_subspaces import websearch_env as env
    # Check release and BM25 shards. No calls to the hybrid or remote models.
    for name,_,size,digest in read(env.INDEX):
        if name.startswith("bm25/") or name=="data.jsonl":
            from hashlib import sha1
            h=sha256() if len(digest)==64 else sha1(f"blob {size}\0".encode())
            with (env.STAGE/name).open("rb") as f:
                for block in iter(lambda:f.read(1048576),b""):
                    h.update(block)
            assert digest==h.hexdigest()
    mod=env.load_source()
    import jnius_config
    (jar,)=(env.STAGE/"packages/pyserini/resources/jars").glob("anserini-*-fatjar.jar")
    jnius_config.set_classpath(str(jar))
    jnius_config.add_options("-Xmx1g")
    from jnius import autoclass
    search=autoclass("io.anserini.search.SimpleSearcher")(str(env.STAGE/"bm25"))
    assert search.get_total_num_docs()==100195
    def document(d):
        raw=json.loads(search.doc(d).get("raw"))
        text=raw["contents"]
        n=mod.MAX_DOCUMENT_TEXT_CHARS
        return text[:n]+"..." if len(text)>n else text
    return document,mod,env


def evaluate(t,plan,row,document,mod):
    i=row["id"]
    before=set(plan.pop("opened_before"))
    turn=plan["turn"]
    states=[read(t/f"step-{j}.json") for j in range(turn+1)]
    fin=states[-1]
    answer=mod.extract_exact_answer(fin["answer"])
    raw=row["answers"][-1]
    gold=mod.extract_exact_answer(raw)
    passed=bool(answer and mod.answer_matches(answer,gold))
    assert passed==read(t/"results.json")[-1]["passed"]
    refs={d for nums in re.findall(r"\[([\d, ]+)\]",raw) for d in re.findall(r"\d+",nums)}
    original={d:txt for state in states for d,txt in state["docs"].items()}
    assert before<=set(original)
    selected=plan["selected"]
    opened={d:document(d) for d in selected}
    for d in opened.keys() & original.keys():
        assert opened[d]==original[d]
    def spans(text):
        norm=" "+mod.normalize_answer(text)+" "
        return [s for s in mod._split_gold_alternatives(gold)
                if len(mod.normalize_answer(s))>=3 and " "+mod.normalize_answer(s)+" " in norm]
    new=set(selected)-original.keys()
    new_refs=sorted(new & refs)
    alt={d:spans(opened[d]) for d in selected if d in new and spans(opened[d])}
    old_hits=[d for d,txt in original.items() if spans(txt)]
    removed=set(original)-before-set(selected) if plan["trigger"] else set()
    lost_refs=sorted(removed&refs)
    lost_cited=sorted(removed&{str(c["docid"]) for c in fin["citations"]})
    answer_gain=bool(alt and not old_hits)
    fix=loss=0
    if selected and passed:
        loss=.25 if lost_cited else .12 if lost_refs else .05
    if selected and not passed:
        fix=(.45 if new_refs else .25) if answer_gain else (.10 if new_refs else 0.)
        if not answer or lost_refs:
            fix/=2
    evidence=("No trigger. Original submission preserved." if not plan["trigger"] else
              f"New reference IDs {new_refs}, answer spans {alt}. Prior span IDs {old_hits}. "
              f"Displaced references {lost_refs}, displaced citations {lost_cited}.")
    return dict(id=i,**plan, evidence=evidence,p_fix=fix,p_loss=loss,passed=passed,
                new_refs=new_refs,new_answer_spans=alt,answer_gain=answer_gain,
                original_answer_docs=old_hits,displaced_refs=lost_refs,displaced_cites=lost_cited,
                baseline_steps=len(fin["history"]),timeout=not answer,
                also_opened_in_suffix=sorted(set(selected)&original.keys()),
                titles={d:" ".join(text[:145].split()) for d,text in opened.items()},
                reference_ids=sorted(refs))


def distribution(rows):
    probs={0:1.}
    for row in rows:
        q=row["p_fix"]+row["p_loss"]
        if q:
            out=defaultdict(float)
            for k,p in probs.items():
                out[k]+=p*(1-q)
                out[k+(-1 if row["passed"] else 1)]+=p*q
            probs=out
    return {k:round(p,6) for k,p in sorted(probs.items()) if p>1e-7}


def main():
    tasks={}
    for glob in ("*20261227*eligible-rival","*20261227*unseen-02","*20261228*unseen-03"):
        (run,)=RUNS.glob(glob)
        for key in read(run/"manifest.json")["task_ids"]:
            if key!=65:
                assert key not in tasks
                tasks[key]=run/f"task-{key}"
    assert len(tasks)==43
    fixed={k:freeze(path) for k,path in sorted(tasks.items())}
    print("Selected before scoring",sha256(json.dumps(fixed,sort_keys=True).encode()).hexdigest(),flush=True)
    document,mod,env=engine()
    data={r["id"]:r for r in lines(env.STAGE/"data.jsonl")}
    rows=[evaluate(tasks[k],plan,data[k],document,mod) for k,plan in fixed.items()]
    assert sum(r["passed"] for r in rows)==21
    (HOME/"a.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    for r in rows:
        if r["new_refs"] or r["new_answer_spans"] or r["displaced_refs"] or r["displaced_cites"]:
            print(r["id"],r["passed"],r["evidence"])
    for name,selected in [("fixes",[r for r in rows if not r["passed"]]),
                          ("losses",[r for r in rows if r["passed"]]),("net",rows)]:
        print(name,len(selected),"triggers",sum(r["trigger"] for r in selected),
              "opens",sum(len(r["selected"]) for r in selected),"prior only",
              sum(len(r["earlier_only"]) for r in selected),"new refs or span",
              sum(bool(r["new_refs"] or r["answer_gain"]) for r in selected),
              "expected",sum(r["p_fix"]-r["p_loss"] for r in selected),distribution(selected))


if __name__=="__main__":
    main()
