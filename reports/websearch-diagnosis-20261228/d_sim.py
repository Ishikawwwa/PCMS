"""D. Rejection guard on observed prefixes. No paid calls, new search or gold input.

Trigger once when three of the last five attempted moves are rejected,
using the recorded validation feedback. At that point emit one executable
alternative: an unopened document from a previously cited answer, a legal
saved finish, or the next unread search result. This is diagnostic only.
Post-trigger behavior after a changed move is unknowable without a live trial.
For the submission test, continue on the UNMODIFIED observed prefix through
step 29, then independently check if a backup can be validated for step 30.
Do not grant any document from the diagnostic move to the submission test.
Once a submission is made normally the backup is not needed.

Rank short previous answers by relative question overlap, position and
support in the actor's current notes. Allow a named phrase used in notes only
when it too is supported verbatim. Keep one exact passage ID from a currently
opened source as a backup pin, taking one of the five existing positions.
This tests structural legality, not full semantic agreement or the model's
willingness to submit. Do not select between predictions after evaluation.

Scenario only: 0.8 correction for a blank with an exact official match from
the single legal backup (discount for changed trajectories), otherwise zero
credited conversions. 0.05 risk for a triggered original pass with a matching
backup, or 0.15 if absent or wrong. No probability change if not triggered.
"""
import json
import re
from pathlib import Path
from a_sim import RUNS, HOME, lines, read, features, distribution
from experiments.concept_subspaces.websearch_actor import validate, passages, normalize


def compact(s):
    return normalize(s).casefold()


def candidates(earlier, notes, docs, question):
    target=features(question)
    options=[]
    all_notes=compact(" ".join(notes))
    for j,(query,value,cites) in enumerate(earlier):
        value=normalize(value)
        if not value or len(value)>80 or len(value.split())>9:
            continue
        terms=features(query)
        overlap=len(terms&target)/max(len(terms),1)
        strength=1+overlap+(j+1)/len(earlier)+int(compact(value) in all_notes)
        options.append((strength,value,"previous submission",set(cites)))
    names=re.compile(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]+){1,3}\b")
    for noun in dict.fromkeys(names.findall(" ".join(notes))):
        options.append((.6+min(4,all_notes.count(compact(noun)))*.12,noun,"actor note",set()))
    for score,value,source,cites in sorted(options,key=lambda item:-item[0]):
        exact=r"(?<!\w)"+re.escape(compact(value))+r"(?!\w)"
        for doc in sorted(docs,key=lambda d:d not in cites):
            for key,span in passages(doc,docs[doc]).items():
                if not re.search(exact,compact(span["quote"])):
                    continue
                move=dict(action="finish",argument=value,citations=[span])
                assert validate(move,{"docs":docs}) is None
                yield dict(answer=value,source=source,pin=key,action=move)
                break


def inspect(task):
    qs={}
    for e in lines(task/"timeline.jsonl"):
        if e["title"]=="Search question started":
            q=e["data"]
            qs[q["turn"]]=q["query"]
            if q["final"]:
                break
    j=max(qs)
    earlier=[]
    old_docs={}
    for n in range(j):
        prior=read(task/f"step-{n}.json")
        old_docs.update(prior["docs"])
        earlier.append((qs[n],prior["answer"],[s["docid"] for s in prior["citations"]]))
    opened,seen,notes,errors={},{},[],[]
    trigger_at=0
    move=None
    first=None
    submitted=False
    step=0
    for e in lines(task/"actions.jsonl"):
        row=e["data"]
        if row["turn"]!=j:
            continue
        assert row["step"]==step+1
        step+=1
        obs=row["observation"]
        decision=row["decision"]
        notes.append(str(decision.get("note") or ""))
        if isinstance(obs,list):
            seen.update({str(hit["docid"]):hit["snippet"] for hit in obs})
        elif obs.get("error"):
            errors.append(step)
        elif obs.get("text") and obs.get("docid"):
            opened[str(obs["docid"])]=obs["text"]
        elif obs.get("submitted"):
            submitted=True
            break
        if not trigger_at and sum(k>step-5 for k in errors)>=3:
            trigger_at=step
            # Only act on sources visible by the trigger. Preview the earlier
            # proposal to decide whether to reopen its already-seen source.
            eligible={d:old_docs[d] for d in seen if d in old_docs}
            eligible.update(opened)
            first=next(candidates(earlier,notes,eligible,qs[j]),None)
            d=first["action"]["citations"][0]["docid"] if first else None
            if not d:
                d=next((x for x in seen if x not in opened),None)
            if d:
                move=(dict(action="get_document",argument=d) if d not in opened else first["action"])
                assert validate(move,{"docs":opened,"seen":seen}) is None
        if step==29:
            break
    backup=next(candidates(earlier,notes,opened,qs[j]),None) if trigger_at and not submitted and step==29 else None
    return dict(trigger=bool(trigger_at),trigger_step=trigger_at or None,turn=j,errors_before_30=errors,
                first_move=move,first_candidate=first and first["answer"],step29_legal=bool(backup),
                backup=backup,selected=[backup["action"]["citations"][0]["docid"]] if backup else [])


def evaluate(i,task,p,row,mod):
    recorded=read(task/f"step-{p['turn']}.json")
    gold=mod.extract_exact_answer(row["answers"][-1])
    def hit(a):
        s=mod.extract_exact_answer(a or "")
        return bool(s and mod.answer_matches(s,gold))
    timeout=not recorded["answer"]
    passed=hit(recorded["answer"])
    assert passed==read(task/"results.json")[-1]["passed"]
    fallback=p["backup"]
    correct=bool(fallback and hit(fallback["answer"]))
    signal=bool(p["first_candidate"] and hit(p["first_candidate"]))
    if fallback:
        detail=f'{fallback["source"]} {fallback["answer"]!r}, verified at {fallback["pin"]}. Backup match: {correct}.'
    elif p["trigger"]:
        detail="No source-backed backup at 29 or submission already made."
    else:
        detail="No rejected-action burst before submission."
    count=sum(bool(h["error"]) for h in recorded["history"])
    return dict(id=i,**p,passed=passed,timeout=timeout,baseline_rejected=count,
                evidence=detail,backup_matches=correct,trigger_candidate_matches=signal,
                p_fix=.8 if timeout and correct else 0.,
                p_loss=(.05 if correct else .15) if p["trigger"] and passed else 0.)


def main():
    tasks={}
    for glob in ("*20261227*eligible-rival","*20261227*unseen-02","*20261228*unseen-03"):
        (run,)=RUNS.glob(glob)
        for k in read(run/"manifest.json")["task_ids"]:
            if k!=65:
                assert k not in tasks
                tasks[k]=run/f"task-{k}"
    assert len(tasks)==43
    plans={k:inspect(t) for k,t in sorted(tasks.items())}
    from hashlib import sha256
    print("Selection digest",sha256(json.dumps(plans,sort_keys=True).encode()).hexdigest())
    from experiments.concept_subspaces import websearch_env as env
    mod=env.load_source()
    path=env.STAGE/"data.jsonl"
    assert sha256(path.read_bytes()).hexdigest()==env.DATA_SHA
    dataset={r["id"]:r for r in lines(path)}
    rows=[evaluate(i,tasks[i],p,dataset[i],mod) for i,p in plans.items()]
    assert sum(r["passed"] for r in rows)==21
    (HOME/"d.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for r in rows:
        if r["trigger"]:
            print(r["id"],r["trigger_step"],r["baseline_rejected"],r["passed"],r["timeout"],
                  (r["first_move"] or {}).get("action"),r["first_candidate"],r["trigger_candidate_matches"],r["evidence"])
    for name,group in [("fixes",[r for r in rows if not r["passed"]]),
                       ("losses",[r for r in rows if r["passed"]]),("net",rows)]:
        print(name,len(group),"triggers",sum(r["trigger"] for r in group),
              "expected",sum(r["p_fix"]-r["p_loss"] for r in group),distribution(group))


if __name__=="__main__":
    main()
