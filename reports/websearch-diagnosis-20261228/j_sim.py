"""J. Compose I, D and E on locked saved inputs; never choose by outcome.

Branches are mutually exclusive. If the set changes, downstream choices are
unknown, not replayed. A verified substitution is counted only on an identical
prefix. All probabilities use the original method's conditional assumptions.
Run with .venv/Scripts/python.exe -B reports/websearch-diagnosis-20261228/j_sim.py.
"""
from pathlib import Path
from collections import Counter
import json

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/(name+".json")).read_bytes())


def branch(original,selected,empty,repeated,legal):
    if set(original)!=set(selected):
        return "i"
    if empty and repeated and legal:
        return "d"
    return "e"


def mass(probs):
    out=[1.]
    for p in probs:
        assert 0<=p<=1
        out=[(1-p)*x+p*y for x,y in zip(out+[0],[0]+out)]
    return {i:p for i,p in enumerate(out) if p}


def scenario(rows,p_retrieve=None):
    f=mass([p_retrieve if p_retrieve is not None and r["opportunity"]=="source"
            else r["p_fix"] for r in rows if not r["passed"]])
    l=mass([r["p_loss"] for r in rows if r["passed"]])
    gate=sum(p*q for g,p in f.items() for n,q in l.items() if g-n>=3 and n<=1)
    gain=sum(p*g for g,p in f.items())
    loss=sum(q*n for n,q in l.items())
    return dict(gross=f,loss=l,mean_fix=gain,mean_loss=loss,mean_net=gain-loss,p_gate=gate)


def main():
    data={method:{r["id"]:r for r in read(method)} for method in "dei"}
    d,e,i=(data[k] for k in "dei")
    assert d.keys()==e.keys()==i.keys() and len(d)==43
    routes={k:branch(i[k]["original"],i[k]["selected"],not e[k]["incumbent"].strip(),
                     d[k]["trigger"],d[k]["step29_legal"]) for k in d}
    # Outcomes and validation are consumed only after all choices have been made.
    checked={m:{v["id"]:v for v in group} for m,group in read("validated-substitutions").items()}
    rows=[]
    for k,m in routes.items():
        r=data[m][k]
        base=i[k]["passed"]
        assert base==d[k]["passed"]==e[k]["baseline_pass"]
        changed=m=="i"
        assert not changed or (i[k]["trigger"] and len(i[k]["original"])==len(i[k]["selected"]))
        check=checked.get(m,{}).get(k)
        accepted=bool(check and check["accepted"])
        answer=None if changed else e[k]["incumbent"]
        after=None if changed else base
        signal=changed and not base and bool(i[k]["new_refs"] or i[k]["answer_gain"])
        if accepted:
            assert check["before"]==base and check["step"]<=30
            answer=check["answer"]
            after=bool(check["after"])
        evidence=r["evidence"]
        if changed:
            evidence="New source set. Downstream answer unknown. "+evidence
        elif check and not accepted:
            evidence=check["reason"]+" "+evidence
        opportunity="source" if signal else "substitution" if after and not base else None
        rows.append(dict(id=k,method=m,trigger=bool(changed or r["trigger"]),selected=r["selected"],
                         evidence=evidence,p_fix=r["p_fix"] if not base else 0.,
                         p_loss=r["p_loss"] if base else 0.,passed=base,
                         source_set_changed=changed,open_order=i[k]["selected"] if changed else i[k]["original"],
                         validated=accepted,prediction=answer,prediction_pass=after,
                         opportunity=opportunity,reference_gain=i[k]["new_refs"] if changed else [],
                         answer_gain=i[k]["new_answer_spans"] if changed else []))
    assert sum(r["passed"] for r in rows)==21
    (HERE/"j.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("routes",Counter(r["method"] for r in rows))
    print("triggers",Counter((r["method"],r["passed"]) for r in rows if r["trigger"]))
    print("overlap D/E",sorted(k for k in checked["d"].keys() & checked["e"].keys()
          if all(checked[m][k].get("after",0)>checked[m][k].get("before",0) for m in "de")))
    for r in rows:
        if r["opportunity"] or r["validated"] or r["p_loss"]:
            print(r["id"],r["method"],r["opportunity"],r["prediction"],r["p_fix"],r["p_loss"])
    same=[r for r in rows if not r["source_set_changed"]]
    print("identical prefixes",len(same),sum(r["passed"] for r in same),
          sum(r["prediction_pass"] for r in same))
    print(scenario(rows))
    print("retrieval sensitivity", {p:scenario(rows,p)["p_gate"] for p in (0,.25,.45,.75,1.)})


if __name__=="__main__":
    main()
