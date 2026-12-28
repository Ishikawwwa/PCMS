"""Exploratory E, after the C audit. No new evidence, models or case rules.

Run with .venv/Scripts/python.exe -B reports/websearch-diagnosis-20261228/e_sim.py.
The only intervention is a pre-submit gate. Input is reconstructed blind with C.
Keep C's ordering, including when its first rival is blocked. No re-ranking.
"""
from pathlib import Path
import json
import sys

import c_sim as c
from experiments.concept_subspaces.evidence_challenge import THRESHOLD


def gate(q, archive, row):
    spans = {}
    for doc, body in {**archive["docs"], **q["docs"]}.items():
        spans.update(c.passages(doc, body))
    cited = {p for p, span in spans.items() if span in q["citations"]}

    def literal(name, pid):
        return pid in spans and c.contains(c.norm(name), c.norm(spans[pid]["quote"]))

    def direct(name, incumbent=False):
        for proposal in q["challenge"]["ranking"]:
            if c.norm(proposal["answer"]) != c.norm(name):
                continue
            if (not proposal["grounded"] or proposal["conflicts"]
                    or (proposal.get("value_check") or {}).get("verdict") == "contradicted"):
                continue
            value_support = proposal.get("support",{}).get("value",0)
            for pid in proposal["values"]:
                if not literal(name,pid) or pid not in proposal["passages"]:
                    continue
                if incumbent and (pid not in cited or value_support < THRESHOLD):
                    continue
                return dict(pid=pid, value_support=value_support, quote=spans[pid]["quote"])
        return None

    incumbent = row["incumbent"]
    decision = (q.get("linked_fields") or {}).get("decision") or {}
    certificate = decision.get("support") or {}
    source = certificate.get("pid")
    protected = None
    if (source in cited and source in decision.get("evidence_ids", [])
            and c.norm(certificate.get("proposal")) == c.norm(incumbent)
            and (certificate.get("adjacent") or certificate.get("role"))
            and literal(incumbent, source)):
        protected = dict(pid=source, rule=decision["rule"], quote=spans[source]["quote"])
    elif incumbent:
        protected = direct(incumbent, incumbent=True)
    rivals = row["alternatives"]
    proof = [direct(r["answer"]) for r in rivals]
    allowed = [bool(p) and not protected and not r["conflicts"]
               for p,r in zip(proof,rivals)]
    switched = bool(row["switched"] and allowed and allowed[0])
    candidate = rivals[0]["answer"] if switched else incumbent
    exposed = [p for p,a in zip(proof,allowed) if a]
    ids = list(dict.fromkeys(p["pid"].split(":")[0] for p in exposed))
    detail = ("Protected field value in " + protected["pid"] if protected else
              "Eligible direct evidence in " + ", ".join(p["pid"] for p in exposed)
              if exposed else "No eligible rival")
    return dict(row, trigger=any(allowed), selected=ids, evidence=detail + ". " + row["evidence"],
                c_switched=row["switched"], c_trigger=row["trigger"], c_selected=row["selected"],
                protection=protected, allowed=allowed, direct_evidence=proof,
                switched=switched, prediction=candidate)


def locked():
    cases = c.locked()
    for i, (d,row) in cases.items():
        turn = max(int(p.stem.split("-")[-1]) for p in d.glob("step-*.json"))
        q = c.read(d/f"step-{turn}.json")
        archive = c.read(d/f"online-{turn}"/"archive.json")
        cases[i] = (d, gate(q,archive,row))
    return cases


def evaluate(cases):
    scorer = c.load_source()
    labels = c.read(c.RUNS/"concept-subspaces-references/websearch.json")["answers"]
    rows = []
    for i,(d,row) in cases.items():
        prev = c.read(d/"results.json")[-1]
        gold = scorer.extract_exact_answer(labels[str(i)][-1])

        def passed(answer):
            pred = scorer.extract_exact_answer(answer)
            return bool(pred and scorer.answer_matches(pred,gold))

        success = passed(row["incumbent"])
        assert prev["answer"]==row["incumbent"] and success == prev["passed"]
        verdicts = [passed(a["answer"]) for a in row["alternatives"]]
        # Same subjective acceptance rates as C. Blocked mass stays on the incumbent.
        probs = [(.55 if row["c_switched"] else .1),.05]
        fix = sum(p for p,a,v in zip(probs,row["allowed"],verdicts) if a and v and not success)
        loss = sum(p for p,a,v in zip(probs,row["allowed"],verdicts) if a and not v and success)
        row.update(p_fix=round(float(fix),3),p_loss=round(float(loss),3),
                   baseline_pass=success,prediction_pass=passed(row["prediction"]),
                   matches=verdicts,other_matches=[x for x in row["other_mentions"] if passed(x)],
                   reference=gold)
        rows.append(row)
    assert len(rows)==43 and sum(r["baseline_pass"] for r in rows)==21
    Path(__file__).with_name("e.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("triggers",sum(r["trigger"] for r in rows),"passes",sum(r["prediction_pass"] for r in rows))
    for k in ("switched","protection","p_loss","p_fix"):
        print(k,[r["id"] for r in rows if r[k]])
    for r in rows:
        if r["c_switched"]:
            print(r["id"],r["switched"],r["evidence"][:125],r["baseline_pass"],r["prediction_pass"])
    f,l = (c.distribution([r[k] for r in rows]) for k in ("p_fix","p_loss"))
    print("fixed",f,"lost",l, "expected", sum(a*p for a,p in f.items()),sum(a*p for a,p in l.items()))
    print("net>=3, losses<=1",sum(p*q for a,p in f.items() for b,q in l.items() if a-b>=3 and b<=1))


if __name__ == "__main__":
    cases = locked()
    if "--blind" in sys.argv:
        print(json.dumps([r for d,r in cases.values()],ensure_ascii=False))
    else:
        evaluate(cases)
