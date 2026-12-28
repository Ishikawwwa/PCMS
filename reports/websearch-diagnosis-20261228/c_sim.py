r"""C. Offline comparison of scoped alternatives on already seen documents.

Run from repository root with .venv\Scripts\python.exe -B reports/websearch-diagnosis-20261228/c_sim.py
No judge or model calls. --blind prints choices without labels. Selection is a
locked function of the pre-submit evidence and provisional action. The incumbent
is the action the baseline would submit, including an empty attempted response.
"""
from pathlib import Path
import collections
import json
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.concept_subspaces.websearch_actor import passages
from experiments.concept_subspaces.websearch_env import load_source

RUNS = ROOT / "runs"
FOLDERS = [next(RUNS.glob("*websearch-"+s))
           for s in ("20261227-*eligible-rival","20261227-*unseen-02","20261228-*unseen-03")]


def read(path):
    return json.loads(path.read_bytes())


def norm(s):
    s = unicodedata.normalize("NFKD", s or "").casefold().replace("&", " and ")
    return " ".join(re.findall(r"\w+", "".join(x for x in s if not unicodedata.combining(x))))


def contains(phrase, text):
    return bool(phrase and f" {phrase} " in f" {text} ")


def choose(q, archive):
    # Rebuild passage IDs only to resolve existing references and verify quotes.
    source = {}
    for doc, text in {**archive["docs"], **q["docs"]}.items():
        source.update({pid: row["quote"] for pid, row in passages(doc, text).items()})
    lookup = {(pid.split(":")[0], text): pid for pid, text in source.items()}
    text = {pid: norm(s) for pid, s in source.items()}

    def refs(rows):
        return [lookup.get((x["docid"], " ".join(x["quote"].split()))) for x in rows]

    challenges = q.get("challenge", {})
    pool = {}
    incumbent = q["answer"]
    current = norm(incumbent)

    def offer(answer, entity, ids, tag, good=(), bad=(), value=0):
        name = norm(answer)
        if not name or len(name) > 180:
            return
        entity = norm(entity) or name
        ids = sorted({pid for pid in ids if pid in text})
        # Distinguish the requested value from the owner. Never merge across owners.
        matched = [pid for pid in ids if contains(name, text[pid])]
        if not matched:
            return
        key = (name, entity)
        item = pool.setdefault(key, dict(answer=answer, owner=entity, tags=set(),
                                        docs={}, checks={}, value=0))
        item["tags"].add(tag)
        for pid in matched:
            doc = pid.split(":")[0]
            direct = contains(entity, text[pid])
            if doc not in item["docs"] or direct > item["docs"][doc][0]:
                item["docs"][doc] = (direct, pid)
        # Repeated nominations do not count as new clues. Keep each check intact.
        pair = (len(good), len(bad))
        item["checks"].setdefault(pair, (list(good), list(bad), ids))
        item["value"] = max(item["value"], value)

    for row in challenges.get("ranking", []):
        good = [k for k in row.get("supported_conditions", []) if k not in row["conflicts"]]
        offer(row["answer"], row.get("subject"), row["passages"], "review",
              good, row["conflicts"], row.get("support", {}).get("value",0))
    board = q.get("competition", {})
    for row in (board.get("checks") or {}).get("rows", {}).values():
        linked = {k:v for k,v in row["cells"].items()
                  if v[1:] in source and source[v[1:]] == board["sources"].get(v[1:])}
        offer(row["name"], row["name"], [v[1:] for v in linked.values()], "entity",
              [k for k,v in linked.items() if v.startswith("+")],
              [k for k,v in linked.items() if v.startswith("-")])
    for entry in archive["entries"].values():
        if entry["kind"] == "decision" and entry["turn"] < archive["turns"]:
            _, sep, answer = entry["text"].partition("Prior response (unverified): ")
            if sep:
                offer(answer, answer, refs(entry.get("references", [])), "prior")
    offer(incumbent, incumbent, refs(q["citations"]), "incumbent")
    candidates = []
    for item in pool.values():
        hits, conflicts = max(item["checks"], key=lambda a: (a[0]-a[1], a[0], -a[1]))
        verified, opposed, checks = item["checks"][(hits,conflicts)]
        pids = [pid for direct,pid in sorted(item["docs"].values(), reverse=True)][:2]
        linked = any(direct for direct,_ in item["docs"].values())
        # Two distinct doc IDs are corroboration proxies, not independent publishers.
        # The value must occur literally, with a second doc or multiple saved clues.
        strength = hits - conflicts + (len(pids)-1) + 0.5*linked + 0.5*item["value"]
        if "review" in item["tags"]:
            strength += .25
        candidates.append(dict(answer=item["answer"],owner=item["owner"],tags=sorted(item["tags"]),
            evidence_ids=pids,clues=verified,conflicts=opposed,check_ids=checks,
            supported=hits>=2 or len(pids)>=2,score=round(strength,3)))
    candidates.sort(key=lambda c:(-c["score"], norm(c["answer"]), c["owner"]))
    best = {}
    for c in candidates:
        best.setdefault(norm(c["answer"]), c)
    baseline = best.pop(current,None)
    # An owner or prior response is not necessarily the requested field. Only a
    # candidate also proposed for this final question can replace the answer.
    final_names = {norm(r["answer"]) for r in challenges.get("ranking", [])}
    rivals = [r for key,r in best.items() if key in final_names
              and r["supported"] and r["score"]>=1.5][:2]
    selected = list(dict.fromkeys(pid.split(":")[0] for r in rivals for pid in r["evidence_ids"]))
    margin = round(rivals[0]["score"] - (baseline or {}).get("score",0),3) if rivals else None
    # Compare two challengers at most. Only the strongest can actually displace.
    switch = bool(rivals and (not current or margin>=1) and not rivals[0]["conflicts"])
    for c in rivals:
        c["excerpts"] = [source[p] for p in c["evidence_ids"]]
    message = " / ".join(f"{r['answer']} ({', '.join(r['evidence_ids'])}, "
                         f"{len(r['clues'])} clues, {len(r['conflicts'])} conflicts)" for r in rivals)
    return dict(trigger=bool(rivals), selected=selected, evidence=message or "No supported rival",
                incumbent=incumbent, baseline=baseline, alternatives=rivals, margin=margin,
                switched=switch, prediction=rivals[0]["answer"] if switch else incumbent,
                other_mentions=[r["answer"] for r in best.values() if r not in rivals],
                steps=len(q["history"]))


def locked():
    cases = {}
    for folder in FOLDERS:
        for i in read(folder/"manifest.json")["task_ids"]:
            if i == 65:
                continue
            assert i not in cases
            d = folder/f"task-{i}"
            turn = max(int(p.stem.split("-")[-1]) for p in d.glob("step-*.json"))
            q = read(d/f"step-{turn}.json")
            assert 0 < len(q["history"]) <= 30
            arch = read(d/f"online-{turn}"/"archive.json")
            assert arch["turns"] == turn
            cases[i] = (d,dict(id=i,**choose(q,arch)))
    assert len(cases)==43
    return cases


def distribution(probs):
    mass = [1.]
    for p in probs:
        next_mass = [0.]*(len(mass)+1)
        for k,m in enumerate(mass):
            next_mass[k] += m*(1-p)
            next_mass[k+1] += m*p
        mass = next_mass
    return {i:p for i,p in enumerate(mass) if p}


def evaluate(cases):
    # Only here, after the complete predictions are frozen, access external labels.
    scorer = load_source()
    labels = read(RUNS/"concept-subspaces-references/websearch.json")["answers"]
    rows = []
    for i, (d, row) in cases.items():
        prev = read(d/"results.json")[-1]
        gold = scorer.extract_exact_answer(labels[str(i)][-1])
        def passed(answer):
            pred = scorer.extract_exact_answer(answer)
            return bool(pred and scorer.answer_matches(pred,gold))
        success = passed(row["incumbent"])
        assert prev["answer"]==row["incumbent"] and success == prev["passed"]
        improved = passed(row["prediction"])
        verdicts = [passed(c["answer"]) for c in row["alternatives"]]
        # Subjective simulated choice, separate from the deterministic policy.
        # A model might accept a qualifying swap 55% of the time, a weaker
        # first challenger 10%, and second 5%. Any other outcome retains baseline.
        # No new answers invented. In particular P(fix) is 0 for absent answers.
        probs = [(.55 if row["switched"] else .1), .05][:len(verdicts)]
        fix = sum(p for p,v in zip(probs,verdicts) if v and not success)
        loss = sum(p for p,v in zip(probs,verdicts) if not v and success)
        row.update(p_fix=round(float(fix),3),p_loss=round(float(loss),3),
                   baseline_pass=success, prediction_pass=improved,
                   matches=verdicts, other_matches=[x for x in row["other_mentions"] if passed(x)],
                   reference=gold)
        rows.append(row)
    assert sum(r["baseline_pass"] for r in rows)==21
    (Path(__file__).with_name("c.json")).write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("triggers",sum(r["trigger"] for r in rows),"passes",sum(r["prediction_pass"] for r in rows))
    for r in rows:
        if not r["baseline_pass"] or r["switched"]:
            print(r["id"], "swap" if r["switched"] else "hold", r["baseline_pass"],r["prediction_pass"],
                  r["reference"],r["matches"], r["other_matches"],r["evidence"][:80])
    f,l = (distribution([r[k] for r in rows]) for k in ("p_fix","p_loss"))
    print("fixed", f, "lost",l)
    print("net>=3, losses<=1",sum(p*q for a,p in f.items() for b,q in l.items() if a-b>=3 and b<=1))


if __name__=="__main__":
    cases = locked()
    if "--blind" in sys.argv:
        print(json.dumps([r for d,r in cases.values()],ensure_ascii=False))
    else:
        evaluate(cases)
