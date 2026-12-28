"""Manual primary failure assignments. Never imported by selection code."""
import csv, json
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
def read(name):return json.loads((HERE/name).read_text(encoding="utf-8"))
groups={
    "Discovery":{
        37:"The watch search ended at a familiar model without tying that model to the owner's first watch.",
        38:"A common subject word, Mathematics, occurs in the evidence. The clues did not establish the parent or link that subject to the right person.",
        41:"The actor submitted Duncan Clarke after 10 steps. It did not find the biographical chain for the requested person.",
        43:"The identified supervisor did not match the thesis and field research clues. The cited reference trail was absent.",
        46:"A related book won. Even the alternative selected by C and E was another incorrect title.",
        55:"The actor chose Napoleon without locating the documents tying the other family member to the historical incident.",
        57:"A plausible series title displaced the intended show. No identifying reference was retrieved.",
        59:"The required surname lay beyond the benchmark's readable limit in a document. The accessible evidence lacked a usable match.",
        61:"The actor returned Homo sapiens at step 15 without identifying the animal featured in the book."
    },
    "Unopened lead":{
        26:"Document 43063 on Nadia Santini named the business. The Jev intersection test ranked it 7th for five opens.",
        42:"The snippet for 8674 contained the requested author among other writers. The name alone did not establish the biography.",
        48:"The unopened source 67984 could anchor an actor's biography. Another clue was still needed to establish the series.",
        50:"The unopened reference 58530 gave town context. It did not by itself identify the franchise founder.",
        51:"The actor overlooked a biographical lead in 44116. Three unopened documents contained the name. G ranked 44116 7th for six opens.",
        65:"Search returned 15715 at step 28, rank 11. Its body names the nickname near character 565. Step 29 pursued another person and step 30 ended without a submission."
    },
    "Repeated or invalid actions":{
        20:"22 duplicate queries and two empty arguments. The actor chose the wrong cast member.",
        47:"Seven duplicate searches and six empty arguments. An unread reference remained. D's legal fallback named the wrong person.",
        52:"Six duplicate searches and eight empty arguments. Document 64030 supplied a related person. The family name remained unresolved.",
        54:"24 rejected actions, including incomplete outputs. Both C and E had a supported title. D could also submit it.",
        66:"20 duplicate searches and one empty argument. The proposed replacement lacked a document opened during the final and was excluded."
    },
    "Wrong selection with evidence":{
        19:"Several documents named the correct bird. The actor selected a bird linked to the wrong state.",
        27:"The actor chose a different musician despite the requested person being in its evidence. E could submit a quote from 85355.",
        49:"An earlier response identified the team and 86819 linked it to Enugu. The final applied a different team's founding details."
    }
}
audit=read("audit.json")+[read("late-65.json")]
assert len(audit)==len({r["id"] for r in audit})==44
assert {r["id"] for r in audit if not r["passed"]}=={i for g in groups.values() for i in g}
rows=[]
for category,group in groups.items():
    for i,reason in group.items():
        data=next(r for r in audit if r["id"]==i)
        rows.append(dict(task=i,category=category,diagnosis=reason,scope="separate" if i==65 else "locked",**data))
assert len(rows)==23
with (HERE/"misses.csv").open("w",encoding="utf-8-sig",newline="") as s:
    writer=csv.DictWriter(s,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
print(Counter(r['category'] for r in rows))
print(Counter((r["cohort"],r["passed"]) for r in audit))
print("Rejected in loop group",sum(r["rejected"] for r in rows if r["category"].startswith("Repeated")))
