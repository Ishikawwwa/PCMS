"""Recreate the PCMS diagrams locally from the pinned Travel trace. No provider calls."""

import base64
import json
from pathlib import Path

from tokenizers import Tokenizer

HERE = Path(__file__).parent.resolve()
ROOT = HERE.parents[2]
ART = HERE / "visuals"
ART.mkdir(exist_ok=True)
RUN = "concept-subspaces-lab-benchmark-20261206-164249-36d442"
TRIAL = ROOT / "runs" / RUN / "group-028/attempt-1"
DATA = TRIAL / "pcms"


def records(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8-sig").splitlines()]


def capture():
    journal = records(DATA / "pcms_memory.jsonl")
    events = records(TRIAL / "timeline.jsonl")
    read = next(q for q in records(DATA / "memory_reads.jsonl") if q["turn"] == 6)
    lo = next(
        e["seq"]
        for e in events
        if e["title"] == "PCMS traveler turn ended" and e["data"]["turn"] == 5
    )
    hi = next(
        e["seq"]
        for e in events
        if e["title"] == "PCMS traveler task prepared" and e["data"]["turn"] == 6
    )
    relevant = [e for e in events if lo < e["seq"] < hi]
    selection = next(e for e in relevant if e["title"] == "Selected concept evidence")
    context = selection["data"]
    assert context["through"] == 12 and read["initial_ids"] == context["required_ids"]
    assert all(e["title"] != "Clause gap packing" for e in relevant)
    db = {
        e["event"]["id"] + ":" + str(k): row
        for e in journal[: context["through"]]
        for k, row in enumerate(e["extraction"]["memories"])
    }
    labels = ["Brooke", "First-day accommodation", "Michael"]
    nodes = {c: [k for k, v in db.items() if c in v["concepts"]] for c in labels}
    assert [len(v) for v in nodes.values()] == [20, 15, 35]
    eligible = {c: {} for c in context["concepts"]}
    for e in relevant:
        if e["seq"] >= selection["seq"] or e["title"] != "Jev relevance response":
            continue
        d = e["data"]
        for k, r in d["result"]["answers"].items():
            assert k in db and d["concept"] in db[k]["concepts"]
            eligible[d["concept"]][k] = r["noul"]
    best = {}
    for values in eligible.values():
        for k, v in values.items():
            if v > 0.5:
                best[k] = max(best.get(k, 0), v)
    assert best == context["scores"]
    assert len({k for d in eligible.values() for k in d}) == 61
    assert sum(map(len, eligible.values())) == 93
    assert len(db) == 152 and len({c for v in db.values() for c in v["concepts"]}) == 27
    assert sum(len(set(v["concepts"])) for v in db.values()) == 378
    tokenizer = Tokenizer.from_file(
        str(ROOT / "external/qwen-tokenizer/tokenizer.json")
    )

    def count(s):
        return len(tokenizer.encode(s, add_special_tokens=False).ids)

    chosen = read["initial_ids"]
    pending = {tuple(pair) for pair in context["dependencies"]}
    priority = []
    for k in chosen:
        pair = (db[k]["subject"], db[k]["table"])
        if pair in pending:
            priority.append(k)
            pending.remove(pair)
    order = list(dict.fromkeys(priority + chosen))
    assert order == chosen and len(priority) == 4
    lines, seen = {}, set()
    rows = []
    for k in order:
        v = db[k]
        who = v["subject"]
        quote = v["quote"]
        key = (who, v["status"], quote)
        line = f"[{v['status']}] {who}: {quote} (evidence: {k})"
        if key not in seen:
            lines[k] = line
        seen.add(key)
        day, role = v["table"].split(" ", 1)
        n = ["First", "Second", "Third", "Fourth", "Fifth", "Sixth"].index(
            day.split("-")[0]
        ) + 1
        role = "stay" if role == "accommodation" else role
        tag = v["constraint_family"] or role
        rows.append(
            {
                "id": k,
                "name": f"{who} · Day {n} {tag}",
                "score": best[k],
                "priority": k in priority,
            }
        )
    assert [len(chosen), len(lines)] == [12, 10]
    # Simulate the final packing pass only. Verify each total with the pinned tokenizer.
    budgets = {}
    for cap in [256, 512, 768, 1024, 1280, 1536]:
        delivered = []
        sizes = []
        prev = 0
        for k in order:
            if k not in lines:
                sizes.append("Repeat")
                continue
            n = count("\n".join([*delivered, lines[k]]))
            if n > cap:
                sizes.append("Too long")
                continue
            sizes.append(n - prev)
            prev = n
            delivered.append(lines[k])
        if cap == 1024:
            assert (
                "\n".join(delivered) == read["context"]
                and prev == read["tokens"] == 913
            )
            assert [
                k for k, size in zip(order, sizes) if isinstance(size, int)
            ] == read["delivered_ids"]
        budgets[cap] = sizes

    def hotel(k):
        return json.loads(json.loads(db[k]["quote"])["output"])["selected_option"]

    reference = hotel("tool-output-3:2")
    result = json.loads((DATA / "result.json").read_bytes())
    actual = result["active"][6]["plan_json"][2]["selected_options"]["accommodation"]
    assert (
        result["sub_successes"][6]
        and actual["price"] == 432
        and reference["price"] == 787
    )
    assert (reference["room_type"], actual["room_type"]) == (
        "Private room",
        "Private room",
    )
    assert (reference["rating"], actual["rating"]) == (3, 2)
    assert hotel("tool-output-1:1")["price"] == 502
    visible = set(order).union(*nodes.values())

    def summary(v):
        if v["quote"].startswith("{"):
            raw = json.loads(json.loads(v["quote"])["output"])
            return raw["selected_value"]
        return v["quote"]

    details = {
        k: {
            "text": summary(v),
            "subject": v["subject"],
            "table": v["table"],
            "concepts": v["concepts"],
            "status": v["status"],
            "family": v["constraint_family"],
            "raw": v["quote"],
        }
        for k, v in db.items()
        if k in visible
    }
    return {
        "nodes": nodes,
        "records": details,
        "eligible": eligible,
        "rows": rows,
        "budgets": budgets,
        "query": journal[12]["event"]["text"],
        "reference": reference,
        "actual": actual,
        "excerpt": journal[12]["event"]["text"].splitlines()[4],
        "run": RUN,
    }


titles = [
    "One record belongs to three concepts",
    "Jev keeps the strongest match",
    "Seven records reach the actor",
    "Charlotte chooses a room",
]
slugs = ["01_subspaces", "02_relevance", "03_context", "04_decision"]
sources = [
    "Group 28 · pcms_memory.jsonl · First 12 evidence events, before Charlotte’s turn. Surfaces are schematic. Each dot represents one observed membership.",
    "Group 28 · timeline.jsonl · Initial whole-request Jev responses and Selected concept evidence. Only links above 0.50 are drawn.",
    "Group 28 · memory_reads.jsonl · Turn 6, indexed from zero. Token counts use the archived Qwen tokenizer and the final packed prompt.",
    "Group 28 · pcms_memory.jsonl and result.json · Brooke’s day 1 and Charlotte’s day 3 lodging selections. The example shows a successful match, without attributing it to a single constraint.",
]


def build():
    data = capture()
    for k, v in data["budgets"].items():
        print(k, v)
    template = (HERE / "stage.html.in").read_text(encoding="utf-8")
    config = {"titles": titles, "slugs": slugs, "sources": sources, "data": data}
    js = json.dumps(config, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    html = template.replace("__CONFIG__", js)
    imgs = []
    doc = [
        "# Per-concept memory subspaces",
        "",
        "A recorded read in Group Travel Planning. Follow one price constraint from the journal to the prompt, then compare the lodging the actor selected with the request.",
        "",
    ]
    for i, slug in enumerate(slugs):
        (ART / (slug + ".html")).write_text(
            html.replace("__MODE__", str(i)).replace("__PRINT__", ""), encoding="utf-8"
        )
        img = ART / (slug + ".png")
        if img.exists():
            encoded = base64.b64encode(img.read_bytes()).decode("ascii")
            imgs.append(
                f'<section><img src="data:image/png;base64,{encoded}" alt="{titles[i]}"><p>{sources[i]}</p></section>'
            )
        doc.extend(
            [f"![{titles[i]}](visuals/{slug}.png)", "", f"*Sources: {sources[i]}*", ""]
        )
    doc.extend(
        [
            "## Scope",
            "",
            f"Group Travel Planning, group 28, attempt 1, run `{RUN}`. PCMS used Qwen3.6-27B, Jev and a 1,024-token memory budget. The sequence illustrates one recorded turn. It does not estimate benchmark accuracy or establish causality.",
            "",
            "The diagrams follow the research-visuals skill from Google Gemini’s demolab repository. The interactive report embeds all four figures for offline use.",
        ]
    )
    (HERE / "report.md").write_text("\n".join(doc) + "\n", encoding="utf-8")
    (HERE / "report.html").write_text(
        html.replace("__MODE__", "-1").replace("__PRINT__", "".join(imgs)),
        encoding="utf-8",
    )


if __name__ == "__main__":
    build()
