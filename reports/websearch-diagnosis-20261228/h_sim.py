"""H, offline prefix audit. No execution, invented fields or model calls.

A recovered open means a unique, executable tool argument (not a fully valid
JSON response). Compare each attempted action against its own original prefix.
Do not add up repeated actions as saved steps. A finish must still pass normal
verification and independent review. Without that review, no score changes.
"""
from pathlib import Path
import collections
import json
import re
import c_sim as c
from experiments.concept_subspaces.websearch_actor import validate, MAX_STEPS
from experiments.concept_subspaces.websearch_verification import probe


def lines(path):
    with path.open(encoding="utf-8-sig") as src:
        for line in src:
            yield json.loads(line)


def fields(raw):
    """Stop at the first incomplete field. Do not repair strings or braces."""
    obj = {}
    decoder = json.JSONDecoder()
    text = raw.lstrip()
    if not text.startswith("{"):
        return {}, None
    text = text[1:].lstrip()
    while text:
        try:
            key, end = decoder.raw_decode(text)
        except json.JSONDecodeError:
            return obj, "incomplete key"
        assert isinstance(key,str) and key not in obj
        text = text[end:].lstrip()
        assert text.startswith(":")
        text = text[1:].lstrip()
        try:
            value,end = decoder.raw_decode(text)
        except json.JSONDecodeError:
            return obj,key
        text = text[end:].lstrip()
        if not text or text[0] not in ",}":
            return obj,key
        obj[key] = value
        if text.startswith("}"):
            break
        text = text[1:].lstrip()
    return obj, None


def inspect(case):
    turn = max(int(p.stem.split("-")[-1]) for p in case.glob("step-*.json"))
    arch = c.read(case/f"online-{turn}"/"archive.json")
    assert arch["turns"]==turn
    actions = [e["data"] for e in lines(case/"actions.jsonl") if e["data"]["turn"]==turn]
    invalid = {e["data"]["step"]:e["data"]["error"] for e in lines(case/"timeline.jsonl")
               if e["title"]=="Invalid actor response" and e["data"].get("turn")==turn}
    usage = {e["request_id"]:e for e in lines(case/"usage.jsonl")
             if e.get("traveler")==turn and e.get("request_id")}
    calls = {}
    for entry in lines(case/"author_calls.jsonl"):
        if entry["turn"]!=turn:
            continue
        try:
            payload = json.loads(entry["messages"][-1]["content"])
        except json.JSONDecodeError:
            continue
        if not isinstance(payload,dict) or not {"remaining_steps","choices"} <= payload.keys():
            continue
        step = MAX_STEPS+1-payload["remaining_steps"]
        assert step not in calls
        calls[step] = (payload,entry["response"],usage[entry["request_id"]])
    assert invalid.keys() <= calls.keys()
    detail, docs, seen, tool = [], {}, set(), []
    lengths = 0
    for step, a in enumerate(actions,1):
        assert a["step"]==step
        if step in calls:
            menu, raw, bill = calls[step]
            lengths += int(bill["finish_reason"]=="length")
            try:
                obj = json.loads(raw)
                malformed = False
                cut = None
            except json.JSONDecodeError:
                assert step in invalid
                malformed = True
                obj, cut = fields(raw)
            if step in invalid:
                choice = obj.get("choice","")
                assert choice in menu["choices"]
                assert all(k in menu["passages"] for k in obj["passages"])
                record = dict(step=step,choice=choice,value=obj["value"],passages=obj["passages"],
                    stage=menu.get("check_stage"), malformed=malformed, incomplete_field=cut,
                    finish_reason=bill["finish_reason"], output_tokens=bill["output_tokens"],
                    output_cap=bill["output_cap"],request_id=bill["request_id"],error=invalid[step])
                if choice.startswith("finish:"):
                    ids = list(dict.fromkeys([choice.split(":",1)[1]]+obj["passages"]))
                    citations = [dict(docid=k.split(":")[0],quote=menu["passages"][k]) for k in ids]
                    act = dict(action="finish",argument=obj["value"],citations=citations)
                    record["citation_valid"] = validate(act,{"docs":{**arch["docs"],**docs}}) is None
                try:
                    query = probe(obj,menu)
                except ValueError as exc:
                    record["blocked"] = str(exc)
                else:
                    if choice.startswith("open:"):
                        doc = choice.split(":")[1]
                        assert doc not in docs and choice in menu["unread"]
                        move=dict(action="get_document",argument=doc)
                        assert validate(move,{"docs":docs,"seen":seen}) is None
                        record["unambiguous_open"] = doc
                        tool.append(doc)
                    else:
                        raise AssertionError("Unexpected action with complete verification fields")
                detail.append(record)
        obs = a["observation"]
        if isinstance(obs,list):
            seen.update(str(h["docid"]) for h in obs)
        elif obs.get("text") and obs.get("docid"):
            docs[str(obs["docid"])] = obs["text"]
    assert len(detail)==len(invalid)
    malformed = sum(r["malformed"] for r in detail)
    selected = list(dict.fromkeys(tool))
    return dict(trigger=bool(malformed), selected=selected, p_fix=0., p_loss=0.,
                evidence=f"{malformed} malformed, {lengths} provider length stops, "
                         f"{len(tool)} unambiguous opens ({len(selected)} distinct), no verified finish.",
                actor_calls=len(calls),steps=len(actions), malformed=malformed,
                length_stops=lengths, invalid=detail, open_attempts=len(tool),
                recoverable=bool(tool),verified_finishes=0)


def main():
    cases = {}
    for run in c.FOLDERS:
        for i in c.read(run/"manifest.json")["task_ids"]:
            if i==65:
                continue
            assert i not in cases
            case=run/f"task-{i}"
            cases[i]=(case,dict(id=i,**inspect(case)))
    assert len(cases)==43
    scorer = c.load_source()
    labels = c.read(c.RUNS/"concept-subspaces-references/websearch.json")["answers"]
    rows = []
    for i,(case,row) in cases.items():
        prev = c.read(case/"results.json")[-1]
        row.update(baseline_pass=prev["passed"],prediction_pass=prev["passed"],prediction=prev["answer"])
        gold = scorer.extract_exact_answer(labels[str(i)][-1])
        for item in row["invalid"]:
            if item.get("citation_valid"):
                # Post-hoc diagnostic only. This candidate did not pass the gate.
                item["prefix_text_matches"] = scorer.answer_matches(scorer.extract_exact_answer(item["value"]),gold)
        if row["trigger"]:
            print(i,prev["passed"], row["evidence"])
        rows.append(row)
    Path(__file__).with_name("h.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print({k:sum(r[k] for r in rows) for k in ["actor_calls","malformed","length_stops","steps","open_attempts","recoverable"]})
    print(collections.Counter((e["choice"].split(":")[0],e["incomplete_field"],e.get("citation_valid"),
                               e.get("prefix_text_matches"), e["finish_reason"]) for r in rows for e in r["invalid"]))


if __name__=="__main__":
    main()
