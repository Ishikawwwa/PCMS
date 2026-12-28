"""Explore cause and specificity of an answer-type mismatch using dated evidence.

Inputs are the actor's menu and actual proposal. This deterministic span
diagnostic changes a string for rescoring only. It does not simulate a new LLM.
"""

import json
import re

from decisions import aggregate
from inputs import (
    AB,
    HERE,
    PREFIX,
    RUNS,
    V2,
    lines,
    norm,
    queries,
    read,
    releases,
    runner,
    task,
    write,
)


def named_span(question, answer, passages):
    # A quoted span directly adjacent to a word in the request can denote
    # a different referent from an unquoted label in the same source.
    words = {x for x in norm(question).split() if len(x) >= 4}
    alternatives = {}
    for pid, text in passages.items():
        if not answer or norm(answer) not in norm(text):
            continue
        for match in re.finditer(r'["“]([^"“”\n]+)["”]', text):
            phrase = match.group(1).strip()
            if len(phrase) > 240 or not phrase or norm(phrase) == norm(answer):
                continue
            left = norm(text[: match.start()]).split()[-1:]
            right = norm(text[match.end() :]).split()[:1]
            adjacent = set(left + right) & words
            if adjacent:
                alternatives[phrase] = (pid, sorted(adjacent))
    return alternatives


def apply(q, proposal, menu):
    proposals = named_span(q, proposal, menu)
    unique = next(iter(proposals)) if len(proposals) == 1 else proposal
    return {"base": proposal, "selected": unique, "alternatives": proposals}


def screen(base, qs):
    output = {}
    for i, history in qs.items():
        folder = task(base, i)
        turn = len(history) - 1 if base == V2 else 0
        state = read(folder / f"step-{turn}.json")
        if base == AB:
            h = next(h for h in state["history"] if h.get("review"))
            step = h["step"]
            answer = h["review"]["answer"]
        else:
            step = len(state["history"])
            answer = state["answer"]
        calls = [x for x in lines(folder / "author_calls.jsonl") if x["turn"] == turn]
        # Some earlier methods used scripted actions. Match the precise remaining budget.
        menus = [json.loads(c["messages"][-1]["content"]) for c in calls]
        selected = [m for m in menus if m.get("remaining_steps") == 31 - step]
        assert len(selected) == 1, (base, i, step, len(selected))
        menu = selected[0]
        output[i] = apply(history[-1], answer, menu["passages"])
    return output


def report(mod, refs, out):
    base = aggregate(mod, refs, {i: v["base"] for i, v in out.items()})
    new = aggregate(mod, refs, {i: v["selected"] for i, v in out.items()})
    changes = {k: v for k, v in out.items() if v["base"] != v["selected"]}
    return {"base": base, "new": new, "changes": changes}


if __name__ == "__main__":
    mod = runner.load_source()
    refs = releases(mod)
    qs = queries()
    older = read(HERE / "decisions.json")["older"]["individual"]
    all_runs = [V2, AB] + [RUNS / (PREFIX + n) for n in older]
    result = {}
    for name in all_runs:
        res = report(mod, refs, screen(name, qs))
        print(name.name[-17:], res["new"], list(res["changes"]))
        result[name.name[len(PREFIX) :]] = res
    write(HERE / "spans.json", result)
