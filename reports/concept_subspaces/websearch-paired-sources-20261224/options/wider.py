"""Explore one change in the allocation of remaining search actions."""
import math
from collections import Counter
import re
import json

from check import HERE, RUN, read, save, env, source_data, norm, MAX_STEPS
from experiments.concept_subspaces.websearch_actor import passages, query_key


def words(s):
    return set(norm(s).split())


def pick(docs, clues):
    # This proxy only estimates source coverage. It cannot verify relationships.
    df = Counter(term for text in docs.values() for term in words(text))
    def weight(terms):
        return sum(math.log((len(docs)+1)/(1+df[x])) for x in sorted(terms))
    def grade(key):
        spans = [words(p["quote"]) for p in passages(key, docs[key]).values()]
        return round(sum(max((weight(words(q) & span) for span in spans), default=0) /
                         max(1e-8, weight(words(q))) for q in clues), 6)
    return dict(sorted(((k,grade(k)) for k in docs),key=lambda kv:-kv[1]))


def title(text):
    name = re.search(r"(?im)^title:\s*([^\n]+)", text)
    return (name[1] if name else text.splitlines()[0]).strip()[:150]


def collect(engine, k, previous):
    if previous["protected"]:
        return {"protected": True}
    job = source_data(RUN / f"task-{k}")
    remaining = MAX_STEPS - job["steps"]
    seen = job["seen"].copy()
    new, follow = {}, {}
    actions = []
    def lookup(q, limit, destination):
        nonlocal remaining
        hits = [str(x["docid"]) for x in json.loads(engine.bm25_search(q, 6))]
        remaining -= 1
        opened = []
        for doc in hits:
            if doc in seen:
                continue
            if len(opened) >= limit or remaining == 0:
                break
            destination[doc] = json.loads(engine.get_document(doc))["text"]
            seen.add(doc)
            opened.append(doc)
            remaining -= 1
        actions.append(dict(query=q, opened=opened))
        return hits
    for step in previous["policies"]["pair"]["steps"]:
        if remaining < 5:
            break
        hits = lookup(step["query"], 1, new)
        if hits != step["top"]:
            raise RuntimeError("The lexical results changed since the original diagnostic")
    if not new:
        return {"no_open": True}
    order = pick(new, job["queries"]["single"])
    first = next(iter(order))
    heading = title(new[first])
    if heading and query_key(heading) not in job['earlier'] and remaining >= 2:
        lookup(heading, 2, follow)
    assert remaining >= 0
    return dict(steps=actions, first=first, order=order, title=heading, follow=list(follow),
                total_actions=MAX_STEPS - remaining)


def main():
    lookup = read(HERE / "lookups.json")
    mage = env.load_source()
    engine = env.build_env(mage)
    plan = {k:collect(engine,k,x) for k,x in lookup.items()}
    save("wider-lookups.json", plan)
    from experiments.concept_subspaces import run_websearch as w
    matches = {}
    for row in w.dataset():
        k = str(row["id"])
        if k not in plan or "first" not in plan[k]:
            continue
        key = mage.extract_exact_answer(row["answers"][-1])
        d = plan[k]
        matches[k] = {}
        for doc in list(d["order"]) + d["follow"]:
            text = json.loads(engine.get_document(doc))["text"]
            if norm(key) in norm(text):
                spans = passages(doc, text)
                matches[k][doc] = dict(heading=title(text),
                    source_type="pair" if doc in d["order"] else "follow",
                    matching_passages=[pid for pid,v in spans.items() if norm(key) in norm(v["quote"])])
                print(k, doc, title(text), matches[k][doc]["matching_passages"])
        print(k, d['total_actions'],d['first'],d["title"],d["order"],d["follow"],matches[k])
    save("wider-availability.json",matches)


if __name__=="__main__":
    main()
