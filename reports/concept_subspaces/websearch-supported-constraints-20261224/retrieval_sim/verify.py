"""Replay the combined plan's extra actions and validate its exact cited spans."""

import json
from hashlib import sha256

from fetch import CASES, HERE, local, query_key, read, save

from experiments.concept_subspaces.websearch_actor import passages, validate


def check():
    scores = read(HERE / "scores.json")
    assert (
        scores["decision_sha256"]
        == sha256((HERE / "decisions.json").read_bytes()).hexdigest()
    )
    decisions = read(HERE / "decisions.json")
    jobs = read(HERE / "probes.json")
    mod = local.load_source()
    assert mod.DEFAULT_SEARCH_TOP_K == 10
    env = local.build_env(mod)
    checks = {}
    for folder in CASES:
        case = folder.name
        d = read(folder / "step-0.json")
        a = read(folder / "archive.json")
        result = decisions[case]["outputs"]["both_linked"]
        state = {
            "queries": list(d["queries"]),
            "seen": dict(d["seen"]),
            "docs": {**a["docs"], **d["docs"]},
        }
        count = len(d["history"])
        trace = []
        job = jobs[case]
        if "linked" in job["probes"]:
            q = job["probes"]["linked"]
            assert not validate({"action": "search", "argument": q}, state)
            hits = json.loads(env.bm25_search(q, 6))
            state["queries"].append(query_key(q))
            available = [str(x["docid"]) for x in hits]
            state["seen"].update({str(x["docid"]): x["snippet"] for x in hits})
            expected = [doc for doc in available if doc not in state["docs"]][
                : min(2, 29 - count)
            ]
            assert job["hits"]["linked"] == expected
            count += 1
            trace.append({"query": q, "lexical_ids": available})
            for doc in expected:
                assert not validate({"action": "get_document", "argument": doc}, state)
                state["docs"][doc] = json.loads(env.get_document(doc))["text"]
                count += 1
                trace.append({"open": doc})
        assert count == result["actions"] <= 30
        witness = {}
        for pid in result["quotes"]:
            doc = pid.split(":")[0]
            witness[pid] = passages(doc, state["docs"][doc])[pid]
        action = {
            "action": "finish",
            "argument": result["answer"],
            "citations": list(witness.values()) or d["citations"],
        }
        assert not validate(action, state)
        actor, review = 0, 0
        if witness:

            def freq(path, expected_quotes):
                return sum(
                    any(
                        quote in message["content"].replace('\\"', '"')
                        for message in r["messages"]
                        for quote in expected_quotes
                    )
                    for r in map(
                        json.loads, path.read_text(encoding="utf-8").splitlines()
                    )
                )

            targets = tuple(v["quote"] for v in witness.values())
            actor = freq(folder / "author_calls.jsonl", targets)
            review = freq(folder / "matrix-review/author_calls.jsonl", targets)
        checks[case] = {
            "extra": trace,
            "validated": True,
            "steps": count,
            "evidence": witness,
            "actor_full_quote_calls": actor,
            "review_full_quote_calls": review,
        }
        if witness:
            print(case, witness, flush=True)
    save(HERE / "verification.json", checks)


if __name__ == "__main__":
    check()
