"""Gather local lexical hits and previously observed hybrid hits before looking at labels.

BM25 supplies the first six documents in MAGE's top-10 hybrid search. No dense
queries are submitted. Excerpts and returned documents stay in ignored tmp/.
"""

import json

from inputs import AB, CACHE, V2, clauses, events, queries, read, runner, task, write


def probe_bank(qs):
    banks = {}
    seen = set()
    for i, history in qs.items():
        past = history[:-1]
        q = history[-1]
        final = [d for d in events(V2, i) if d["turn"] == len(past)]
        pools = {"whole": [q], "split": clauses(q), "earlier": past}
        real = {}
        for d in final:
            if d["decision"].get("action") != "search":
                continue
            query = d["decision"]["argument"]
            if isinstance(d.get("observation"), list):
                real.setdefault(query, d["observation"])
        for hits in real.values():
            seen.update(str(h["docid"]) for h in hits)
        pools["actual"] = list(real)
        pools["combined"] = list(dict.fromkeys([q, *pools["split"], *past]))
        archive = read(task(AB, i) / "archive.json")
        # Only previously reachable sources or leads from this case.
        saved = list(
            dict.fromkeys(
                str(v["docid"])
                for v in archive["entries"].values()
                if v["kind"] in {"lead", "source"}
            )
        )
        seen.update(saved)
        banks[i] = {"pools": pools, "saved": saved, "actual": real}
    return banks, seen


def gather():
    banks, seen = probe_bank(queries())
    mod = runner.load_source()
    assert mod.DEFAULT_SEARCH_TOP_K == 10
    env = runner.build_env(mod)
    print("Local index verified.", flush=True)
    six = mod.DEFAULT_SEARCH_TOP_K // 2 + 1
    for i, bank in banks.items():
        results = {}
        for group in bank["pools"].values():
            for query in group:
                if query not in results:
                    hits = json.loads(env.bm25_search(query, six))
                    results[query] = hits
                    seen.update(str(h["docid"]) for h in hits)
        bank["lexical"] = results
        print(
            i,
            "queries",
            len(results),
            "saved documents",
            len(bank["saved"]),
            flush=True,
        )
    docs = {doc: json.loads(env.get_document(doc))["text"] for doc in sorted(seen)}
    write(CACHE / "probe.json", {"banks": banks, "documents": docs})
    print("Local documents", len(docs))


if __name__ == "__main__":
    gather()
