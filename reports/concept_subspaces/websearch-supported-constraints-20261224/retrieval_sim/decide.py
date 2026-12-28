"""Choose review alternatives from the trace without accessing evaluator references."""

import re
from difflib import SequenceMatcher
from hashlib import sha256

from fetch import CASES, HERE, norm, prepare, read, save, terms

from experiments.concept_subspaces.websearch_actor import passages


def inspect(folder, cache):
    d = read(folder / "step-0.json")
    a = read(folder / "archive.json")
    snapshot = read(folder / "snapshot.json")
    assert snapshot["context"] == d["prior"]
    assert prepare(folder) == {
        k: cache[k] for k in ("remaining", "previous", "field", "probes")
    }
    request = d["challenge"]["request"]
    base = d["answer"]
    steps = len(d["history"])
    assert steps <= 30 and d["history"][-1]["action"] == "finish"
    rank = d["challenge"]["ranking"]
    fields = set(terms(request["field"]))
    query = terms(snapshot["query"])
    docs = {**a["docs"], **d["docs"]}
    records = {
        pid: val["quote"]
        for doc, body in docs.items()
        for pid, val in passages(doc, body).items()
    }
    quotes = {}
    strengths = []
    for row in rank:
        name = row["answer"].strip()
        if not name or not row["grounded"]:
            continue
        for pid in row["values"]:
            txt = records[pid]
            if f" {norm(name)} " not in f" {norm(txt)} ":
                continue
            for match in re.finditer(r'["“]([^"“”]{5,180})["”]', txt):
                title = match[1].strip()
                left = norm(txt[: match.start()]).split()[-1:]
                right = norm(txt[match.end() :]).split()[:1]
                links = [w for w in left + right if len(w) >= 4 and w in fields]
                if (
                    links
                    and norm(title) != norm(name)
                    and norm(title) != norm(base)
                    and "|" not in title
                    and len(title.split()) >= 2
                ):
                    quotes.setdefault(
                        norm(title), {"proposal": title, "pid": pid, "adjacent": links}
                    )
            doc = pid.split(":")[0]
            text = terms(docs[doc])
            block = SequenceMatcher(
                None, query, text, autojunk=False
            ).find_longest_match()
            strengths.append(
                {
                    "name": name,
                    "doc": doc,
                    "pid": pid,
                    "strength": block.size,
                    "common": " ".join(text[block.b : block.b + block.size]),
                }
            )
    ordered = sorted(strengths, key=lambda x: -x["strength"])
    unique = {}
    for s in ordered:
        unique.setdefault(norm(s["name"]), s)
    alternate = None
    if len(unique) > 1:
        first, second = list(unique.values())[:2]
        if (
            first["strength"] >= 5
            and first["strength"] >= second["strength"] + 2
            and norm(first["name"]) != norm(base)
        ):
            alternate = first
    link = {}
    if cache["previous"] and cache["probes"]:
        prior = cache["previous"][0]
        if prior["names"]:
            anchor = prior["names"][0]
            anchor_words = norm(anchor).split()
            oldpid = next(
                (
                    k
                    for k, t in records.items()
                    if k.split(":")[0] in prior["cited"]
                    and f" {norm(anchor)} " in f" {norm(t)} "
                ),
                None,
            )
            # A token repeated verbatim in the request offers no independent bridge.
            if oldpid and set(anchor_words).isdisjoint(norm(snapshot["query"]).split()):
                for key in cache["probes"]:
                    if cache["support"][key] and cache["support"][key][0]["words"]:
                        support = cache["support"][key][0]
                        link[key] = {
                            "proposal": prior["value"],
                            "witness": oldpid,
                            "anchor": anchor,
                            "pid": support["pid"],
                            "role": support["words"],
                        }
    role = next(iter(quotes.values())) if len(quotes) == 1 else None
    outputs = {}

    def variant(name, probe=None, use_quote=False, use_strength=False):
        result = base
        source = "unchanged"
        cost = steps
        pids = []
        if use_strength and alternate:
            result = alternate["name"]
            source = "matching clause"
            pids = [alternate["pid"]]
        if use_quote and role:
            result = role["proposal"]
            source = "quoted field"
            pids = [role["pid"]]
        if probe in cache["probes"]:
            cost += 1 + len(cache["hits"][probe])
            if probe in link:
                result = link[probe]["proposal"]
                source = "prior bridge"
                pids = [link[probe]["witness"], link[probe]["pid"]]
        assert cost <= 30 and len(pids) <= 5
        outputs[name] = {
            "answer": result,
            "actions": cost,
            "rule": source,
            "quotes": pids,
        }

    variant("logged")
    variant("quote", use_quote=True)
    variant("bridge", "linked")
    variant("clause", use_strength=True)
    for probe in ("linked", "short", "field", "anchor"):
        variant("both_" + probe, probe, True)
        variant("three_" + probe, probe, True, True)
    return {
        "quoted": role,
        "bridges": link,
        "clause": alternate,
        "source_overlap": list(unique.values())[:3],
        "outputs": outputs,
        "snapshot_hash": sha256((folder / "snapshot.json").read_bytes()).hexdigest(),
    }


def run():
    cache = read(HERE / "probes.json")
    decisions = {p.name: inspect(p, cache[p.name]) for p in CASES}
    save(HERE / "decisions.json", decisions)
    print("Predictions", sha256((HERE / "decisions.json").read_bytes()).hexdigest())
    for k, item in decisions.items():
        print(
            k,
            item["outputs"]["logged"]["answer"],
            "->",
            item["outputs"]["both_linked"]["answer"],
            "extra",
            item["clause"],
        )


if __name__ == "__main__":
    run()
