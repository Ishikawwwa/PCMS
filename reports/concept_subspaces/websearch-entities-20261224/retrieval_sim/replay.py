"""Offline search replay. Run with .venv/Scripts/python -B -X utf8 .../replay.py."""

import json
import re
import sys
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.concept_subspaces import websearch_env as local
from experiments.concept_subspaces.evidence_challenge import norm
from experiments.concept_subspaces.websearch_actor import MAX_STEPS, query_key
from experiments.concept_subspaces.websearch_challenge import probes

TMP = ROOT / "tmp/entities-retrieval-sim"
RUNS = ROOT / "runs"
ENTITY = RUNS / "concept-subspaces-lab-websearch-20261224-085622-entities"
OLDER = RUNS / "concept-subspaces-lab-websearch-20261223-133635-challenge"
STOP = {
    "the",
    "and",
    "are",
    "was",
    "has",
    "had",
    "with",
    "this",
    "for",
    "that",
    "any",
    "who",
    "certain",
    "its",
    "out",
    "from",
    "what",
    "one",
    "name",
}


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def logged(folder, entries):
    with (folder / "timeline.jsonl").open(encoding="utf-8") as file:
        (scores,) = [
            e["data"]["origin_scores"]
            for e in map(json.loads, file)
            if e["title"] == "Competing candidate subspaces"
        ]
    winners = probes(entries, scores)
    assert [x["query"] for x in winners] == [
        x["query"] for x in read(folder / "step-0.json")["local_winners"]
    ]
    return [x["query"] for x in winners]


def keywords(text):
    return [w for w in norm(text).split() if len(w) > 2 and w not in STOP]


def source_title(text):
    match = re.search(r"(?im)^title:\s*([^\n]+)", text)
    return match[1][:150].strip() if match else ""


def prepare(folder):
    old = OLDER / folder.name
    hashes = {}
    for leaf in ["snapshot.json", "archive.json", "indexed-recall.json"]:
        data = (folder / leaf).read_bytes()
        assert (old / leaf).read_bytes() == data
        hashes[leaf] = sha256(data).hexdigest()
    a, d = read(folder / "archive.json"), read(folder / "step-0.json")
    assert read(folder / "snapshot.json")["context"] == d["prior"]
    review = d["challenge"]
    prefix = d["history"][: review["first_step"] - 1]
    assert [x["step"] for x in prefix] == list(range(1, len(prefix) + 1))
    seen = {query_key(x["argument"]) for x in prefix if x["action"] == "search"}
    base = dict(a["docs"])
    for row in prefix:
        if row["action"] == "get_document" and not row["error"]:
            doc = row["argument"]
            base[doc] = d["docs"][doc]
    leader = review["rounds"][0]["subject"]
    request = review["request"]
    field = request["field"]
    match = [k for k, v in base.items() if norm(leader) in norm(v)]
    assert leader and match
    titles = list(
        dict.fromkeys(source_title(base[k]) for k in match if source_title(base[k]))
    )
    prev, now = logged(old, a["entries"]), logged(folder, a["entries"])
    bound = f"{leader} {field}"
    variants = {
        "lead": [bound],
        "name_only": [leader],
        "short": [leader + " " + " ".join(keywords(field))],
        "linked_titles": [t + " " + field for t in titles],
        "current": now,
        "prior": prev,
        "current_field": [q + " " + field for q in now],
        "prior_field": [q + " " + field for q in prev],
        "mix": [bound, *prev],
        "mix_current": [bound, *now],
        "mix_field": [bound, *[q + " " + field for q in prev]],
        "mix_titles": [bound, *[t + " " + field for t in titles[:1]], *prev],
        "mix_reverse": [*prev[:2], bound, *prev[2:]],
    }
    plans = {}
    for policy, searches in variants.items():
        attempted = seen.copy()
        q = []
        for term in searches:
            if query_key(term) not in attempted:
                q.append(term)
                attempted.add(query_key(term))
        plans[policy] = q[:5]
    assert len(d["history"]) <= MAX_STEPS
    # Keep logged review docs entirely separate from prefix inputs.
    observed = [
        h["argument"]
        for h in d["history"][len(prefix) :]
        if h["action"] == "get_document"
        and not h["error"]
        and h["argument"] not in base
    ]
    return {
        "hashes": hashes,
        "prefix": len(prefix),
        "base": base,
        "plans": plans,
        "request": request,
        "leader": leader,
        "linked": match,
        "actual": len(d["history"]),
        "observed": observed,
        "logged": {doc: d["docs"][doc] for doc in observed},
        "check": [(p["query"], list(p["hits"])) for p in d["discovery"]["plan"]],
    }


def select(queries, hits, prefix, base, depth=2, limit=5):
    used = prefix
    seen = set(base)
    actions = []
    for q in queries[:limit]:
        if used + 3 > MAX_STEPS:  # one search, at least one open, one finish
            break
        used += 1
        opened = [doc for doc in hits[q] if doc not in seen][
            : min(depth, MAX_STEPS - used - 1)
        ]
        actions.append({"query": q, "opened": opened})
        used += len(opened)
        seen.update(opened)
    assert used + 1 <= MAX_STEPS
    return actions, used + 1


def gather():
    ids = read(ENTITY / "entity-screen.json")["screen"]
    assert len(set(ids)) == len(ids) == 7
    jobs = {str(i): prepare(ENTITY / f"task-{i}") for i in ids}
    print("Prepared all seven cases", flush=True)
    mage = local.load_source()
    assert mage.DEFAULT_SEARCH_TOP_K == 10
    env = local.build_env(mage)
    print("Index verified", flush=True)

    def six(q):
        return list(
            dict.fromkeys(
                str(row["docid"]) for row in json.loads(env.bm25_search(q, 6))
            )
        )

    for key, job in jobs.items():
        for q, original in job.pop("check"):
            assert six(q) == original[:6], q
        hits = {
            q: six(q)
            for q in dict.fromkeys(term for p in job["plans"].values() for term in p)
        }
        job["hits"] = hits
        docs = {}
        for plan in job["plans"].values():
            for depth in (1, 2):
                actions, _ = select(plan, hits, job["prefix"], job["base"], depth)
                for action in actions:
                    for doc in action["opened"]:
                        if doc not in docs:
                            docs[doc] = json.loads(env.get_document(doc))["text"]
        job["docs"] = docs
        print(
            key,
            len(hits),
            "lexical searches cached,",
            len(docs),
            "possible opens",
            flush=True,
        )
    save(TMP / "replay.json", jobs)


if __name__ == "__main__":
    gather()
