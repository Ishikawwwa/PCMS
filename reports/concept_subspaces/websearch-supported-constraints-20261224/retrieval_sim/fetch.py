"""Gather offline lexical probes without loading the answer release."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.concept_subspaces import websearch_env as local
from experiments.concept_subspaces.evidence_challenge import norm
from experiments.concept_subspaces.websearch_actor import passages, query_key

RUN = (
    ROOT / "runs/concept-subspaces-lab-websearch-20261224-113402-supported-constraints"
)
CASES = sorted(p for p in RUN.glob("task-*") if p.is_dir())
assert len(CASES) == 11
STOP = {
    "name",
    "the",
    "they",
    "that",
    "these",
    "this",
    "which",
    "their",
    "what",
    "when",
    "who",
    "his",
    "her",
    "for",
    "from",
    "about",
    "with",
    "its",
    "certain",
    "and",
    "one",
    "first",
    "show",
    "any",
    "two",
    "them",
    "was",
    "were",
    "some",
    "between",
    "provide",
}


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def terms(text):
    return [w for w in norm(text).split() if len(w) >= 3 and w not in STOP]


def source_names(refs):
    proper = re.compile(r"\b[A-Z][a-z]{3,}\b")
    freq = Counter(
        w for text in refs for w in proper.findall(text) if w.lower() not in STOP
    )
    headings = {
        w
        for text in refs
        for line in text.splitlines()
        if 1 <= len(line.split()) <= 8 and ":" not in line and not line.endswith(".")
        for w in proper.findall(line)
    }
    return sorted(
        [w for w, n in freq.items() if n >= 2],
        key=lambda w: (w in headings, freq[w], len(w)),
        reverse=True,
    )


def previous(a, field, current):
    requested = set(terms(field))
    options = []
    if not requested:
        return options
    for v in a["entries"].values():
        if v["kind"] != "decision":
            continue
        question, sep, value = v["text"].partition("\nPrior response (unverified): ")
        if (
            not sep
            or not value
            or value == "unanswered"
            or norm(value) == norm(current)
            or len(value.split()) > 10
        ):
            continue
        overlap = len(requested.intersection(terms(question))) / len(requested)
        ids = list(dict.fromkeys(row["docid"] for row in v["references"]))
        if overlap < 0.7 or not ids:
            continue
        names = source_names([a["docs"][doc] for doc in ids])
        options.append(
            {
                "value": value,
                "turn": v["turn"],
                "overlap": overlap,
                "cited": ids,
                "names": names[:10],
            }
        )
    return sorted(
        options, key=lambda item: (item["overlap"], item["turn"]), reverse=True
    )


def prepare(folder):
    a = read(folder / "archive.json")
    d = read(folder / "step-0.json")
    request = d["challenge"]["request"]
    field = request["field"]
    spare = 30 - len(d["history"])
    old = previous(a, field, d["answer"])
    probes = {}
    if old and spare >= 2:
        first = old[0]
        anchor = " ".join(first["names"][:1])
        value = first["value"]
        variants = {
            "linked": f"{value} {anchor} {field}",
            "short": f"{value} {anchor}",
            "field": f"{value} {field}",
            "anchor": f"{anchor} {field}",
        }
        for name, q in variants.items():
            if query_key(q) not in d["queries"]:
                probes[name] = q.strip()
    return {"remaining": spare, "previous": old, "field": field, "probes": probes}


def gather():
    jobs = {folder.name: prepare(folder) for folder in CASES}
    for k, item in jobs.items():
        print(k, item["probes"], flush=True)
    env = local.build_env(local.load_source())
    for directory in CASES:
        case = jobs[directory.name]
        d = read(directory / "step-0.json")
        a = read(directory / "archive.json")
        base = set(a["docs"]) | set(d["docs"])
        case["docs"] = {}
        case["hits"] = {}
        for label, query in case["probes"].items():
            hits = [str(x["docid"]) for x in json.loads(env.bm25_search(query, 6))]
            case["hits"][label] = [doc for doc in hits if doc not in base][
                : min(2, case["remaining"] - 1)
            ]
            for doc in case["hits"][label]:
                case["docs"][doc] = json.loads(env.get_document(doc))["text"]
        print(directory.name, case["hits"], flush=True)
        case["support"] = {}
        for label, ids in case["hits"].items():
            item = case["previous"][0]
            role = set(terms(case["field"]))
            value = norm(item["value"])
            name = norm(" ".join(item["names"][:1]))
            coverage = []
            for doc in ids:
                body = case["docs"][doc]
                for pid, r in passages(doc, body).items():
                    words = " " + norm(r["quote"]) + " "
                    if (
                        not name
                        or f" {value} " not in words
                        or f" {name} " not in words
                    ):
                        continue
                    covered = sorted(role.intersection(terms(r["quote"])))
                    coverage.append(
                        {"pid": pid, "words": covered, "preview": r["quote"][:110]}
                    )
            case["support"][label] = sorted(coverage, key=lambda x: -len(x["words"]))[
                :5
            ]
            print(label, case["support"][label][:1], flush=True)
        case.pop("docs")
    save(HERE / "probes.json", jobs)


if __name__ == "__main__":
    gather()
