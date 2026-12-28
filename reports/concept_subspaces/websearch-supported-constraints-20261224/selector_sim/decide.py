"""Replay both final paths with fixed decision rules. No scorer or reference input."""
import json
import sys
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
sys.dont_write_bytecode = True

from experiments.concept_subspaces.corroborated_answers import normalize
from experiments.concept_subspaces.evidence_challenge import norm
from experiments.concept_subspaces.supported_constraints import compare

READER = ROOT / "runs/concept-subspaces-lab-websearch-20261224-113402-supported-constraints"
DIRECT = ROOT / "runs/concept-subspaces-lab-websearch-20261222-162203-incremental-v2"


def read(path):
    return json.loads(path.read_bytes())


def save(path, values):
    path.write_bytes((json.dumps(values, indent=2, ensure_ascii=False) + "\n").encode())


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def cost(folder, turn):
    usage = [j for j in map(json.loads, (folder / "usage.jsonl").read_bytes().splitlines())
             if j["traveler"] == turn]
    assert usage and all(x["currency"] == "RUB" for x in usage)
    charged = sum(Decimal(str(x["cost_rub"])) for x in usage if x["cost_rub"] is not None)
    return dict(calls=len(usage), known_rub=str(charged),
                missing=sum(x["cost_rub"] is None for x in usage))


def cited(state):
    answer = set(norm(state["answer"]).split())
    text = " ".join(x["quote"] for x in state["citations"])
    return bool(answer and answer <= set(norm(text).split()))


def actions(state):
    history = state["history"]
    assert history[-1]["action"] == "finish" and not history[-1]["error"]
    # Reuse identical valid external requests only. Keep both paths' failed steps and recalls.
    return Counter((x["action"], x["argument"]) for x in history[:-1]
                   if x["action"] in {"search", "get_document"} and not x.get("error"))


def features(a, b, limit):
    board = b["challenge"]
    ranked = board["ranking"]
    given = board["supported_constraints"]
    assert given == compare(ranked, given["initial"])
    w = given["winner"]
    winner = ranked[w]
    assert winner["answer"] == b["answer"]
    direct, reader = normalize(a["answer"]), normalize(b["answer"])
    provisional = board["original"]["argument"]
    assessed = [c for c in given["candidates"] if normalize(c["answer"]) == direct]
    before = max((x["count"] for x in assessed if x["eligible"]), default=0)
    eligible = given["candidates"][w]["eligible"]
    count = given["candidates"][w]["count"]
    keys = [normalize(ranked[i]["answer"]) for i in given["leaders"]]
    leading = reader in keys and eligible and count == max(
        (x["count"] for x in given["candidates"] if x["eligible"]), default=0)
    lengths = len(a["history"]), len(b["history"])
    assert max(lengths) <= limit
    common = actions(a) & actions(b)
    shared = sum(common.values())
    cost_both = sum(lengths) - 1
    return dict(direct=a["answer"], reader=b["answer"], provisional=provisional,
                revised=reader != normalize(provisional), compare_changed=given["changed"],
                agree=direct == reader, board_answers=[x["answer"] for x in ranked],
                direct_on_board=bool(assessed), prior_clues=before, clues=count,
                eligible=eligible, leading=leading, unique=len(keys) == 1, n_leaders=len(keys),
                conflicts=winner["conflicts"], grounded=winner["grounded"],
                clue_keys=winner["supported_conditions"], passages=winner["passages"],
                documents=len({x.split(":")[0] for x in winner["passages"]}),
                field=winner["support"]["value"], direct_cited=cited(a), reader_cited=cited(b),
                saved_origin=winner["origin"], direct_steps=lengths[0], reader_steps=lengths[1],
                paired_steps=cost_both, shared_actions=shared,
                shared_steps=cost_both - shared, action_limit=limit)


def policies(f):
    """The selector sees only the two answers and their saved per-question evidence."""
    def best(floor=2, unique=True):
        return (f["leading"] and (f["unique"] or not unique) and f["clues"] >= floor
                and f["clues"] > f["prior_clues"])

    lead = best()
    revise = lead and f["revised"]
    choices = {
        "direct": False,
        "reader": True,
        "leader": lead,
        "revision": f["revised"],
        "post_compare": f["compare_changed"],
        "revised_leader": revise,
        "revised_one": f["revised"] and best(1),
        "revised_three": f["revised"] and best(3),
        "revised_ties": f["revised"] and best(unique=False),
        "revised_field": revise and f["field"] >= .60,
        "revised_multidoc": revise and f["documents"] >= 2,
        "revised_assessed": revise and f["direct_on_board"],
        "revised_citation_fallback": revise or (not f["direct_cited"] and f["reader_cited"]),
        "strict_direct_first": revise if f["paired_steps"] <= f["action_limit"] else False,
        "strict_reader_first": revise if f["paired_steps"] <= f["action_limit"] else True,
        "share_direct_first": revise if f["shared_steps"] <= f["action_limit"] else False,
        "share_reader_first": revise if f["shared_steps"] <= f["action_limit"] else True,
    }
    for name in choices:
        if name in ("direct", "reader"):
            continue
        if not f["direct"] or not f["reader"] or f["agree"]:
            choices[name] = not f["direct"]
    return {k: "reader" if y else "direct" for k, y in choices.items()}


def simulate():
    m = read(READER / "manifest.json")
    b = read(DIRECT / "manifest.json")
    assert m["status"] == b["status"] == "complete" and m["replay_from"] == DIRECT.name
    assert len(set(m["task_ids"])) == 11 and set(m["task_ids"]) == set(b["task_ids"])
    for key in ["author_commit", "search_env_sha256", "dataset_sha256", "index_sha256",
                "model", "route", "max_steps", "memory_tokens", "temperature", "pcms_read_mode"]:
        assert m[key] == b[key]
    records = {}
    for task in m["task_ids"]:
        direct = DIRECT / f"task-{task}"
        reader = READER / direct.name
        frozen = read(reader / "snapshot.json")
        turn = frozen["source_turn"]
        sensor = direct / f"online-{turn}"
        assert digest(frozen) == m["snapshot_sha256"][str(task)]
        for leaf in ("archive", "indexed-recall"):
            path = leaf + ".json"
            stored = read(reader / path)
            assert stored == read(sensor / path)
            assert digest(stored) == m[leaf.replace("-", "_") + "_sha256"][str(task)]
        a, b_state = read(direct / f"step-{turn}.json"), read(reader / "step-0.json")
        assert a["prior"] == b_state["prior"] == frozen["context"] == stored["context"]
        f = features(a, b_state, m["max_steps"])
        output = policies(f)
        records[str(task)] = dict(turn=turn, evidence=f, selection=output,
                                  direct_cost=cost(direct, turn), reader_cost=cost(reader, 0))
    return dict(direct=DIRECT.name, reader=READER.name, cases=records)


if __name__ == "__main__":
    path = HERE / "decisions.json"
    save(path, simulate())
    print(sha256(path.read_bytes()).hexdigest())
