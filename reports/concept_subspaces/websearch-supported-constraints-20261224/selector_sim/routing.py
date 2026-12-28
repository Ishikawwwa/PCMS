"""Exploratory routing after inspecting the full-path results. Not held out."""
import json
from hashlib import sha256

from decide import DIRECT, READER, HERE, compare, normalize, read, save


def first_board(folder):
    for line in (folder / "timeline.jsonl").read_bytes().splitlines():
        event = json.loads(line)
        if event["title"] == "Candidate ranking":
            return event["data"]
    raise ValueError("Missing first ranking")


def direct_needed(early, require_clue=True, floor=2):
    rows = early["rows"]
    check = compare(rows, early["winner"])
    picked = check["candidates"][early["winner"]]
    if not picked["eligible"] or (require_clue and not picked["count"]):
        return False
    revised = normalize(early["submitted"]) != normalize(early["answer"])
    leaders = [normalize(rows[i]["answer"]) for i in check["leaders"]]
    strong = (revised and picked["count"] >= floor
              and leaders == [normalize(early["submitted"])])
    return not strong


def route(a, b, early, limit, *, cache=False, require_clue=True, floor=2):
    # This gate never sees a direct prediction, a later ranking, or the remaining path length.
    if not direct_needed(early, require_clue, floor):
        return dict(path="continue", answer=b["answer"], steps=len(b["history"]), reused=[])
    prefix = b["history"][:early["step"] - 1]
    count = len(prefix)
    opened = {x["argument"] for x in prefix if x["action"] == "get_document" and not x["error"]}
    reused = []
    for action in a["history"]:
        if action["action"] == "finish":
            assert count < limit
            return dict(path="direct", answer=a["answer"], steps=count + 1, reused=reused)
        if cache and action["action"] == "get_document" and action["argument"] in opened:
            key = action["argument"]
            assert not action["error"] and a["docs"][key] == b["docs"][key]
            reused.append(key)
            continue
        if count + 1 >= limit:
            return dict(path="fallback", answer=early["submitted"], steps=count+1, reused=reused)
        count += 1
    raise ValueError("No direct finish")


def simulate():
    modes = dict(strict={}, cached=dict(cache=True),
                 cached_always_challenge=dict(cache=True, require_clue=False),
                 cached_floor_one=dict(cache=True, floor=1),
                 cached_floor_three=dict(cache=True, floor=3))
    m = read(READER / "manifest.json")
    cases = {}
    for task in m["task_ids"]:
        dst = READER / f"task-{task}"
        src = DIRECT / dst.name
        turn = read(dst / "snapshot.json")["source_turn"]
        a, b = read(src / f"step-{turn}.json"), read(dst / "step-0.json")
        early = first_board(dst)
        w = early["rows"][early["winner"]]
        assert early["submitted"] == w["answer"]
        prefix = b["history"][:early["step"] - 1]
        sources = set(read(dst / "archive.json")["docs"]) | {
            x["argument"] for x in prefix if x["action"] == "get_document" and not x["error"]}
        assert all(pid.split(":")[0] in sources for r in early["rows"] for pid in r["passages"])
        decisions = {k: route(a, b, early, m["max_steps"], **v) for k,v in modes.items()}
        assert all(d["steps"] <= m["max_steps"] for d in decisions.values())
        cases[str(task)] = dict(first_ranking_step=early["step"], first_submission=early["submitted"],
                                provisional=early["answer"], clues=w["supported_conditions"],
                                grounded=w["grounded"], conflicts=w["conflicts"], decisions=decisions)
    return cases


def score_after_write(path):
    from experiments.concept_subspaces import run_websearch as runner
    from experiments.concept_subspaces.websearch_actor import score
    records = read(path)
    scorer = runner.load_source()
    m = read(READER / "manifest.json")
    cohort = runner.cohort(runner.dataset(), m["task_ids"])
    results = {}
    for mode in next(iter(records.values()))["decisions"]:
        status = dict(passed=[], exact=[], steps=0, maximum=0, reused=0)
        for task in cohort:
            t = task["id"]
            decision = records[str(t)]["decisions"][mode]
            test = score(scorer, {"answer":decision["answer"], "history":[], "citations":[]},
                         task["answers"][-1])
            for signal in ("passed", "exact"):
                if test[signal]:
                    status[signal].append(t)
            status["steps"] += decision["steps"]
            status["maximum"] = max(status["maximum"], decision["steps"])
            status["reused"] += len(decision["reused"])
        print(mode, status)
        results[mode] = status
    save(HERE / "routing_scores.json", dict(sha256=sha256(path.read_bytes()).hexdigest(), results=results))


if __name__ == "__main__":
    path = HERE / "routing.json"
    save(path, simulate())
    score_after_write(path)
