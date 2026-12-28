"""Post-selection evidence audit. Passage annotations never enter the retrieval scripts."""

from replay import HERE, TMP, read, save

# Checking the requested relationship rules out unrelated token co-occurrences.
# The annotation inventory covers every 360-character target-bearing new quote.
SUPPORT = {
    "52135:2": "Full name, birth date and explicit birthplace",
    "72814:0": "Full name, birth date and explicit birthplace, noisy year",
    "43063:3": "Restaurant named for the chef, limited identification",
    "43063:11": "Restaurant and 1996 Michelin stars",
    "92612:0": "Chef, restaurant and 1996 Michelin stars",
    "92612:2": "Restaurant, takeover with husband in 1974 and award year",
}
EXCLUDE = {
    "72814:1": "Birth date and nationality, no birthplace",
    "72814:7": "Transfer date and award location",
    "72814:19": "Fixture dates and locations",
}
POLICIES = [
    "lead/2/1",
    "short/2/1",
    "name_only/2/1",
    "current/2/2",
    "prior/1/2",
    "prior/2/2",
    "prior_field/2/2",
    "prior/2/5",
    "mix/2/3",
    "mix/2/5",
    "mix_reverse/2/3",
]


def run():
    report = read(HERE / "coverage.json")
    cases = report["cases"]
    clips = read(TMP / "quotes.json")
    jobs = read(TMP / "replay.json")
    new = {
        pid for k in cases for pid in clips[k] if pid.split(":")[0] in jobs[k]["docs"]
    }
    assert new == set(SUPPORT) | set(EXCLUDE)
    summary = {
        "selection_sha256": report["plan_sha256"],
        "cases": list(cases),
        "prefix_hits": [k for k, r in cases.items() if r["prefix_hits"]],
        "actual_new_hits": [k for k, r in cases.items() if r["logged_new_hits"]],
        "actual_actions": sum(r["logged_actions"] for r in cases.values()),
        "query_count": sum(len(j["hits"]) for j in jobs.values()),
        "source_count": sum(len(j["docs"]) for j in jobs.values()),
        "retained": SUPPORT,
        "excluded": EXCLUDE,
        "comparisons": {},
    }
    for r in cases.values():
        for trial in r["trials"].values():
            actions = trial["actions"]
            opened = [doc for item in actions for doc in item["opened"]]
            assert len(opened) == len(set(opened))
            assert (
                trial["cost"]
                == 1 + r["prefix_actions"] + len(actions) + len(opened)
                <= 30
            )
            for ids in trial["packs"].values():
                assert len(ids) <= 5 and all(pid.split(":")[0] in opened for pid in ids)
    for policy in POLICIES:
        arm = {k: r["trials"][policy] for k, r in cases.items()}
        costs = [row["cost"] for row in arm.values()]
        packed = {}
        for variant in next(iter(arm.values()))["packs"]:
            packed[variant] = {
                k: [p for p in row["packs"][variant] if p in SUPPORT]
                for k, row in arm.items()
                if set(row["packs"][variant]) & SUPPORT.keys()
            }
        paths = {
            k: [
                doc
                for doc in row["target_docs"]
                if any(pid.startswith(doc + ":") for pid in SUPPORT)
            ]
            for k, row in arm.items()
            if row["target_docs"]
        }
        summary["comparisons"][policy] = {
            "total": sum(costs),
            "min": min(costs),
            "max": max(costs),
            "documents": paths,
            "quoted": packed,
        }
        print(policy, sum(costs), paths, packed["headers"])
    save(HERE / "summary.json", summary)


if __name__ == "__main__":
    run()
