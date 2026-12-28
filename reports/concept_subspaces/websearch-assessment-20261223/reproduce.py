"""Reproduce the offline analysis from project root. Add --rebuild-index-probes to repeat Lucene queries."""

import argparse
import subprocess
import sys

from inputs import CACHE, HERE, ROOT, queries, read
from neighborhood import prepare
from probe import probe_bank
from rank import run as rank


def run(name):
    subprocess.run(
        [sys.executable, "-X", "utf8", str(HERE / name)], cwd=ROOT, check=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-index-probes", action="store_true")
    options = parser.parse_args()
    rank()
    if options.rebuild_index_probes or not (CACHE / "probe.json").exists():
        run("probe.py")
    if options.rebuild_index_probes or not (CACHE / "links.json").exists():
        run("neighborhood.py")
    # Never reuse probes after a change to the query generator.
    bank, _ = probe_bank(queries())
    saved = read(CACHE / "probe.json")
    for i, record in bank.items():
        assert all(saved["banks"][str(i)][k] == v for k, v in record.items())
    old = read(CACHE / "local.json")
    new = prepare()
    assert {str(i): row["pivots"] for i, row in new.items()} == {
        i: row["pivots"] for i, row in old.items()
    }
    for name in (
        "decisions",
        "spans",
        "pairs",
        "evidence",
        "challenge",
        "stress",
        "verify",
    ):
        run(name + ".py")
    print("Offline analysis checks passed.")


if __name__ == "__main__":
    main()
