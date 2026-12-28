"""One replay with a failure-only screen and a conditional retention check."""

import argparse
from hashlib import sha256
from pathlib import Path

from filelock import FileLock

from . import run_matrix as rm
from .lab_trace import read_json
from .websearch_online import seal
from .websearch_replay import snapshot_hash

PROTOCOL = "independent-entity-discovery-v1"
CORROBORATED = "two-source-independent-answers-v1"
PAIR_SEARCH = "constraint-pair-search-v1"
SUPPORTED = "supported-constraints-v1"
SUPPORTED_HYPOTHESIS = (
    "The last pair-search replay scored one of seven. Two correct proposals "
    "matched more constraints than the submitted answer but failed the value "
    "cutoff and lacked a second qualifying document. Keep generation and "
    "retrieval fixed. After the last review, accept a unique cited alternative "
    "with no conflict and at least two distinct supported constraints if it "
    "strictly exceeds the submitted answer's count. Keep ties."
)
SUPPORTED_EXPECTED = (
    "Recover at least three of the seven frozen v2 misses including both "
    "previous two-source successes. Only then replay the original four passes "
    "in this run. Require all four retained for the combined goal. Look for "
    "an incorrect decision corrected by the final constraint comparison and "
    "record any lost correct answers. Use no additional model calls for this "
    "comparison. Report actions, costs and unpriced retries. No fresh sessions."
)
PAIR_HYPOTHESIS = (
    "The two-source reader found two answers. No ranked proposal passed on the "
    "other five. Searches anchored on a guess may exclude a better candidate. "
    "After a weak decision, search pairs of original constraints without the "
    "guessed subject. Keep the existing proposal reader and checks."
)
PAIR_EXPECTED = (
    "Score all seven v2 misses. Recover at least three, including every success "
    "of the previous two-source screen. Only then check the four original v2 "
    "passes in this run. Look for a new correct proposal from a pair search "
    "that replaced an incorrect first decision. Require all four original passes "
    "for the combined goal. Record costs, retries and actions. No fresh sessions."
)
CORROBORATION_HYPOTHESIS = (
    "The last reader missed all seven finals. Only one ranked proposal passed. "
    "Restore the earlier reader that followed local Jev leads and generated blind "
    "answers. Its global value cutoff rejected two strongly corroborated candidates. "
    "Reconsider a uniquely better grounded proposal when at least two clues and "
    "two distinct source passages from different documents agree."
)
CORROBORATION_EXPECTED = (
    "Score all seven frozen v2 misses exactly once. Require three recoveries to "
    "unlock the four prior passes. For a mechanism win, log two correct replacements "
    "with distinct source pairs and strictly stronger identity support, without "
    "displacing a passing original decision. Check all four retained for 7/11. "
    "Report unknown charges separately. No fresh sessions."
)
MINIMUM = 3
HYPOTHESIS = (
    "In the last frozen replay six of seven misses had no accepted answer in the "
    "final candidate list. A single early guess shaped later searches. Build "
    "separate entity lists from individual clues, then ground diverse candidates "
    "in opened sources before the actor proposes a winner."
)
EXPECTED = (
    "Score all seven previous misses once. Unlock the other four finals only "
    "after the released evaluator verifies at least three recoveries. Require "
    "all four retained and at least 7/11 for the combined accuracy target. "
    "Trace each independent query to a clue, names to raw observations, then "
    "passage IDs to the board and final proposals. Look for an accepted candidate "
    "on at least three misses. Report costs and unpriced requests separately. "
    "Frozen development finals only. No fresh runs."
)


def partition(ids, previous):
    rm.gate(previous, [], ids)
    retained = [i for i in ids if i in previous]
    missed = [i for i in ids if i not in previous]
    if len(missed) != 7 or len(retained) != 4:
        raise ValueError("Invalid matched split")
    return missed, retained


def recovery_gate(ids, verified, reported, required=()):
    if (
        len(ids) != 7
        or len(set(ids)) != 7
        or set(verified) != set(ids)
        or len(reported) != len(ids)
        or set(ids) != {item["id"] for item in reported}
    ):
        raise ValueError("All seven distinct recovery scores are required")
    for item in reported:
        actual = verified[item["id"]]
        if (
            not actual
            or item["scores"] != [actual["passed"]]
            or item["strict"] != [actual["exact"]]
        ):
            raise ValueError("Unverified recovery score")
    if not set(required) <= set(ids) or len(set(required)) != len(required):
        raise ValueError("Invalid required recoveries")
    gained = [i for i in ids if verified[i]["passed"]]
    return {
        "screen": ids,
        "recovered": gained,
        "minimum": MINIMUM,
        "check_retention": len(gained) >= MINIMUM and set(required) <= set(gained),
        **({"required_recoveries": list(required)} if required else {}),
    }


class Screen(rm.Trial):
    def __init__(self, source, *, corroborated=False, pair_control=None, supported=False):
        if supported and pair_control is None:
            raise ValueError("Supported constraints require the two-source control")
        self.supported = supported
        self.pair_control = pair_control
        self.required = []
        self.corroborated = corroborated or pair_control is not None
        super().__init__(source, independent=True, adaptive=not self.corroborated)

    def control_wins(self, missed):
        """Only the evaluation harness sees prior scores. Recheck them on resume."""
        control = self.pair_control
        m = read_json(control / "manifest.json")
        if (
            m.get("actor_protocol") != CORROBORATED
            or m.get("replay_from") != self.source.name
            or m.get("task_ids") != missed
            or m.get("retention_unlocked")
        ):
            raise ValueError("Expected the matched two-source recovery screen")
        base = read_json(self.source / "manifest.json")
        rm.check_match(
            base,
            {**m, "task_ids": base["task_ids"], "total_tasks": base["total_tasks"]},
        )
        rows, hashes = rm.freeze(self.source, control, self.misses, write=False)
        if any(m[k] != v for k, v in hashes.items()):
            raise ValueError("Different two-source inputs")
        wins, exact = rm.rescore(control, rows, rm.runner.load_source())
        receipt = read_json(control / "entity-screen.json")
        if (
            not wins
            or wins != receipt["recovered"]
            or exact != receipt["exact"]
            or receipt["inputs_sha256"] != snapshot_hash(hashes)
            or receipt["source_sha256"] != snapshot_hash(m["source_sha256"])
        ):
            raise ValueError("Unverified two-source control")
        return wins

    def verify_screen(self, out, scorer, reported):
        inputs, hashes = rm.freeze(self.source, out, self.misses, write=False)
        verified = {
            row["id"]: rm.final_record(out, row["id"], row, scorer) for row in inputs
        }
        gate = recovery_gate(
            [r["id"] for r in inputs], verified, reported, self.required
        )
        gate.update(inputs_sha256=snapshot_hash(hashes), source_sha256=self.identity)
        return gate

    def select_rows(self, out, rows, manifest, previous):
        self.all_rows = rows
        missed, retained = partition(manifest["task_ids"], previous)
        self.misses = [r for r in rows if r["id"] in missed]
        self.retention = [r for r in rows if r["id"] in retained]
        manifest.update(
            screen_ids=missed, retention_ids=retained, recovery_minimum=MINIMUM
        )
        extra = (
            ("corroborated_answers.py", "websearch_corroborated.py")
            if self.corroborated
            else (
                "independent_entities.py",
                "websearch_independent_entities.py",
            )
        )
        if self.pair_control is not None:
            self.required = self.control_wins(missed)
            manifest.update(
                pair_control=self.pair_control.name, required_recoveries=self.required
            )
            extra += ("constraint_pairs.py", "websearch_constraint_pairs.py")
            if self.supported:
                extra += ("supported_constraints.py", "websearch_supported_constraints.py")
        for name in (*extra, "run_entity_screen.py"):
            manifest["source_sha256"][name] = sha256(
                Path(__file__).with_name(name).read_bytes()
            ).hexdigest()
        self.identity = snapshot_hash(manifest["source_sha256"])
        old = read_json(out / "manifest.json", {})
        if old.get("retention_unlocked"):
            # Resume the same phase only after independent verification. Never
            # grant retention on the basis of a flag or progress counter alone.
            report = read_json(out / "progress.json")
            scored = [x for x in report["taskRows"] if x["id"] in missed]
            receipt = self.verify_screen(out, rm.runner.load_source(), scored)
            if not receipt["check_retention"] or receipt != read_json(
                out / "recovery-gate.json"
            ):
                raise ValueError("Missing or invalid retention authorization")
            manifest["retention_unlocked"] = True
            return rows
        manifest.update(
            total_tasks=len(missed), task_ids=missed, retention_unlocked=False
        )
        return self.misses

    def register(self, out, rows, manifest):
        frozen = super().register(out, rows, manifest)
        if self.corroborated:
            manifest.update(
                case="Progressive Web Search · Two-source comparison",
                actor_protocol=CORROBORATED,
                corroborated_answers=True,
                hypothesis=CORROBORATION_HYPOTHESIS,
                expected_results=CORROBORATION_EXPECTED,
                verifier="Independent Jev judgments followed by a two-document evidence check",
                replay_limit_rub=rm.REPLAY_LIMIT,
            )
            if self.pair_control is not None:
                manifest.update(
                    case="Progressive Web Search · Constraint pairs",
                    actor_protocol=PAIR_SEARCH,
                    constraint_pairs=True,
                    hypothesis=PAIR_HYPOTHESIS,
                    expected_results=PAIR_EXPECTED,
                    final_recall="Two-source comparison, then request-only pair searches on weak answers",
                )
                if self.supported:
                    manifest.update(
                        case="Progressive Web Search · Supported constraints",
                        actor_protocol=SUPPORTED,
                        supported_constraints=True,
                        hypothesis=SUPPORTED_HYPOTHESIS,
                        expected_results=SUPPORTED_EXPECTED,
                        final_recall="Constraint pairs, then a single comparison of supported conditions",
                        verifier="Unique grounded answer with strictly more supported constraints, minimum two, no conflicts",
                    )
            return frozen
        manifest.update(
            case="Progressive Web Search · Independent entity discovery",
            actor_protocol=PROTOCOL,
            independent_entities=True,
            hypothesis=HYPOTHESIS,
            expected_results=EXPECTED,
            final_recall="Frozen v2 read, then individual clue searches before the first actor decision",
        )
        return frozen

    def followup(self, out, manifest, scorer, report):
        if manifest["retention_unlocked"]:
            return []
        gate = self.verify_screen(out, scorer, report["taskRows"])
        seal(out / "recovery-gate.json", gate)
        if not gate["check_retention"]:
            return []
        if any(
            (out / f"task-{r['id']}" / "results.json").exists() for r in self.retention
        ):
            raise ValueError("Unexpected pre-existing retention result")
        more, hashes = rm.freeze(self.source, out, self.retention, write=True)
        for key, values in hashes.items():
            manifest[key].update(values)
        manifest.update(
            retention_unlocked=True,
            task_ids=[r["id"] for r in self.all_rows],
            total_tasks=len(self.all_rows),
            total_questions=len(self.all_rows),
        )
        return more

    def verify(self, out, manifest):
        rows = self.all_rows if manifest["retention_unlocked"] else self.misses
        frozen, hashes = rm.freeze(self.source, out, rows, write=False)
        if (
            any(manifest[k] != v for k, v in hashes.items())
            or snapshot_hash(manifest["source_sha256"]) != self.identity
        ):
            raise ValueError("Changed independent discovery screen")
        scorer = rm.runner.load_source()
        passed, exact = rm.rescore(out, frozen, scorer)
        recovery = read_json(out / "recovery-gate.json")
        summary = read_json(out / "search-summary.json")
        reported = [x for x in summary["taskRows"] if x["id"] in manifest["screen_ids"]]
        if (
            self.verify_screen(out, scorer, reported) != recovery
            or recovery["check_retention"] != manifest["retention_unlocked"]
        ):
            raise ValueError("Inconsistent recovery gate")
        retained = (
            [i for i in manifest["retention_ids"] if i in passed]
            if manifest["retention_unlocked"]
            else None
        )
        result = {
            **recovery,
            "passed": passed,
            "exact": exact,
            "retained": retained,
            "accuracy_target": len(passed) >= 7
            and retained == manifest["retention_ids"],
            "qualified": False,
        }
        rm.check_replay_cost(out, result)
        seal(out / "entity-screen.json", result)
        print("Verified independent screen", result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lab-control", type=Path, required=True)
    parser.add_argument("--matrix-from", required=True)
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--corroborated-answers", action="store_true")
    choices.add_argument("--constraint-pairs-from")
    parser.add_argument("--supported-constraints", action="store_true")
    args = parser.parse_args()
    if args.supported_constraints and not args.constraint_pairs_from:
        parser.error("--supported-constraints requires --constraint-pairs-from")
    out = args.out.resolve()
    source = rm.validate_folder(out.parent, args.matrix_from)
    if out == source:
        raise ValueError("Use a new run folder")
    original = read_json(source / "manifest.json")
    control = (
        rm.validate_folder(out.parent, args.constraint_pairs_from)
        if args.constraint_pairs_from
        else None
    )
    screen = Screen(
        source, corroborated=args.corroborated_answers, pair_control=control,
        supported=args.supported_constraints,
    )
    with FileLock(str(out / ".worker.lock"), timeout=0):
        rm.runner.run(
            out,
            args.lab_control,
            original["workers"],
            task_ids=original["task_ids"],
            candidate_check=True,
            persistent_subspaces=True,
            matrix_trial=screen,
        )
        manifest = read_json(out / "manifest.json")
        if manifest["status"] == "complete":
            screen.verify(out, manifest)


if __name__ == "__main__":
    main()
