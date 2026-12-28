"""One matched finals replay. No screening, follow-up, or fresh-session path."""

import argparse
from hashlib import sha256
from pathlib import Path

from filelock import FileLock

from . import run_matrix as rm
from .lab_trace import read_json
from .run_entity_screen import SUPPORTED
from .websearch_actor import MAX_STEPS, score, validate
from .websearch_online import seal
from .websearch_replay import snapshot_hash

PROTOCOL = "linked-fields-v1"
HYPOTHESIS = (
    "Supported constraints scored 5/11. Ranking could not rescue values missing from "
    "the candidate list. A prior cited proposal linked to new evidence or a unique "
    "quotation adjacent to the requested field can supply the missing value at submission."
)
EXPECTED = (
    "At least 7/11 released passes, retaining all five supported-constraints passes. "
    "For mechanism evidence, look for a miss turning into a pass under each rule "
    "relative to that trajectory's own pre-check answer. Require verbatim sources, "
    "one submission and at most 30 total actions per question. Report exact scores, "
    "time, charges and unpriced requests. Repeated development cases only."
)


def comparison(cohort, required, passed):
    if (
        len(cohort) != 11
        or len(set(cohort)) != 11
        or len(required) != 5
        or len(set(required)) != 5
        or not (set(required) | set(passed)) <= set(cohort)
        or len(passed) != len(set(passed))
    ):
        raise ValueError("Invalid matched cohort or retention control")
    lost = [i for i in required if i not in passed]
    return {
        "passed": passed,
        "required": required,
        "retained": [i for i in required if i in passed],
        "lost": lost,
        "gained": [i for i in passed if i not in required],
        "accuracy_target": len(passed) >= 7 and not lost,
        "qualified": False,
    }


class LinkedTrial(rm.Trial):
    def __init__(self, source, control):
        super().__init__(source, independent=True)
        self.control = control

    def select_rows(self, out, rows, manifest, previous):
        # The control only supplies the retention IDs to the evaluator and UI.
        # All actor inputs are made independently from the original v2 journal.
        self.rows = rows
        control = read_json(self.control / "manifest.json")
        if (
            control.get("actor_protocol") != SUPPORTED
            or control.get("replay_from") != self.source.name
            or not control.get("supported_constraints")
            or MAX_STEPS != 30
        ):
            raise ValueError("Expected matched supported-constraints control")
        rm.check_match(read_json(self.source / "manifest.json"), control)
        frozen, hashes = rm.freeze(self.source, self.control, rows, write=False)
        wins, exact = rm.rescore(self.control, frozen, rm.runner.load_source())
        receipt = read_json(self.control / "entity-screen.json")
        if (
            any(control[k] != v for k, v in hashes.items())
            or receipt["passed"] != wins
            or receipt["exact"] != exact
            or receipt["source_sha256"] != snapshot_hash(control["source_sha256"])
        ):
            raise ValueError("Invalid control inputs or scores")
        comparison(manifest["task_ids"], wins, [])
        self.required = wins
        manifest.update(
            retain_passes=wins, retention_control=self.control.name, target_passes=7
        )
        return rows

    def register(self, out, rows, manifest):
        frozen = super().register(out, rows, manifest)
        for file in (
            "corroborated_answers",
            "websearch_corroborated",
            "constraint_pairs",
            "websearch_constraint_pairs",
            "supported_constraints",
            "websearch_supported_constraints",
            "run_entity_screen",
            "linked_fields",
            "websearch_linked_fields",
            "run_linked_fields",
        ):
            path = Path(__file__).with_name(file + ".py")
            manifest["source_sha256"][path.name] = sha256(path.read_bytes()).hexdigest()
        self.identity = snapshot_hash(manifest["source_sha256"])
        manifest.update(
            actor_protocol=PROTOCOL,
            case="Progressive Web Search · Linked fields · Frozen v2 finals",
            hypothesis=HYPOTHESIS,
            expected_results=EXPECTED,
            corroborated_answers=True,
            constraint_pairs=True,
            supported_constraints=True,
            linked_fields=True,
            final_recall="Supported constraints followed by a cited prior lookup and quoted field extraction",
            verifier="New co-occurrence with a source term, else one distinct field-adjacent quote",
        )
        return frozen

    def verify(self, out, manifest):
        frozen, hashes = rm.freeze(self.source, out, self.rows, write=False)
        if (
            any(manifest[k] != v for k, v in hashes.items())
            or snapshot_hash(manifest["source_sha256"]) != self.identity
            or manifest["retain_passes"] != self.required
        ):
            raise ValueError("Changed inputs or reader")
        scorer = rm.runner.load_source()
        passed, exact = rm.rescore(out, frozen, scorer)
        receipt = comparison(manifest["task_ids"], self.required, passed)
        details = []
        for row in frozen:
            state = read_json(out / f"task-{row['id']}" / "step-0.json")
            history = state["history"]
            plan = state.get("linked_fields", {})
            d = plan.get("decision")
            if (
                len(history) > MAX_STEPS
                or state["pending"]
                or not d
                or not plan["done"]
                or history[-1]["action"] != "finish"
                or not state["answer"]
                or d["after"] != state["answer"]
                or d["before"] != plan["initial"]["argument"]
                or d["extra_actions"] != len(history) - plan["start"]
                or validate(
                    {
                        "action": "finish",
                        "argument": state["answer"],
                        "citations": state["citations"],
                    },
                    state,
                )
            ):
                raise ValueError("Unverified final decision")
            before = score(scorer, {**state, "answer": d["before"]}, row["answers"][-1])
            details.append(
                {
                    "id": row["id"],
                    "before_passed": before["passed"],
                    "after_passed": row["id"] in passed,
                    "actions": len(history),
                    **d,
                }
            )
        receipt.update(
            exact=exact,
            decisions=details,
            inputs_sha256=snapshot_hash(hashes),
            source_sha256=self.identity,
        )
        rm.check_replay_cost(out, receipt)
        seal(out / "linked-fields.json", receipt)
        print(
            "Verified linked field finals",
            passed,
            "retained",
            receipt["retained"],
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lab-control", type=Path, required=True)
    parser.add_argument("--matrix-from", required=True)
    parser.add_argument("--linked-fields-from", required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    source = rm.validate_folder(out.parent, args.matrix_from)
    control = rm.validate_folder(out.parent, args.linked_fields_from)
    if len({out, source, control}) != 3:
        raise ValueError("Use a separate trial folder")
    trial = LinkedTrial(source, control)
    original = read_json(source / "manifest.json")
    with FileLock(str(out / ".worker.lock"), timeout=0):
        rm.runner.run(
            out,
            args.lab_control,
            original["workers"],
            task_ids=original["task_ids"],
            candidate_check=True,
            persistent_subspaces=True,
            matrix_trial=trial,
        )
        manifest = read_json(out / "manifest.json")
        if manifest["status"] == "complete":
            trial.verify(out, manifest)


if __name__ == "__main__":
    main()
