"""Run a registered matched-final screen and gate a separate fresh trial."""

import argparse
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from filelock import FileLock

from . import run_websearch as runner
from .compare_websearch import final_record
from .lab_trace import read_json
from .websearch_history import build_history
from .websearch_incremental import PROTOCOL as V2
from .websearch_online import seal
from .websearch_replay import records, snapshot_hash, verify_prior

PROTOCOL = "candidate-evidence-matrix-v1"
ADAPTIVE = "adaptive-intersections-v1"
REPLAY_LIMIT = 200
ADAPTIVE_HYPOTHESIS = (
    "The last replay missed every final whose selected subject had support for "
    "at most one identifying condition. Fixed searches missed useful leads and "
    "local comparisons lost single values or attached them to the wrong entity. "
    "A chooses a new search after each evidence update. B works back from the "
    "requested field through source-linked owners. C separately verifies distinct "
    "readings, including a single new value, before comparing candidates."
)
ADAPTIVE_EXPECTED = (
    "Require all 11 frozen finals, at least 7 released passes, every incremental v2 "
    "pass and a confirmed screen cost below 200 RUB before fresh sessions. "
    "Check for at most three finals with fewer than two supported clues (seven before), "
    "two recovered answers with linked owner evidence and at least one recovered "
    "alternative. Inspect the missing clue, source path, independent readings and "
    "winner per round. Record strict scores, unknown charges and time separately. "
    "One trajectory per question. Repeatedly inspected development cohort."
)
ROLES = "competing-source-roles-v1"
ROLES_HYPOTHESIS = (
    "The discovery trial scored 5/11. One missed answer was in a passage read twice, "
    "but the reader committed to a neighboring value with a different role. Preserve "
    "multiple literal values and their roles from each eligible passage. An independent "
    "read must reject the earlier role and verify the alternative against that source "
    "without weakening identity support. Retain the prior discovery procedure."
)
ROLES_EXPECTED = (
    "At least 7/11 released final passes and retention of every incremental v2 pass "
    "are both mandatory before a fresh run. Expect at least one same-passage role "
    "correction from an otherwise wrong decision to a correct final without losing "
    "a correct decision. Inspect labeled spans, blind contrasts, Jev and citation "
    "checks, exact scores, model charges, unpriced attempts and wall time. One "
    "trajectory per question. No final predictions imported. Development only."
)
DISCOVERY = "evidence-entity-discovery-v1"
DISCOVERY_HYPOTHESIS = (
    "The previous replay never proposed the right answer on five questions. "
    "All five skipped exploration because they cited multiple documents. "
    "Two more had correct proposals rejected by the joint value cutoff. "
    "H4 uses weak or conflicting identity coverage to trigger independent "
    "searches combining pairs of original clues (H2). H1 intersects separately "
    "retrieved, source-linked subjects before reading the requested value. "
    "Check the local value independently from the subject's identity."
)
DISCOVERY_EXPECTED = (
    "Require at least 7/11 released final passes and all four incremental v2 passes "
    "for fresh sessions. Inspect at least two newly correct proposals on previously "
    "uncovered questions, a new entity from a clue pair, and at least one recovered "
    "answer selected after independent value verification. Check the H4 decision "
    "against the saved coverage, entity links, source IDs, 30-action limit, "
    "official and exact results, charges, unpriced attempts and wall time. "
    "Development only. No scored retries."
)
INDEPENDENT = "independent-subspace-answers-v1"
INDEPENDENT_HYPOTHESIS = (
    "All three mixed evidence reviews kept the provisional answer without giving "
    "reasons. The requested value could also be buried by whole-request ranking. "
    "Preserve the provisional answer and local lead searches (A, B). Use separate "
    "Qwen calls for candidate subspaces (D), Jev retrieval by requested attribute "
    "across all opened evidence (E), then score each proposal on the same original "
    "conditions with Jev before deciding (F). Disable the quoted-name trigger."
)
INDEPENDENT_EXPECTED = (
    "Score all 11 frozen finals. Require >=7 official passes and retention of all "
    "four incremental v2 passes for fresh sessions. Inspect two recoveries from "
    "independent answers and one from a field-ranked historical passage. Verify "
    "source coverage, blind prompts, scores for every candidate including the "
    "provisional answer, and cited winning evidence. Report exact matches, charges, "
    "unpriced attempts and wall time. Development only. No scored retries."
)
CHALLENGE = "provisional-evidence-challenge-v1"
CHALLENGE_HYPOTHESIS = (
    "A + B lost an initially correct submission on missing evidence and repeatedly "
    "reviewed the same subjects. Keep the first answer provisional, challenge single-source "
    "answers with local Jev winners from prior searches, and verify the requested role "
    "against exact competing spans. Unknown evidence alone cannot replace a submission."
)
CHALLENGE_EXPECTED = (
    "Require all 11 frozen finals, at least 7 official passes and retention of every "
    "one of the four incremental v2 passes. Check the first proposal, local lead IDs, "
    "newly opened support, role decisions and Jev checks in the trace. Look for two "
    "new subjects and one role correction on recovered finals. Report strict agreement, "
    "time, charges and unpriced requests separately. No selective retries. Development only."
)
HYPOTHESIS = (
    "A + B. In v2 all seven missed finals were marked supported. Preserve competing "
    "subjects, including leads, then check identifying requirements and the proposed "
    "value against opened sources with independent Qwen and Jev judgments. Look for "
    "a recovered final where a different candidate is inspected after a gap or conflict."
)
EXPECTED = (
    "All 11 official final scores are required. At least 7 must pass and every one "
    "of the 4 v2 passes must be retained. No selective retries. Report strict matches, "
    "review redirects, time, known cost and unknown charges separately. Development only."
)
MATCH = (
    "model",
    "route",
    "embedding_model",
    "jev_model",
    "temperature",
    "seed",
    "memory_tokens",
    "pcms_read_mode",
    "max_steps",
    "actor_output_limit",
    "actor_thinking",
    "search",
    "dataset_sha256",
    "search_env_sha256",
    "index_sha256",
    "author_commit",
    "task_ids",
    "total_tasks",
    "candidate_check",
    "workers",
    "judge_retries",
)
FILES = (
    "candidate_matrix",
    "websearch_matrix",
    "websearch_review",
    "compare_websearch",
    "run_matrix",
)


def gate(previous, hits, cohort):
    previous, hits, cohort = map(set, (previous, hits, cohort))
    if len(cohort) != 11 or len(previous) != 4 or not (previous | hits) <= cohort:
        raise ValueError("Unexpected baseline or trial cohort")
    return {
        "correct": len(hits),
        "minimum": 7,
        "retained": sorted(hits & previous),
        "gained": sorted(hits - previous),
        "lost": sorted(previous - hits),
        "qualified": len(hits) >= 7 and previous <= hits,
    }


def check_match(reference, manifest):
    for k in MATCH:
        if manifest[k] != reference[k]:
            raise ValueError(f"Different trial setting: {k}")


def check_replay_cost(folder, report):
    """Reconcile charges including preflight. Unknown prices cannot certify a cap."""
    summary = read_json(folder / "search-summary.json")
    total, count, unknown = Decimal(0), 0, 0
    for path in folder.glob("*/usage.jsonl"):
        for row in records(path):
            price = row["cost_rub"]
            if price is not None:
                charge = Decimal(str(price))
                if not charge.is_finite() or charge < 0:
                    raise ValueError("Invalid request price")
                total += charge
            count += 1
            unknown += int(price is None)
    if (
        not count
        or count != summary["requests"]
        or unknown != summary["unpriced"]
        or not total.is_finite()
        or total < 0
        or abs(total - Decimal(str(summary["known_rub"]))) > Decimal("0.000001")
    ):
        raise ValueError("Incomplete or inconsistent replay charges")
    report.update(
        known_rub=float(total),
        unpriced=unknown,
        limit_rub=REPLAY_LIMIT,
        within_cost=not unknown and total < REPLAY_LIMIT,
    )
    report["qualified"] = report["qualified"] and report["within_cost"]


def validate_folder(root, name):
    if (
        not name
        or Path(name).name != name
        or not name.startswith("concept-subspaces-lab-websearch-")
    ):
        raise ValueError("Invalid trial ID")
    path = (root / name).resolve()
    if path.parent != root.resolve():
        raise ValueError("Run must be in the lab")
    return path


def freeze(source, out, rows, *, write):
    frozen, hashes = [], {}
    for row in rows:
        turn = len(row["questions"]) - 1
        src = source / f"task-{row['id']}"
        dest = out / src.name
        folder = src / f"online-{turn}"
        archive = read_json(folder / "archive.json")
        recall = read_json(folder / "indexed-recall.json")
        events = {}
        for item in records(src / "actions.jsonl"):
            event = item["data"]
            if event["turn"] < turn:
                events[event["turn"], event["step"]] = event
        if archive != build_history(src, turn, events) or archive["turns"] != turn:
            raise ValueError("Pre-final observations disagree with v2 journal")
        query = row["questions"][-1]
        snapshot = {"query": query, "context": recall["context"], "source_turn": turn}
        if read_json(src / f"step-{turn}.json")["prior"] != snapshot["context"]:
            raise ValueError(
                "Original v2 starting prompt does not match the recorded read"
            )
        if set(recall["discovery"]) != {
            k for k, v in archive["entries"].items() if v["kind"] == "source"
        }:
            raise ValueError("Incomplete discovery scan")
        if write:
            dest.mkdir(exist_ok=True)
        for file, value in [
            ("snapshot", snapshot),
            ("archive", archive),
            ("indexed-recall", recall),
        ]:
            if write:
                seal(dest / (file + ".json"), value)
            if read_json(dest / (file + ".json")) != value:
                raise ValueError("Frozen memory changed")
            hashes.setdefault(file.replace("-", "_") + "_sha256", {})[
                str(row["id"])
            ] = snapshot_hash(value)
        verify_prior(dest, snapshot)
        frozen.append(
            {
                "id": row["id"],
                "snapshot": snapshot,
                "questions": [query],
                "answers": [row["answers"][-1]],
            }
        )
    return frozen, hashes


def rescore(path, rows, scorer):
    manifest = read_json(path / "manifest.json")
    if manifest["status"] != "complete" or manifest["task_ids"] != [
        r["id"] for r in rows
    ]:
        raise ValueError("The complete matched cohort is required")
    report = read_json(path / "search-summary.json")
    if (
        report["tasks"] != len(rows)
        or report["blocked"]
        or len(report["taskRows"]) != len(rows)
        or report["questions"] != sum(len(r["questions"]) for r in rows)
    ):
        raise ValueError("Missing or blocked tasks")
    by_id = {x["id"]: x for x in report["taskRows"]}
    passed, exact = [], []
    for row in rows:
        i = row["id"]
        score = final_record(path, i, row, scorer)
        if (
            not score
            or score["passed"] != by_id[i]["scores"][-1]
            or score["exact"] != by_id[i]["strict"][-1]
        ):
            raise ValueError("Saved final result disagrees with the released evaluator")
        if score["passed"]:
            passed.append(i)
        if score["exact"]:
            exact.append(i)
    if report["success"] != len(passed) or report["strict"] != len(exact):
        raise ValueError("Mismatched final totals")
    return passed, exact


def audit(
    source,
    screen,
    rows,
    scorer,
    hashes,
    *,
    challenge=False,
    independent=False,
    discovery=False,
    roles=False,
    adaptive=False,
):
    original = read_json(source / "manifest.json")
    trial = read_json(screen / "manifest.json")
    check_match(original, trial)
    discovery = discovery or roles or adaptive
    independent = independent or discovery
    protocol = (
        ADAPTIVE
        if adaptive
        else ROLES
        if roles
        else DISCOVERY
        if discovery
        else INDEPENDENT
        if independent
        else CHALLENGE
        if challenge
        else PROTOCOL
    )
    if (
        original["actor_protocol"] != V2
        or trial["actor_protocol"] != protocol
        or trial.get("role_interpretations", False) != roles
        or trial.get("adaptive_intersections", False) != adaptive
        or trial.get("entity_discovery", False) != discovery
        or trial.get("independent_answers", False) != independent
        or trial.get("evidence_challenge", False) != (challenge or independent)
        or trial["replay_from"] != source.name
        or trial["source_sha256"] != hashes
        or trial["total_questions"] != len(rows)
    ):
        raise ValueError("Wrong screen provenance")
    frozen, inputs = freeze(source, screen, rows, write=False)
    if any(trial[k] != v for k, v in inputs.items()):
        raise ValueError("Changed screen inputs")
    previous, _ = rescore(source, rows, scorer)
    passed, exact = rescore(screen, frozen, scorer)
    report = dict(
        **gate(previous, passed, original["task_ids"]),
        passed=passed,
        exact=exact,
        baseline=source.name,
        run=screen.name,
        baseline_passes=previous,
        source_sha256=hashes,
        inputs_sha256=snapshot_hash(inputs),
    )
    if adaptive:
        check_replay_cost(screen, report)
    return report


class Trial:
    def select_rows(self, out, rows, manifest, previous):
        return rows

    def __init__(
        self,
        source,
        screen=None,
        *,
        challenge=False,
        independent=False,
        discovery=False,
        roles=False,
        adaptive=False,
    ):
        if roles and adaptive:
            raise ValueError("Choose one interpretation strategy")
        self.source, self.screen = source, screen
        self.adaptive = adaptive
        self.roles = roles
        self.discovery = discovery or roles or adaptive
        self.independent = independent or self.discovery
        self.challenge = challenge or self.independent

    def register(self, out, rows, manifest):
        original = read_json(self.source / "manifest.json")
        if original["actor_protocol"] != V2 or original["status"] != "complete":
            raise ValueError("Expected complete incremental v2")
        check_match(original, manifest)
        extra = ("evidence_challenge", "websearch_challenge") if self.challenge else ()
        if self.independent:
            extra += (
                "independent_answers",
                "websearch_independent",
                "websearch_candidates",
            )
        if self.discovery:
            extra += ("entity_discovery", "websearch_discovery")
        if self.roles:
            extra += ("role_interpretations", "websearch_roles")
        if self.adaptive:
            extra += ("adaptive_intersections", "websearch_adaptive")
        for name in FILES + extra:
            path = Path(__file__).with_name(name + ".py")
            manifest["source_sha256"][path.name] = sha256(path.read_bytes()).hexdigest()
        manifest.update(
            actor_protocol=PROTOCOL,
            matrix=True,
            matrix_baseline=self.source.name,
            hypothesis=HYPOTHESIS,
            expected_results=EXPECTED,
            final_recall="v2 semantic recall with candidate comparisons and source checks",
        )
        label = "A + B"
        if self.challenge:
            label = "Evidence challenge"
            manifest.update(
                actor_protocol=CHALLENGE,
                evidence_challenge=True,
                hypothesis=CHALLENGE_HYPOTHESIS,
                expected_results=CHALLENGE_EXPECTED,
                final_recall="v2 read, provisional answer, local alternatives and role verification",
            )
        if self.independent:
            label = "Independent answers · D + E + F"
            manifest.update(
                actor_protocol=INDEPENDENT,
                independent_answers=True,
                quoted_role_check=False,
                hypothesis=INDEPENDENT_HYPOTHESIS,
                expected_results=INDEPENDENT_EXPECTED,
                final_recall="v2 read, provisional answer, local leads, independent field scan and blind subspace answers",
                transport_reuse="Idle HTTPS sockets only within this run. No shared task data.",
            )
        if self.discovery:
            label = "Entity discovery · H1 + H2 + H4"
            manifest.update(
                actor_protocol=DISCOVERY,
                entity_discovery=True,
                hypothesis=DISCOVERY_HYPOTHESIS,
                expected_results=DISCOVERY_EXPECTED,
                final_recall="v2 read, evidence coverage, request-only clue pairs, entity intersections and local value verification",
                coverage_trigger="At most half the identity clues confirmed, no clues, or a contradiction",
                independent_pair_limit=4,
                local_lead_limit=2,
                entity_lookup_limit=1,
                verifier="Independent subject evidence and cited role check",
            )
        if self.roles:
            label = "Competing source roles"
            manifest.update(
                actor_protocol=ROLES,
                role_interpretations=True,
                hypothesis=ROLES_HYPOTHESIS,
                expected_results=ROLES_EXPECTED,
                final_recall="Entity discovery followed by competing interpretations of cited values",
                verifier="Independent role contrast, source-local value check and identity support",
            )
        if self.adaptive:
            label = "Adaptive intersections · A + B + C"
            manifest.update(
                actor_protocol=ADAPTIVE,
                adaptive_intersections=True,
                hypothesis=ADAPTIVE_HYPOTHESIS,
                expected_results=ADAPTIVE_EXPECTED,
                final_recall="v2 context, adaptive gap searches, backward owner paths and independent alternatives",
                coverage_trigger="Fewer than two supported clues or a missing owner link",
                adaptive_search_limit=5,
                owner_depth_limit=3,
                local_lead_limit=24,
                replay_limit_rub=REPLAY_LIMIT,
                verifier="Independent subject, field and owner checks with literal citations",
            )
            for key in ("independent_pair_limit", "entity_lookup_limit"):
                manifest.pop(key, None)
        if self.screen:
            report = audit(
                self.source,
                self.screen,
                rows,
                runner.load_source(),
                manifest["source_sha256"],
                challenge=self.challenge,
                independent=self.independent,
                discovery=self.discovery,
                roles=self.roles,
                adaptive=self.adaptive,
            )
            if not report["qualified"] or report != read_json(
                self.screen / "gate.json"
            ):
                raise ValueError("Fresh run requires a qualifying verified replay")
            manifest.update(
                case=f"Progressive Web Search · {label} · Fresh sessions",
                matrix_gate=self.screen.name,
                gate_sha256=snapshot_hash(report),
            )
            return rows
        previous, _ = rescore(self.source, rows, runner.load_source())
        gate(previous, [], original["task_ids"])
        rows = self.select_rows(out, rows, manifest, previous)
        frozen, hashes = freeze(self.source, out, rows, write=True)
        manifest.update(
            case=f"Progressive Web Search · {label} · Frozen v2 finals",
            replay_from=self.source.name,
            total_questions=len(rows),
            history_scope="Each task's v2 pre-final archive, packed context and original Jev discovery. New final actions only.",
            source_index="Read-only frozen v2. No new historical writes.",
            **hashes,
        )
        return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lab-control", type=Path, required=True)
    parser.add_argument("--matrix-from", required=True)
    parser.add_argument("--matrix-gate")
    parser.add_argument("--evidence-challenge", action="store_true")
    parser.add_argument("--independent-answers", action="store_true")
    parser.add_argument("--entity-discovery", action="store_true")
    parser.add_argument("--role-interpretations", action="store_true")
    parser.add_argument("--adaptive-intersections", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    source = validate_folder(out.parent, args.matrix_from)
    screen = validate_folder(out.parent, args.matrix_gate) if args.matrix_gate else None
    if out in (source, screen):
        raise ValueError("Use a new run folder")
    original = read_json(source / "manifest.json")
    with FileLock(str(out / ".worker.lock"), timeout=0):
        runner.run(
            out,
            args.lab_control,
            original["workers"],
            task_ids=original["task_ids"],
            candidate_check=True,
            persistent_subspaces=True,
            matrix_trial=Trial(
                source,
                screen,
                challenge=args.evidence_challenge,
                independent=args.independent_answers,
                discovery=args.entity_discovery,
                roles=args.role_interpretations,
                adaptive=args.adaptive_intersections,
            ),
        )
        manifest = read_json(out / "manifest.json")
        if manifest["status"] != "complete":
            return
        rows = runner.cohort(runner.dataset(), original["task_ids"])
        if not screen:
            report = audit(
                source,
                out,
                rows,
                runner.load_source(),
                manifest["source_sha256"],
                challenge=args.evidence_challenge,
                independent=args.independent_answers,
                discovery=args.entity_discovery,
                roles=args.role_interpretations,
                adaptive=args.adaptive_intersections,
            )
            seal(out / "gate.json", report)
            print("Verified gate", report["qualified"], report["correct"], flush=True)
        else:
            passed, exact = rescore(out, rows, runner.load_source())
            seal(out / "verified-finals.json", {"passed": passed, "exact": exact})


if __name__ == "__main__":
    main()
