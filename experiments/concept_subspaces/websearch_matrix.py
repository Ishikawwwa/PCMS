"""Adapt task-local observations to competing subjects and independent checks."""

import json

from . import candidate_matrix as cm
from .lab_trace import atomic_json, read_json
from .semantic_discovery import diverse, scan
from .websearch_actor import MAX_STEPS, normalize, query_key
from .websearch_overlap import checkpoints
from .websearch_replay import snapshot_hash
from .websearch_review import redirect
from .websearch_semantic import SemanticReader

POLICY = """
Read competition as competing hypotheses, not facts. In the matrix + denotes support,
- a conflict and ? unknown. Check the original passages. Alternate subjects and probes
are leads only. Do not equate retrieval frequency with support. Investigate the most
discriminating gap. Open promising unread sources. Keep a strong alternative until
the evidence rules it out. A negative review calls for a different test, not the
same submission. For finish give the subject in candidate and the precise requested
value in value. Cite identifying evidence and the requested value separately."""


def inventory(entries, scores):
    """Deduplicate by source for presentation. Preserve the lead/source boundary."""
    opened, leads = {}, {}
    for key, item in entries.items():
        doc = item.get("docid")
        if item["kind"] == "source":
            opened.setdefault(doc, key)
        elif item["kind"] == "lead":
            leads.setdefault(doc, key)
    pool = {key: normalize(entries[key]["text"]) for key in opened.values()}
    pool.update(
        {
            key: normalize(entries[key]["text"])
            for doc, key in leads.items()
            if doc not in opened
        }
    )
    for key in sorted(scores, key=lambda k: -scores[k])[:12]:
        pool[key] = entries[key]["text"]
    return pool


class MatrixReader(SemanticReader):
    policy = SemanticReader.policy + POLICY

    def __init__(self, folder, query, judge, trace, expected, analyst, turn):
        super().__init__(folder, query, judge, trace, expected)
        self.analyst = analyst
        self.turn = analyst.turn = turn
        self.file = folder / "candidate-checks.json"
        self.calls = read_json(self.file, {})
        directory = folder / "matrix-scores"
        directory.mkdir(exist_ok=True)
        self.checked = checkpoints(directory, self.index.identity, judge)

    def seed(self, scores):
        if (
            set(scores) != set(self.index.rows)
            or self.index.scores
            and self.index.scores != scores
        ):
            raise ValueError(
                "Frozen discovery scores do not match the pre-final archive"
            )
        self.index.scores.update(scores)
        self.index.checkpoint(self.index.scores)

    def ask(self, policy, data, schema):
        key = snapshot_hash([self.index.identity, policy, data, schema])
        if key in self.calls:
            return self.calls[key]
        for attempt in range(2):
            raw = self.analyst.run(
                json.dumps(data, ensure_ascii=False), policy, response_schema=schema
            )
            try:
                reply = json.loads(raw)
                if cm.conforms(reply, schema):
                    self.calls[key] = reply
                    atomic_json(self.file, self.calls)
                    return reply
            except json.JSONDecodeError:
                pass
            self.trace.emit(
                "error", "Invalid matrix output", attempt=attempt + 1, turn=self.turn
            )
            policy += "\nRepair the format. Use a short JSON object, at most six evidence marks."
        raise ValueError("Invalid candidate analysis after format repair")

    def initialize(self, state):
        idx = self.index
        # A fresh v2 read can resolve every constraint directly from stored
        # owners. Complete only the missing discovery scores before ranking.
        scan(self.query, idx.rows, self.judge, idx.scores, idx.checkpoint)
        pool = inventory(idx.entries, idx.scores)
        scores = {}
        keys = list(pool)
        for offset in range(0, len(keys), 12):
            records = {k: pool[k][:420] for k in keys[offset : offset + 12]}
            scores.update(
                self.checked(
                    self.query,
                    "Discover competing subjects.",
                    records,
                    question=cm.FIND,
                )
            )
        self.origin_scores = scores
        ranked = sorted(pool, key=lambda k: -scores[k])
        # Every document stays visible to the planner, even with a low Jev score.
        preview = {
            k: pool[k][: 420 if pos < 18 else 110] for pos, k in enumerate(ranked)
        }
        raw = self.ask(
            cm.DISCOVER, {"request": self.query, "inventory": preview}, cm.PLAN
        )
        board = cm.plan(self.query, preview, raw)
        origins = [c["origin"] for c in board["subjects"].values()]
        opened = [k for k in origins if k in idx.rows]
        alternates = diverse(
            sorted(idx.rows, key=lambda k: -idx.scores[k]), idx.rows, opened, 10
        )
        source_ids = list(
            dict.fromkeys(
                opened + [k for k in ranked if k in idx.rows][:10] + alternates
            )
        )
        board["sources"] = {k: idx.rows[k]["text"] for k in source_ids}
        if not board["sources"]:
            board["checks"] = {"rows": {}, "issue": "", "probe": ""}
        else:
            board["checks"] = cm.assess(
                self.query, board, board["sources"], self.ask, self.checked
            )
        board["leads"] = {}
        for k in origins + ranked:
            item = idx.entries[k]
            if item["kind"] == "lead":
                board["leads"][item["docid"]] = k
                if len(board["leads"]) >= 5:
                    break
        state["competition"] = board
        self.trace.emit(
            "memory",
            "Competing candidate subspaces",
            turn=self.turn,
            origin_scores=scores,
            board=board,
        )

    def prepare(self, state, menu, schema, evidence):
        super().prepare(state, menu, schema, evidence)
        if "competition" not in state:
            self.initialize(state)
        board = state["competition"]
        last = board["checks"]
        menu["competition"] = {
            "requirements": board["requirements"],
            "candidates": board["subjects"],
            "matrix": last["rows"],
            "issue": last["issue"],
            "suggested_probe": last["probe"],
        }
        if menu["remaining_steps"] > 1 and menu.get("check_stage") not in {
            "inspect",
            "challenge",
            "retry",
        }:
            for doc, pid in board["leads"].items():
                if doc in state["docs"]:
                    continue
                text = self.index.entries[pid]["text"]
                state["seen"].setdefault(doc, text)
                choice = "open:" + doc
                menu["unread"].setdefault(choice, normalize(text)[:300])
                if choice not in menu["choices"]:
                    menu["choices"].append(choice)
        # Expose up to three candidate passages using existing source IDs.
        ids = [
            m[1:]
            for r in last["rows"].values()
            for m in r["cells"].values()
            if m != "?"
        ]
        ids += [x["origin"] for x in board["subjects"].values()]
        extra = 0
        for k in dict.fromkeys(ids):
            if k not in board["sources"] or k in evidence:
                continue
            if extra >= 3 or (
                len(
                    [
                        pid
                        for pid in evidence
                        if pid not in state["pinned"]
                        and evidence[pid]["docid"] not in state["docs"]
                    ]
                )
                >= 3
            ):
                break
            quote = board["sources"][k]
            doc = k.split(":", 1)[0]
            evidence[k] = {"docid": doc, "quote": quote}
            extra += 1
            menu["passages"][k] = quote
            if menu.get("check_stage") in {"compare", "last step"} and any(
                m.startswith("finish:") for m in menu["choices"]
            ):
                menu["choices"].append("finish:" + k)
        if evidence:
            schema["properties"]["passages"]["items"]["enum"] = list(evidence)
        schema["properties"]["choice"]["enum"] = menu["choices"]

    def proposal(self, state, move, menu):
        return {
            "subject": normalize(move.get("candidate") or move["value"])[:180],
            "answer": normalize(move["value"])[:240],
            "passages": menu["passages"],
        }

    def review(self, state, action, step):
        board = state["competition"]
        data = action["review_input"]
        sources = {**board["sources"], **data["passages"]}
        report = cm.assess(
            self.query,
            board,
            sources,
            self.ask,
            self.checked,
            {"subject": data["subject"], "answer": data["answer"]},
        )
        board["checks"] = report
        # Keep cited observations for subsequent reviews when the actor changes focus.
        for mark in report["marks"].values():
            pid = mark["passage"]
            board["sources"][pid] = sources[pid]
        problem = cm.weakness(report)
        previous = [h["review"] for h in state["history"] if h.get("review")]
        action.pop("review_input")
        action["review"] = {
            "subject": data["subject"],
            "answer": data["answer"],
            "reason": problem,
            "blocked": False,
            "report": report,
        }
        # Bound interventions, never silently change an answer or exceed the action cap.
        if problem and step <= MAX_STEPS - 3 and len(previous) < 2:
            probes = [report["probe"]] + [
                v["probe"] for v in board["subjects"].values()
            ]
            probe = next(
                (
                    x
                    for x in probes
                    if x.strip() and query_key(x) not in state["queries"]
                ),
                "",
            )
            if probe or any(k not in state["docs"] for k in state["seen"]):
                redirect(
                    state,
                    action,
                    {"search": probe},
                    {
                        "subject": data["subject"],
                        "reason": problem,
                        "requirement": report["issue"] or problem,
                    },
                    step,
                )
                action["review"]["blocked"] = True
        self.trace.emit(
            "memory",
            "Candidate evidence review",
            turn=self.turn,
            step=step,
            **action["review"],
            next_action=action["action"],
        )
