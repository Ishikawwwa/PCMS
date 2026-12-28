"""Ground a revisable decision in observations available to a single task."""

import json
import re

from .live_memory import Evidence


THINK_FORMAT = (
    "When comparing, use one concise Think response with exactly four fields separated by |: "
    "candidate ID or ? | supporting observed IDs separated by commas or ? | missing fact or none | "
    "next concrete action and its target. Use observed item IDs or receipt IDs for sources. "
    "An unobserved dependency stays unknown. On subsequent steps carry out that action or revise the "
    "record when evidence changes. You may take an ordinary action directly."
)


def save_decision(memory, turn, step, response, current, *, candidates=None, citations=None, observed_ids=None,
                  resolve_action=None, retain_target=False):
    if retain_target and isinstance(response, str) and response.lstrip().startswith("{"):
        try:
            response = json.loads(response)
        except ValueError:
            return None
    if retain_target and isinstance(response, dict):
        refs = response.get("evidence", [])
        if not isinstance(refs, list) or not all(isinstance(key, str) for key in refs):
            return None
        move = response.get("move")
        # A malformed operation must not invalidate an otherwise grounded target.
        fields = [response.get("target"), ", ".join(refs) or "?", response.get("missing") or "none",
                  move if isinstance(move, str) and move.strip() and len(move) <= 320 else "unresolved"]
    else:
        if not isinstance(response, str) or len(response) > 400:
            return None
        fields = response.split("|") if isinstance(response, str) else []
    if len(fields) != 4 or not all(isinstance(value, str) and len(value)<=400 for value in fields):
        return None
    candidate, cited, missing, next_action = (value.strip() for value in fields)
    candidate = re.sub(r"^candidate\s*:\s*", "", candidate, flags=re.I)
    cited = re.sub(r"^(?:supporting(?: observed)?(?: IDs)?|sources?|evidence)\s*:\s*", "", cited, flags=re.I)
    missing = re.sub(r"^missing(?: fact)?\s*:\s*", "", missing, flags=re.I)
    next_action = re.sub(r"^next(?: concrete)?(?: action)?\s*:\s*", "", next_action, flags=re.I)
    if not all((candidate, cited, missing, next_action)):
        return None
    available = {}
    for key, source_id in (observed_ids or {}).items():
        event = memory.events.get(source_id)
        if event and event.kind == "tool" and event.id.startswith(f"turn-{turn+1}-"):
            available[key] = event
    for event in memory.events.values():
        if event.kind != "tool":
            continue
        if event.id.endswith("-receipt"):
            available[event.id] = event
        elif event.subject and event.id.startswith(f"turn-{turn+1}-"):
            available[event.subject] = event
    if current.subject:
        available[current.subject] = current
    aliases = {f"option {i}": row["candidate"] for i, row in (candidates or {}).items()}
    candidate = aliases.get(candidate.casefold(), candidate)
    if retain_target and (candidate == "?" or candidate.endswith("-receipt")):
        return None
    refs = [] if cited == "?" else list(dict.fromkeys(x.strip().strip("[]") for x in cited.split(",")))
    for key, event_id in (citations or {}).items():
        event = memory.events.get(event_id)
        if event and event.kind == "tool":
            available[key] = event
    refs = [aliases.get(key.casefold(), key) for key in refs]
    if candidate != "?" and candidate not in refs:
        refs.append(candidate)
    if any(key not in available for key in refs):
        return None
    binding = resolve_action(next_action, candidate) if resolve_action else None
    if resolve_action and binding is None and not retain_target:
        return None
    if current.subject in refs and current.id not in memory.events:
        # A distinct ID keeps this observation out of the adapter's Store/bookmark lifecycle.
        available[current.subject] = Evidence(current.id.replace("-page-", "-decision-source-", 1),
                                              "tool", current.text, subject=current.subject)
        memory.observe(available[current.subject], verbatim=True)
    record = dict(candidate=candidate, evidence={key: available[key].id for key in refs},
                  missing=missing, next_action=next_action)
    if binding is not None:
        record["executable"] = binding
        record["on_observation"] = current.id
        record["tool_evidence_count"] = sum(event.kind == "tool" for event in memory.events.values())
    memory.observe(Evidence(f"turn-{turn+1}-decision-{step}", "action", json.dumps(record)), verbatim=True)
    return record


def decision_context(context, record, feedback, count_tokens, limit):
    if not record:
        return context
    decision = (f"Current decision (revisable): {record['candidate']} | observations: "
                f"{', '.join(record['evidence']) or '?'} | missing: {record['missing']} | next: {record['next_action']}")
    if count_tokens(decision + "\n" + feedback) > limit:
        decision = f"Decision: {record['candidate']} | next: {record['next_action']}"
    parts = [decision] if count_tokens(decision + "\n" + feedback) <= limit else []
    for line in context.splitlines():
        if count_tokens("\n".join([*parts, line, feedback])) <= limit:
            parts.append(line)
    return "\n".join(parts)
