"""Keep a provisional, evidence-linked representative for each requested alternative."""

import json
import re

from .live_memory import Evidence


def terms(text):
    filler = {"a", "an", "the", "and", "of", "with", "for", "in", "to", "by"}
    return {word for word in re.findall(r"[^\W_]+", text.casefold()) if word not in filler}


def option_for_search(options, query):
    words = terms(query)
    if len(words) < 2:
        return None
    matches = [i for i, option in enumerate(options, 1) if words <= terms(option)]
    return matches[0] if len(matches) == 1 else None


def representatives(memory, turn):
    prefix = f"turn-{turn+1}-representative-"
    rows = {}
    for event in memory.events.values():
        if event.id.startswith(prefix):
            row = json.loads(event.text)
            rows[row["option"]] = row
    return rows


def saved_comparison(memory, turn, options, field, token_limit):
    """Project a named observed field for each retained identity, with source references."""
    retained = representatives(memory, turn)
    observed = {}
    for event in memory.events.values():
        if event.kind != "tool" or not event.subject or not event.id.startswith(f"turn-{turn+1}-page-"):
            continue
        for line in event.text.splitlines():
            label, sep, value = line.partition(":")
            if sep and label.strip().casefold() == field.casefold() and value.strip():
                observed[event.subject] = value.strip(), event.id
    lines = [f"Saved comparison by {field} (observations):"]
    sources = {}
    for i in range(1, len(options) + 1):
        candidate = retained.get(i, {}).get("candidate")
        value, source = observed.get(candidate, ("unknown", None))
        line = f"Option {i} | {candidate or 'unresolved'} | {value}"
        if source:
            line += f" [S{i}]"
        if memory.count_tokens("\n".join([*lines, line])) > token_limit:
            break
        lines.append(line)
        if source:
            sources[f"S{i}"] = source
    return "\n".join(lines), sources


def retain_candidate(memory, turn, option, requested, candidates, source, step):
    """Replace only on strictly stronger literal support. Ties keep the earlier source."""
    previous = representatives(memory, turn).get(option)
    best = previous
    required = terms(requested)
    for key, title in candidates:
        support = required & terms(title)
        if not support or (best and not support > set(best["matched"])):
            continue
        best = dict(option=option, candidate=key, title=title, matched=sorted(support),
                    missing=sorted(required - support), source=source.id)
    if best is previous:
        return None
    if source.id not in memory.events:
        memory.observe(source, verbatim=True)
    memory.observe(Evidence(f"turn-{turn+1}-representative-{step}-{option}", "action",
                            json.dumps(best, ensure_ascii=False)), verbatim=True)
    return best
