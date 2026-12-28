"""Use attributed observations to answer a named field before revisiting its owner."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class SearchOrigin:
    query: str
    page_number: int
    source: str


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def saved_fact(events, entity, field):
    """Return one unambiguous observation and its provenance. Callers supply the scope."""
    wanted = normalized(field)
    if not wanted:
        return None
    values = {}
    for event in events:
        if event.kind != "tool" or event.subject != entity:
            continue
        for line in event.text.splitlines():
            label, sep, value = line.partition(":")
            value = value.strip()
            if sep and normalized(label) == wanted and value:
                values[value.casefold()] = (value, event.id)
    return next(iter(values.values())) if len(values) == 1 else None
