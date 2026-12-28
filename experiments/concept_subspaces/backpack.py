"""Bounded working memory over commitments and provisional, source-linked judgments."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    id: str
    text: str


class Backpack:
    def __init__(self):
        self.commitments = {}
        self.judgments = {}

    def commit(self, source):
        prior = self.commitments.setdefault(source.id, source)
        if prior != source:
            raise ValueError(f"Conflicting source for committed event {source.id}")

    def consider(self, subject, claim, sources):
        if not claim or not sources:
            return
        self.judgments.pop(subject, None)
        self.judgments[subject] = (claim, tuple(sources))

    def pack(self, context, count, limit):
        lines = []
        def append(line):
            if line and line not in lines and count("\n".join([*lines, line])) <= limit:
                lines.append(line)
        for source in reversed(self.commitments.values()):
            append(f"Committed [{source.id}] {source.text}")
        for subject, (claim, sources) in reversed(self.judgments.items()):
            links = " | ".join(f"[{s.id}] {s.text}" for s in sources)
            append(f"Prior judgment about {subject} (revisable): {claim} | Evidence: {links}")
        for line in context.splitlines():
            append(line)
        return "\n".join(lines)
