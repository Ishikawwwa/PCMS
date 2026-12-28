"""Task-local, query-independent postings over immutable source IDs and explicit owners."""

import json
import re
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from .concept_sets import ConceptSets, Membership
from .overlap import canonical


def digest(value):
    return sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


class SubspaceIndex:
    """One namespace per memory. Mentions can locate evidence but cannot bind a subject."""

    def __init__(self):
        self.text = {}
        self.spaces = defaultdict(set)
        self.names = defaultdict(set)
        self.owners = defaultdict(lambda: defaultdict(set))
        self.records = defaultdict(set)

    def label(self, concept, aliases=()):
        for name in (concept, *aliases):
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Empty concept or alias")
            self.names[canonical(name)].add(concept)

    def write(self, key, text, concepts=(), *, subject=None, record=None):
        """One passage can have multiple, independently attributed records."""
        labels = tuple(dict.fromkeys(concepts))
        if (
            not key
            or not text.strip()
            or (subject is not None and subject not in labels)
        ):
            raise ValueError("Missing evidence or unbound owner")
        if key in self.text and self.text[key] != text:
            raise ValueError("Source ID has conflicting text")
        self.text[key] = text
        for label in labels:
            self.label(label)
            self.spaces[label].add(key)
            if subject is not None:
                self.owners[label][subject].add(key)
        if record:
            self.records[key].add(record)

    def assign_mentions(self):
        """Attach catalog mentions during import without promoting them to owner links."""
        if not self.names:
            return
        patterns = [
            (re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)"), labels)
            for name, labels in self.names.items()
        ]
        for key, text in self.text.items():
            value = canonical(text)
            for pattern, labels in patterns:
                if pattern.search(value):
                    for label in labels:
                        self.spaces[label].add(key)

    @classmethod
    def from_snapshot(cls, snapshot, aliases=(), *, sources=None, links=None):
        """Materialize at commit or recovery. A supplied archive is a strict citation boundary."""
        idx = cls()
        if (sources is None) != (links is None):
            raise ValueError("Provide both sources and source links")
        for key, text in (sources or {}).items():
            idx.write(key, text)
        for row in snapshot.by_id.values():
            if row.status != "confirmed" or not snapshot.available(row):
                continue
            keys = links.get(row.id, ()) if links is not None else (row.id,)
            for key in keys:
                text = sources[key] if sources is not None else row.text
                idx.write(key, text, row.concepts, subject=row.subject, record=row.id)
        for step, concept, alias in aliases:
            if step <= snapshot.through and concept in idx.spaces:
                idx.label(concept, (alias,))
        if sources is not None:
            idx.assign_mentions()
        return idx

    def export(self):
        def packed(groups):
            return {k: sorted(v) for k, v in groups.items()}

        return {
            "version": 1,
            "text": dict(self.text),
            "spaces": packed(self.spaces),
            "names": packed(self.names),
            "records": packed(self.records),
            "owners": {c: packed(rows) for c, rows in self.owners.items()},
        }

    def save(self, path: Path):
        body = self.export()
        tmp = path.with_suffix(".pending")
        tmp.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        return digest(body)

    @classmethod
    def load(cls, path, expected):
        body = json.loads(path.read_text(encoding="utf-8"))
        if body["version"] != 1 or digest(body) != expected:
            raise ValueError("Different persistent subspaces")
        index = cls()
        index.text.update(body["text"])
        for attr in ("spaces", "names", "records"):
            getattr(index, attr).update({k: set(v) for k, v in body[attr].items()})
        for label, subjects in body["owners"].items():
            for owner, ids in subjects.items():
                index.owners[label][owner].update(ids)
        return index

    def resolve(self, name):
        matches = self.names.get(canonical(name), set())
        return next(iter(matches)) if len(matches) == 1 else None

    def lookup(self, conditions, owner=None):
        """OR the alternative labels within a condition. AND independent conditions."""
        sets = {}
        bindings = []
        for cid, labels in conditions.items():
            sets[cid] = set()
            for label in labels:
                sets[cid].update(self.spaces.get(label, ()))
                for entity, keys in self.owners.get(label, {}).items():
                    if owner is None or entity == owner:
                        bindings.extend(
                            Membership(cid, entity, k) for k in sorted(keys)
                        )
        owned = (
            self.owners.get(owner, {}).get(owner, set()) if owner is not None else set()
        )
        view = ConceptSets(bindings).evaluate(conditions)
        return {
            "owned": sorted(owned),
            "passages": {c: sorted(v) for c, v in sets.items()},
            "passage_intersection": sorted(set.intersection(*sets.values()))
            if sets
            else [],
            "entities": view,
        }
