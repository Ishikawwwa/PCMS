"""Incremental, task-local concept postings. No query or benchmark data enters the writer."""

import re
from collections import defaultdict

from .overlap import canonical
from .subspace_index import SubspaceIndex
from .subspace_writer import BATCH, index_sources


class _Batch(SubspaceIndex):
    """Collect just the new model assignments, including source-scoped aliases."""

    def __init__(self, names):
        super().__init__()
        self.prior_names = names
        self.inferred = defaultdict(list)
        self.aliases = defaultdict(list)

    def resolve(self, name):
        key = canonical(name)
        matches = self.names.get(key, set()) | self.prior_names.get(key, set())
        return next(iter(matches)) if len(matches) == 1 else None

    def label(self, concept, aliases=()):
        super().label(concept, aliases)
        if aliases:
            self.aliases[concept].extend(aliases)

    def write(self, key, text, concepts=(), *, subject=None, record=None):
        super().write(key, text, concepts, subject=subject, record=record)
        if concepts and record is None:
            self.inferred[key].append([list(dict.fromkeys(concepts)), subject])


class MembershipIndex(SubspaceIndex):
    """Persist immutable source annotations separately from revisable record links."""

    def __init__(self):
        super().__init__()
        self.links = {}
        self.inferred = {}
        self._superseded = defaultdict(set)
        self.aliases = defaultdict(set)
        self._direct = {}
        self._mentions = defaultdict(set)
        self._words = defaultdict(set)
        self._catalog = set()

    def prepare(self, sources, links, aliases, call, progress=None, *, batch_size=BATCH):
        """Plan a delta without mutating committed state, even on a failed model call.

        sources maps only unseen IDs to (origin, text). links maps each active
        record ID to its passage IDs, concepts and optional authoritative subject.
        """
        if self.text.keys() & sources.keys():
            raise ValueError("Passage IDs must be new")
        added = {k: v for k, v in links.items() if k not in self.links}
        retired = sorted(self.links.keys() - links.keys())
        for rid, link in links.items():
            if rid in self.links and self.links[rid] != link:
                raise ValueError("Record changed without a new evidence ID")
            if (
                not link["keys"]
                or not link["concepts"]
                or (
                    link["subject"] is not None
                    and link["subject"] not in link["concepts"]
                )
            ):
                raise ValueError("Invalid source link")
            if any(k not in self.text and k not in sources for k in link["keys"]):
                raise ValueError("Missing linked passage")

        batch = _Batch(self.names)
        origins = {}
        for k, (origin, text) in sources.items():
            batch.write(k, text)
            origins[k] = origin
        for rid, link in added.items():
            for concept in link["concepts"]:
                batch.label(concept, self.aliases.get(concept, ()))
            for k in link["keys"]:
                if k in sources:
                    batch.write(
                        k,
                        batch.text[k],
                        link["concepts"],
                        subject=link["subject"],
                        record=rid,
                    )
        for concept, alias in aliases:
            if concept in batch.spaces:
                batch.label(concept, [alias])
        counts = (
            index_sources(batch, origins, call, progress, batch_size=batch_size)
            if origins
            else {"previous": 0, "examined": 0, "assigned": 0, "rejected": 0}
        )
        new_aliases = defaultdict(set)
        for concept, names in batch.aliases.items():
            new_aliases[concept].update(names)
        for concept, alias in aliases:
            new_aliases[concept].add(alias)
        patch = {
            "added": added,
            "retired": retired,
            "inferred": dict(batch.inferred),
            "aliases": {
                c: sorted(ns - self.aliases.get(c, set()))
                for c, ns in new_aliases.items()
                if ns - self.aliases.get(c, set())
            },
        }
        affected = {
            k
            for link in [*added.values(), *(self.links[r] for r in retired)]
            for k in link["keys"]
            if k in self.text
        }
        counts.update(new=len(sources), reused=len(self.text), relinked=len(affected))
        return patch, counts

    def _remove(self, label, key):
        bucket = self.spaces[label]
        bucket.discard(key)
        if not bucket:
            del self.spaces[label]
            for name in (label, *self.aliases.get(label, ())):
                norm = canonical(name)
                self.names[norm].discard(label)
                if not self.names[norm]:
                    del self.names[norm]

    def _replace(self, key):
        """Replace only this passage's edges. Other witnesses stay attached."""
        old, bindings = self._direct.get(key, (set(), set()))
        rows = [self.links[rid] for rid in self.records.get(key, ())]
        confirmed = {r["subject"] for r in rows if r["subject"]}
        if confirmed and key in self.inferred:
            # Supersede a provisional identity without discarding other named
            # subjects sharing the passage. Withdrawals never revive a guess.
            inferred = self.inferred[key]
            owners = {owner for _, owner in inferred if owner}
            names = {
                canonical(name)
                for c in confirmed
                for name in (c, *self.aliases.get(c, ()))
            }
            replaced = {
                owner
                for owner in owners
                if any(
                    canonical(name) in names
                    for name in (owner, *self.aliases.get(owner, ()))
                )
            }
            if len(owners) == 1 and not replaced:
                replaced = owners
            # Keep the original cardinality across future corrections. If two
            # subjects shared the text, replacing one must never make the other
            # look like the sole provisional owner of the whole passage.
            self._superseded[key].update(replaced)
        hidden = self._superseded.get(key, ())
        parts = [part for part in self.inferred.get(key, ()) if part[1] not in hidden]
        parts.extend((r["concepts"], r["subject"]) for r in rows)
        names = {c for concepts, _ in parts for c in concepts}
        pairs = {(c, owner) for concepts, owner in parts if owner for c in concepts}
        for c, owner in bindings - pairs:
            group = self.owners[c]
            group[owner].discard(key)
            if not group[owner]:
                del group[owner]
            if not group:
                del self.owners[c]
        for c, owner in pairs - bindings:
            self.owners[c][owner].add(key)
        for c in old - names:
            if key not in self._mentions.get(c, ()):
                self._remove(c, key)
        for c in names - old:
            self.label(c, self.aliases.get(c, ()))
            self.spaces[c].add(key)
        self._direct[key] = names, pairs

    def _update_mentions(self, new):
        # Exact journal mentions are leads only. The word index speeds up
        # literal matching and never filters Jev's semantic search.
        catalog = {
            (canonical(name), c)
            for row in self.links.values()
            for c in row["concepts"]
            for name in (c, *self.aliases.get(c, ()))
        }
        removed = {c for _, c in self._catalog - catalog}
        for c in removed:
            for k in self._mentions.pop(c, set()):
                if c not in self._direct[k][0]:
                    self._remove(c, k)
        for name, c in catalog:
            changed = (name, c) not in self._catalog or c in removed
            if not changed and not new:
                continue
            word = re.search(r"\w+", name)
            candidates = (
                self._words.get(word.group(), set()) if word else self.text.keys()
            )
            if not changed:
                candidates = new.keys() & candidates
            pattern = re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)")
            for k in candidates:
                if pattern.search(canonical(self.text[k])):
                    self._mentions[c].add(k)
                    self.spaces[c].add(k)
        self._catalog = catalog

    def apply(self, sources, patch):
        """Apply a saved commit in place. Model-free, including for ownerless text."""
        if (
            self.text.keys() & sources.keys()
            or not patch["inferred"].keys() <= sources.keys()
        ):
            raise ValueError("Invalid passage delta")
        touched = set(sources)
        for k, (_, text) in sources.items():
            self.write(k, text)
            for word in set(re.findall(r"\w+", canonical(text))):
                self._words[word].add(k)
        self.inferred.update(patch["inferred"])
        for c, aliases in patch["aliases"].items():
            self.aliases[c].update(aliases)
            if c in self.spaces:
                self.label(c, aliases)
        for rid in patch["retired"]:
            for k in self.links.pop(rid)["keys"]:
                self.records[k].remove(rid)
                if not self.records[k]:
                    del self.records[k]
                touched.add(k)
        for rid, link in patch["added"].items():
            self.links[rid] = link
            for k in link["keys"]:
                self.records[k].add(rid)
                touched.add(k)
        for k in touched:
            self._replace(k)
        if sources or patch["added"] or patch["retired"] or patch["aliases"]:
            self._update_mentions(sources)
