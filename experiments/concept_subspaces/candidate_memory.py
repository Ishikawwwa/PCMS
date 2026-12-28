"""Question-local candidate evidence. No corpus, evaluator or model dependency."""

import re
import unicodedata

LIMIT = 5


def key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def links(rows, passages, book):
    """Resolve actor annotations against the current view before the tool call."""
    valid = []
    if not isinstance(rows, list):
        return valid
    for row in rows[:LIMIT]:
        if not isinstance(row, dict) or not all(
            isinstance(row.get(k), str) and row[k].strip()
            for k in ("subject", "clue", "relation", "passage")
        ):
            continue
        pid = row["passage"]
        subject = " ".join(row["subject"].split())
        if (
            len(subject) > 96
            or pid not in passages
            or row["relation"] not in ("support", "gap", "conflict")
        ):
            continue
        source = passages[pid]
        # A first link needs an actual mention. Subsequent fragments of the same
        # source can refer back to the subject without repeating the name.
        prior = book.get("subjects", {}).get(key(subject), {})
        mentioned = re.search(
            r"(?<!\w)" + re.escape(key(subject)) + r"(?!\w)", key(source["quote"])
        )
        if not mentioned and not any(
            book["sources"][cell["passage"]]["docid"] == source["docid"]
            for cell in prior.get("cells", [])
        ):
            continue
        valid.append(
            {
                "subject": subject,
                "passage": pid,
                "relation": row["relation"],
                "clue": " ".join(row["clue"].split())[:100],
                "source": source,
            }
        )
    return valid


def commit(book, selected, bindings, step, restore=None):
    """Store each source once. Preserve all candidates even when more than five exist."""
    subjects = book.setdefault("subjects", {})
    sources = book.setdefault("sources", {})
    for pid, source in selected.items():
        sources.pop(pid, None)
        sources[pid] = source
    for link in bindings:
        name = link["subject"]
        pid = link["passage"]
        sources.pop(pid, None)
        sources[pid] = link["source"]
        record = subjects.setdefault(
            key(name), {"id": f"C{len(subjects) + 1}", "subject": name, "cells": []}
        )
        record["step"] = step
        record["cells"] = [
            c
            for c in record["cells"]
            if (c["passage"], key(c["clue"])) != (pid, key(link["clue"]))
        ]
        record["cells"].append(
            {
                "clue": link["clue"],
                "relation": link["relation"],
                "passage": pid,
                "step": step,
            }
        )
    for item in subjects.values():
        if item["id"] == restore:
            item["step"] = step
    return pack(book, restore)


def pack(book, restore=None):
    """Reserve one slot per candidate, then diversify unassigned pins by origin."""
    sources = book.get("sources", {})
    ranked = sorted(
        book.get("subjects", {}).values(),
        key=lambda x: (x["id"] == restore, x["step"]),
        reverse=True,
    )
    chosen = []
    for item in ranked:
        cells = item["cells"]
        anchor = next(
            (c for c in reversed(cells) if c["relation"] == "support"), cells[-1]
        )
        chosen.append(anchor["passage"])
    docs = {sources[p]["docid"] for p in chosen}
    for pid in reversed(sources):
        origin = sources[pid]["docid"]
        if origin not in docs:
            chosen.append(pid)
            docs.add(origin)
    order = list(dict.fromkeys([*chosen, *reversed(sources)]))[:LIMIT]
    return {p: sources[p] for p in order}


def view(book, visible):
    """Compact summaries of attributed assessments. Only displayed IDs are citable."""
    rows = []
    for item in book.get("subjects", {}).values():
        shown = [c for c in item["cells"] if c["passage"] in visible]
        row = {"id": item["id"], "subject": item["subject"], "evidence": []}
        if shown:
            support = next(
                (c for c in reversed(shown) if c["relation"] == "support"), None
            )
            row["evidence"] = [support] if support else []
            if shown[-1] != support:
                row["evidence"].append(shown[-1])
        rows.append(row)
    return rows
