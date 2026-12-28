"""Fetch verified BrowseComp-Plus indexes and MemoryArena questions, resuming partial blocks."""

import concurrent.futures as cf
import urllib.request
import json
import hashlib
import time
import shutil
from .websearch_env import STAGE as root, INDEX

files = json.loads(INDEX.read_text())


def chunk(job):
    url, part, left, right, size = job
    for attempt in range(12):
        start = left + (part.stat().st_size if part.exists() else 0)
        if start == right and part.exists():
            return
        try:
            headers = (
                {"Range": f"bytes={start}-{right - 1}"} if start or right < size else {}
            )
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=90
            ) as r:
                if headers and (
                    r.status != 206
                    or r.headers.get("Content-Range")
                    != f"bytes {start}-{right - 1}/{size}"
                ):
                    raise ValueError((r.status, r.headers.get("Content-Range")))
                with part.open("ab") as out:
                    shutil.copyfileobj(r, out, 256 * 1024)
            if part.stat().st_size == right - left:
                return
        except Exception as e:
            print(part.name, type(e).__name__, str(e)[:75], flush=True)
            time.sleep(min(60, 3 * attempt + 2))
    raise RuntimeError(part)


def verify(path, n, digest):
    h = hashlib.sha256() if len(digest) == 64 else hashlib.sha1(f"blob {n}\0".encode())
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1024 * 1024), b""):
            h.update(buf)
    if h.hexdigest() != digest or path.stat().st_size != n:
        raise RuntimeError("invalid checksum " + path.name)


def main():
    jobs = []
    parts = {}
    for name, url, n, digest in files:
        p = root / name
        p.parent.mkdir(exist_ok=True, parents=True)
        if p.exists():
            verify(p, n, digest)
            continue
        # Lucene parses every segments_* filename as a commit generation.
        # Keep partial downloads and assemblies out of that namespace.
        prefix = "." if p.name.startswith("segments_") else ""
        lead = p.with_name(prefix + p.name + ".part")
        offset = lead.stat().st_size if lead.exists() else 0
        parts[name] = [lead] if offset else []
        step = 40 * 1024**2
        for start in range(offset, max(1, n), step):
            part = p.with_name(f"{prefix}{p.name}.block{start}")
            parts[name].append(part)
            jobs.append((url, part, start, min(n, start + step), n))
    with cf.ThreadPoolExecutor(12) as pool:
        for _ in pool.map(chunk, sorted(jobs, key=lambda t: t[2])):
            pass
    for name, url, n, digest in files:
        if name not in parts:
            continue
        p = root / name
        tmp = p.with_name("." + p.name + ".assembling")
        with tmp.open("wb") as out:
            for part in parts[name]:
                with part.open("rb") as f:
                    shutil.copyfileobj(f, out, 1024 * 1024)
        verify(tmp, n, digest)
        tmp.replace(p)
        print("verified", name, flush=True)
    (root / "ready").write_text("ok")


if __name__ == "__main__":
    main()
