"""Resume the official catalog with parallel, verified HTTP byte ranges."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import time

import requests


URL = (
    "https://huggingface.co/datasets/YWZBrandon/webshop-data/resolve/"
    "ce990fff5aee388db2706f07820c578ab68e0453/items_shuffle.json?download=true"
)
TOTAL = 5_479_720_229
CHUNK_BYTES = 16 * 1024 * 1024
TRANSFERS = 8
DATA = Path(__file__).parent / "data"
CATALOG = DATA / "items_shuffle.json"
PARTS = DATA / "catalog-parts"


def fetch_range(start, end):
    part = PARTS / f"{start:010}-{end:010}.part"
    expected = end - start + 1
    with requests.Session() as session:
        while True:
            length = part.stat().st_size if part.exists() else 0
            if length == expected:
                return part
            if length > expected:
                raise ValueError(f"Oversize local chunk at {start}")
            offset = start + length
            try:
                headers = {"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"}
                with session.get(URL, headers=headers, stream=True, timeout=(20, 25)) as response:
                    response.raise_for_status()
                    if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {offset}-{end}/{TOTAL}":
                        raise ValueError("The server did not honor the requested catalog range")
                    with part.open("ab") as file:
                        for block in response.iter_content(chunk_size=16 * 1024):
                            file.write(block)
            except (requests.RequestException, ValueError) as error:
                print(f"Retrying catalog range {start}-{end}: {type(error).__name__}", flush=True)
                time.sleep(8)


def main():
    PARTS.mkdir(exist_ok=True)
    size = CATALOG.stat().st_size if CATALOG.exists() else 0
    if size > TOTAL:
        raise ValueError("The local catalog is larger than the upstream artifact")
    if size == TOTAL:
        return
    first = size - size % CHUNK_BYTES
    ranges = [(start, min(TOTAL, start + CHUNK_BYTES) - 1) for start in range(first, TOTAL, CHUNK_BYTES)]
    with ThreadPoolExecutor(max_workers=TRANSFERS) as pool, CATALOG.open("ab") as catalog:
        # A slow early range delays assembly, while free workers continue fetching later ranges.
        pending = [(start, pool.submit(fetch_range, start, end)) for start, end in ranges]
        for start, task in pending:
            part = task.result()
            with part.open("rb") as source:
                source.seek(size - start)
                shutil.copyfileobj(source, catalog, 1024 * 1024)
            catalog.flush()
            size = CATALOG.stat().st_size
            part.unlink()
            print(f"Catalog {size:,} / {TOTAL:,} bytes", flush=True)
    if size != TOTAL:
        raise ValueError("The assembled catalog length is incorrect")


if __name__ == "__main__":
    main()
