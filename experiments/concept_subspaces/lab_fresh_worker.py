"""Launch the frozen fresh reader with a resilient dashboard publisher.

The lab's display is a derived view. Windows can deny os.replace while a browser
poll is reading it. Keep the same worker, journal and saved-score validation.
"""

import hashlib
import sys
import time
from pathlib import Path

from . import run_linked_fresh, run_websearch
from .lab_trace import atomic_json


def publish(path, value):
    if path.name != "progress.json":
        return atomic_json(path, value)
    for delay in (0, 0.05, 0.1, 0.2, 0.4, 0.8, 1):
        if delay:
            time.sleep(delay)
        try:
            return atomic_json(path, value)
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in {5, 32, 33}:
                raise
            if not delay:
                print(f"Dashboard update locked, retrying: {exc}", file=sys.stderr, flush=True)
    # The next event publishes the whole snapshot again. Never drop a durable write.
    print("Dashboard still locked. Deferring this display refresh.", file=sys.stderr, flush=True)


def main():
    # Keep the already registered experiment sources byte-identical across recovery.
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(f"Lab progress retry wrapper SHA256 {digest}", flush=True)
    original = run_websearch.atomic_json
    try:
        run_websearch.atomic_json = publish
        run_linked_fresh.main()
    finally:
        run_websearch.atomic_json = original


if __name__ == "__main__":
    main()
