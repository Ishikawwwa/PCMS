"""Generate the full-catalog JSONL using the released WebShop document format."""

import json
from pathlib import Path

from web_agent_site.engine.engine import load_products
from web_agent_site.utils import DEFAULT_FILE_PATH


root = Path(__file__).parent
target = root / "search_engine/resources/documents.jsonl"
partial = target.with_suffix(".partial")
products, *_ = load_products(filepath=DEFAULT_FILE_PATH)
with partial.open("w", encoding="utf-8") as file:
    for product in products:
        options = ", and ".join(f"{key}: {', '.join(values)}" for key, values in product["options"].items())
        text = " ".join((product["Title"], product["Description"], product["BulletPoints"][0], options))
        json.dump({"id": product["asin"], "contents": text.lower(), "product": product}, file)
        file.write("\n")
partial.replace(target)
print(f"Prepared {len(products):,} catalog documents", flush=True)
