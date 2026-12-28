"""Verify that the released WebShop search index covers the full catalog."""

import sys

from pyserini.search.lucene import LuceneSearcher


path, expected = sys.argv[1:]
searcher = LuceneSearcher(path)
try:
    if searcher.num_docs != int(expected):
        raise SystemExit(f"Indexed {searcher.num_docs:,} documents, expected {int(expected):,}")
    print(f"Verified the index contains all {searcher.num_docs:,} nonempty catalog documents.", flush=True)
finally:
    searcher.close()
