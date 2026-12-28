"""Transport compatibility for the released WebShop keyword routes."""

import re
from urllib.parse import quote, unquote_plus, urlsplit, urlunsplit


KEYWORD_SEGMENT = {"search_results": 3, "item_page": 4, "item_sub_page": 4}


def escape_keyword_slashes(url):
    """Use WebShop's keyword-list form to carry slashes through Flask's path converter."""
    split = urlsplit(url)
    segments = split.path.split("/")
    index = KEYWORD_SEGMENT.get(segments[1] if len(segments) > 1 else "")
    if index is None or index >= len(segments) or not re.search(r"%2f", segments[index], re.I):
        return url
    keyword = unquote_plus(segments[index])
    encoded = repr([keyword]).replace("/", r"\x2f")
    segments[index] = quote(encoded, safe="")
    return urlunsplit(split._replace(path="/".join(segments)))
