"""What a company says about itself: the short description on its own website.

Most websites carry one or two sentences for search engines, which visitors do not see. We read
only those, from the first page. The website sees that somebody visits it, as in a browser.
"""

from html.parser import HTMLParser
import os
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import certifi

from .wikipedia import USER_AGENT

TIMEOUT = 5  # seconds
MOST_BYTES = 300_000  # the description is near the top
SHORTEST = 40  # characters. Shorter texts are mostly just the name
FIELDS = ("description", "og:description", "twitter:description")


class _Descriptions(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.found: dict[str, str] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "meta":
            values = dict(attrs)
            name = (values.get("name") or values.get("property") or "").lower()
            if name in FIELDS:
                self.found.setdefault(name, " ".join((values.get("content") or "").split()))


def read_description(page: str) -> str:
    """The longest of the descriptions in the page, or ""."""
    parser = _Descriptions()
    parser.feed(page)
    longest = max(parser.found.values(), key=len, default="")
    return longest if len(longest) >= SHORTEST else ""


def describe_website(address: str) -> str:
    """The description of the company, or "" if the website has none or does not answer."""
    if urlsplit(address).scheme not in ("http", "https"):
        return ""
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    try:
        request = Request(address, headers={"User-Agent": USER_AGENT})
        with urlopen(request, timeout=TIMEOUT) as reply:
            page = reply.read(MOST_BYTES).decode("utf-8", errors="replace")
        return read_description(page)
    except (OSError, ValueError):  # also a wrong address
        return ""
