"""A small made-up web for benchmark tasks that search (#163).

It answers as a SearXNG instance at SEARCH_URL does, and serves its pages at
their URLs; any other URL is a 404. Nothing leaves the machine, and the pages
are about things that do not exist, so a model cannot know the answer
without searching, and a URL it makes up finds nothing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import httpx

SEARCH_URL = "http://searxng.bench"

_WORD = re.compile(r"[a-z0-9]{3,}")


@dataclass(frozen=True)
class Page:
    url: str
    title: str
    snippet: str  # what the search result shows
    text: str  # the page itself


@dataclass(frozen=True)
class FakeWeb:
    pages: tuple[Page, ...]

    def search(self, query: str) -> list[Page]:
        """The pages that hold any word of the query, in their order."""
        words = set(_WORD.findall(query.lower()))
        return [
            page
            for page in self.pages
            if words & set(_WORD.findall(f"{page.title} {page.text}".lower()))
        ]

    def knows(self, url: str) -> bool:
        return url.rstrip("/") in {page.url.rstrip("/") for page in self.pages}

    def handle(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url.copy_with(query=None, fragment=None))
        if url == f"{SEARCH_URL}/search":
            if request.url.params.get("format") != "json":
                return httpx.Response(403)
            query = request.url.params.get("q", "")
            results = [
                {"title": page.title, "url": page.url, "content": page.snippet}
                for page in self.search(query)
            ]
            return httpx.Response(200, json={"query": query, "results": results})
        for page in self.pages:
            if url.rstrip("/") == page.url.rstrip("/"):
                html = f"<html><head><title>{page.title}</title></head><body>"
                html += "".join(f"<p>{line}</p>" for line in page.text.split("\n"))
                return httpx.Response(
                    200,
                    text=html + "</body></html>",
                    headers={"content-type": "text/html; charset=utf-8"},
                )
        return httpx.Response(404, text="Not found")

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)


_URL = re.compile(r"https?://[^\s<>()\[\]`'\"*]+")


def urls_in(text: str) -> list[str]:
    return [url.rstrip(".,;:!?") for url in _URL.findall(text)]
