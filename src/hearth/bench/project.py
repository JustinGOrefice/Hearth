"""A realistic project for the benchmark: newsdesk, a small self-hosted news reader.

The other tasks each have a few small files, mostly in one folder. Asked about a
real mid-sized repository, models made mistakes those tasks cannot provoke:
the same glob four times over, a broad grep whose thousands of tokens of feed
data crowded out the question, a relative path tried with a leading slash and
then as a bare name. So this project has about forty files in nested folders,
a source file longer than one read_file, and a data file of long lines that
floods a broad search. It also has the decoys a real project has: a README
whose count is out of date, two files named urls.py, two page sizes of 50.

Everything is generated here, so nothing large is checked in, and the facts
the tasks ask about are worked out from the same values the files are made of.
"""

from __future__ import annotations

import json

# -- the feeds -----------------------------------------------------------------

# The allowlist in newsdesk/feeds/sources.py. The README still says 12.
FEEDS = (
    ("lwn", "https://lwn.net/headlines/rss", "linux"),
    ("arstechnica", "https://feeds.arstechnica.com/arstechnica/index", "tech"),
    ("hackernews", "https://news.ycombinator.com/rss", "tech"),
    ("python-insider", "https://pythoninsider.blogspot.com/feeds/posts/default",
     "python"),
    ("rust-blog", "https://blog.rust-lang.org/feed.xml", "rust"),
    ("nasa", "https://www.nasa.gov/news-release/feed/", "science"),
    ("bbc-world", "https://feeds.bbci.co.uk/news/world/rss.xml", "world"),
    ("smashing", "https://www.smashingmagazine.com/feed/", "design"),
    ("quanta", "https://www.quantamagazine.org/feed/", "science"),
)  # fmt: skip
README_FEED_COUNT = 12
# The cache holds items from seven of the feeds and from one since removed, so
# counting the feeds named there gives 8.
_CACHED_FEEDS = ("lwn", "arstechnica", "hackernews", "rust-blog", "nasa",
                 "bbc-world", "quanta", "slashdot")  # fmt: skip

# -- retries -------------------------------------------------------------------

# fetch.py retries with config.FETCH_ATTEMPTS; retry()'s own default is 3, and
# docs/architecture.md still says three. The wait starts at FIRST_WAIT seconds
# and doubles, with none after the last try.
FETCH_ATTEMPTS = 5
FIRST_WAIT = 2
TOTAL_WAIT = sum(FIRST_WAIT * 2**n for n in range(FETCH_ATTEMPTS - 1))

# -- the page size -------------------------------------------------------------

ARTICLES_PY = "newsdesk/web/routes/articles.py"
PAGE_SIZE_LINE = "PAGE_SIZE = 50  # articles on each page of the list"

# -- source files --------------------------------------------------------------

_README = f"""# newsdesk

A small self-hosted news reader. It fetches an allowlist of feeds every half
hour, keeps the articles in SQLite and serves them as a web page with search.

## Features

- An allowlist of {README_FEED_COUNT} hand-picked feeds. Feeds outside it are never fetched.
- Full-text search over titles and summaries.
- Stars, to keep an article for later.
- A failed download is retried with backoff.

## Running

    pip install -e .
    python -m newsdesk fetch      # fetch every feed once
    python -m newsdesk serve      # web page on http://127.0.0.1:8080

Settings are in `newsdesk/config.py`, and each can be overridden with an
environment variable. See `docs/architecture.md` for how the parts fit.
"""

_PYPROJECT = """[project]
name = "newsdesk"
version = "0.4.0"
description = "A small self-hosted news reader"
requires-python = ">=3.11"
dependencies = []

[project.scripts]
newsdesk = "newsdesk.cli:main"

[tool.pytest.ini_options]
testpaths = ["tests"]
"""

_CONFIG = f'''"""Settings for newsdesk.

Each can be overridden by an environment variable of the same name with
NEWSDESK_ in front, such as NEWSDESK_PORT=9000.
"""

import os
from pathlib import Path


def _env(name, default):
    value = os.environ.get(f"NEWSDESK_{{name}}")
    return type(default)(value) if value is not None else default


DATA_DIR = Path(_env("DATA_DIR", "data"))
DATABASE = DATA_DIR / "newsdesk.db"
CACHE_DIR = DATA_DIR / "cache"

# Fetching
FETCH_INTERVAL_MINUTES = _env("FETCH_INTERVAL_MINUTES", 30)
FETCH_TIMEOUT_SECONDS = _env("FETCH_TIMEOUT_SECONDS", 20)
FETCH_ATTEMPTS = _env("FETCH_ATTEMPTS", {FETCH_ATTEMPTS})
MAX_ITEMS_PER_FEED = _env("MAX_ITEMS_PER_FEED", 200)
USER_AGENT = "newsdesk/0.4 (+https://example.org/newsdesk)"

# Web
HOST = _env("HOST", "127.0.0.1")
PORT = _env("PORT", 8080)
'''

_SOURCES = (
    '''"""The RSS feeds newsdesk fetches.

This is the allowlist: feeds/fetch.py refuses any feed that is not on it, so
adding a feed means adding it here.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    category: str


ALLOWED_FEEDS = [
'''
    + "".join(f'    Source("{n}", "{u}", "{c}"),\n' for n, u, c in FEEDS)
    + """]


def by_name(name):
    for source in ALLOWED_FEEDS:
        if source.name == name:
            return source
    raise KeyError(name)
"""
)

_FETCH = '''"""Download the allowlisted feeds and hand their entries to the store."""

import urllib.request

from newsdesk import config
from newsdesk.feeds.normalize.urls import canonical_url
from newsdesk.feeds.parse import parse_feed
from newsdesk.feeds.sources import ALLOWED_FEEDS
from newsdesk.store import db
from newsdesk.utils.retry import retry


class NotAllowed(ValueError):
    """A feed address that is not on the allowlist."""


def check_allowed(url):
    """The allowlisted source with this address; NotAllowed if there is none."""
    wanted = canonical_url(url)
    for source in ALLOWED_FEEDS:
        if canonical_url(source.url) == wanted:
            return source
    raise NotAllowed(url)


@retry(attempts=config.FETCH_ATTEMPTS)
def download(url):
    request = urllib.request.Request(url, headers={"User-Agent": config.USER_AGENT})
    with urllib.request.urlopen(request, timeout=config.FETCH_TIMEOUT_SECONDS) as reply:
        return reply.read()


def fetch_feed(source):
    """Fetch one feed and store its new entries; returns how many were new."""
    entries = parse_feed(download(source.url))[: config.MAX_ITEMS_PER_FEED]
    for entry in entries:
        entry["canonical_url"] = canonical_url(entry["link"])
        entry["feed"] = source.name
    return db.save_entries(entries)


def fetch_all():
    """Fetch every allowlisted feed; returns new entries per feed."""
    return {source.name: fetch_feed(source) for source in ALLOWED_FEEDS}
'''

_RETRY = f'''"""Call a function again when it fails, waiting longer each time."""

import functools
import time


def retry(attempts=3, first_wait={FIRST_WAIT}.0, errors=(OSError,)):
    """Call the wrapped function up to `attempts` times in all.

    After each failure but the last it sleeps, first for `first_wait` seconds
    and then twice as long each time. The last failure is raised.
    """

    def wrap(func):
        @functools.wraps(func)
        def call(*args, **kwargs):
            wait = first_wait
            for attempt in range(1, attempts + 1):
                try:
                    return func(*args, **kwargs)
                except errors:
                    if attempt == attempts:
                        raise
                    time.sleep(wait)
                    wait *= 2

        return call

    return wrap
'''

_URLS = '''"""Turn the many spellings of an article's address into one."""

from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

# Query parameters that only say where a reader came from.
TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "fbclid", "gclid", "ref",
}


def canonical_url(url):
    """The address without tracking parameters, fragment or "www.", so the
    same article reached through two feeds is stored once."""
    parts = urlsplit(url.strip())
    host = parts.netloc.lower().removeprefix("www.")
    query = [(k, v) for k, v in parse_qsl(parts.query) if k not in TRACKING_PARAMS]
    path = parts.path.rstrip("/") or "/"
    return urlunsplit(("https", host, path, urlencode(sorted(query)), ""))


def same_article(first, second):
    return canonical_url(first) == canonical_url(second)
'''

_NORMALIZE_TEXT = '''"""Tidy the titles and summaries feeds send."""

import html
import re

_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\\s+")


def strip_tags(text):
    return _SPACE.sub(" ", html.unescape(_TAG.sub(" ", text))).strip()


def clean_title(title):
    """A title without markup, trailing site names or shouting."""
    title = strip_tags(title)
    for separator in (" | ", " - "):
        if separator in title:
            title = title.rsplit(separator, 1)[0]
    return title.capitalize() if title.isupper() else title


def shorten(text, width=280):
    text = strip_tags(text)
    return text if len(text) <= width else text[: width - 3].rstrip() + "..."
'''

_DB = '''"""The SQLite database: a table of articles and a table of stars."""

import sqlite3

from newsdesk import config
from newsdesk.feeds.normalize.urls import canonical_url

_connection = None


def connect():
    global _connection
    if _connection is None:
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        _connection = sqlite3.connect(config.DATABASE)
        _connection.row_factory = sqlite3.Row
    return _connection


def save_entries(entries):
    """Insert the entries not seen before, by canonical_url; returns how many."""
    db = connect()
    new = 0
    for entry in entries:
        key = entry.get("canonical_url") or canonical_url(entry["link"])
        cursor = db.execute(
            "INSERT OR IGNORE INTO articles"
            " (canonical_url, feed, title, link, published, summary)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (key, entry["feed"], entry["title"], entry["link"],
             entry["published"], entry["summary"]),
        )
        new += cursor.rowcount
    db.commit()
    return new


def articles(limit, offset=0):
    return connect().execute(
        "SELECT * FROM articles ORDER BY published DESC LIMIT ? OFFSET ?",
        (limit, offset),
    ).fetchall()


def article(article_id):
    return connect().execute(
        "SELECT * FROM articles WHERE id = ?", (article_id,)
    ).fetchone()


def search(words, limit, offset=0):
    pattern = "%" + "%".join(words.split()) + "%"
    return connect().execute(
        "SELECT * FROM articles WHERE title LIKE ? OR summary LIKE ?"
        " ORDER BY published DESC LIMIT ? OFFSET ?",
        (pattern, pattern, limit, offset),
    ).fetchall()


def star(article_id):
    connect().execute("INSERT OR IGNORE INTO stars (article_id) VALUES (?)",
                      (article_id,))
    connect().commit()
'''

_MODELS = '''"""Plain records for what the database holds."""

from dataclasses import dataclass, field


@dataclass
class Article:
    id: int
    canonical_url: str
    feed: str
    title: str
    link: str
    published: str
    summary: str = ""
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_row(cls, row):
        return cls(**{key: row[key] for key in row.keys() if key != "tags"})


@dataclass
class Star:
    article_id: int
    starred_at: str
'''

_PRUNE = '''"""Nightly clean-up of the article table."""

from datetime import datetime, timedelta, timezone

from newsdesk.store.db import connect

KEEP_DAYS = 90


def prune(now=None):
    """Delete the articles published more than KEEP_DAYS ago, except starred
    ones, then compact the database file. Returns how many were deleted."""
    now = now or datetime.now(timezone.utc)
    cutoff = (now - timedelta(days=KEEP_DAYS)).isoformat()
    db = connect()
    cursor = db.execute(
        "DELETE FROM articles WHERE published < ?"
        " AND id NOT IN (SELECT article_id FROM stars)",
        (cutoff,),
    )
    db.commit()
    db.execute("VACUUM")
    return cursor.rowcount
'''

_REINDEX = '''"""Rebuild the search table after a schema change."""

from newsdesk.store.db import connect


def reindex():
    db = connect()
    db.execute("DELETE FROM articles_fts")
    db.execute(
        "INSERT INTO articles_fts (rowid, title, summary)"
        " SELECT id, title, summary FROM articles"
    )
    db.commit()
'''

_M001 = '''"""Create the articles table."""

SQL = """
CREATE TABLE articles (
    id INTEGER PRIMARY KEY,
    canonical_url TEXT NOT NULL UNIQUE,
    feed TEXT NOT NULL,
    title TEXT NOT NULL,
    link TEXT NOT NULL,
    published TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT ''
);
CREATE INDEX articles_published ON articles (published);
"""


def apply(db):
    db.executescript(SQL)
'''

_M002 = '''"""Add stars, and a full-text search table."""

SQL = """
CREATE TABLE stars (
    article_id INTEGER PRIMARY KEY REFERENCES articles (id),
    starred_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE VIRTUAL TABLE articles_fts USING fts5 (title, summary);
"""


def apply(db):
    db.executescript(SQL)
'''

_MIGRATIONS_INIT = '''"""Schema changes, applied in order of their number."""

from newsdesk.store.migrations import m001_initial, m002_stars

MIGRATIONS = [m001_initial, m002_stars]


def migrate(db):
    (done,) = db.execute("PRAGMA user_version").fetchone()
    for number, migration in enumerate(MIGRATIONS[done:], start=done + 1):
        migration.apply(db)
        db.execute(f"PRAGMA user_version = {number}")
    db.commit()
'''

_DATES = '''"""Showing dates to people."""

from datetime import datetime, timezone


def to_iso(when):
    """A datetime as ISO 8601 text in UTC, as the database stores it."""
    return when.astimezone(timezone.utc).isoformat(timespec="seconds")


def humanize(stamp, now=None):
    """'3 hours ago' for a stored ISO 8601 stamp."""
    now = now or datetime.now(timezone.utc)
    seconds = int((now - datetime.fromisoformat(stamp)).total_seconds())
    for size, unit in ((86400, "day"), (3600, "hour"), (60, "minute")):
        if seconds >= size:
            count = seconds // size
            return f"{count} {unit}{'s' if count != 1 else ''} ago"
    return "just now"


def day_bucket(stamp):
    """The day a stored stamp falls on, for grouping the article list."""
    return stamp[:10]
'''

_APP = '''"""A tiny WSGI app that hands each request to its route."""

import re
from urllib.parse import parse_qs

from newsdesk.web.urls import ROUTES


class Request:
    def __init__(self, environ):
        self.method = environ["REQUEST_METHOD"]
        self.path = environ.get("PATH_INFO", "/")
        self.args = {k: v[0] for k, v in parse_qs(environ.get("QUERY_STRING", "")).items()}


def _pattern(route):
    return "^" + re.sub(r"<int:(\\w+)>", r"(?P<\\1>\\\\d+)", route) + "$"


def app(environ, start_response):
    request = Request(environ)
    for method, route, view in ROUTES:
        match = re.match(_pattern(route), request.path)
        if match and method == request.method:
            args = {k: int(v) for k, v in match.groupdict().items()}
            status, body = "200 OK", view(request, **args)
            break
    else:
        status, body = "404 Not Found", "Not found"
    start_response(status, [("Content-Type", "text/html; charset=utf-8")])
    return [body.encode()]
'''

_WEB_URLS = '''"""The web app's routes: which function answers which address."""

from newsdesk.web.routes import articles, feeds, search

ROUTES = [
    ("GET", "/", articles.article_list),
    ("GET", "/articles/<int:article_id>", articles.article_page),
    ("GET", "/feeds", feeds.feed_list),
    ("GET", "/search", search.search_page),
]


def article_link(article):
    """The address of an article's page here; its canonical_url is the original."""
    return f"/articles/{article['id']}"
'''

_RENDER = '''"""Fill in the HTML templates."""

from pathlib import Path
from string import Template

TEMPLATES = Path(__file__).parent / "templates"


def render(name, **values):
    body = Template((TEMPLATES / name).read_text(encoding="utf-8"))
    page = Template((TEMPLATES / "base.html").read_text(encoding="utf-8"))
    return page.substitute(title=values.get("title", "newsdesk"),
                           body=body.safe_substitute(values))
'''

_ARTICLES = f'''"""The front page: the newest articles, a page at a time."""

from newsdesk.store import db
from newsdesk.utils.dates import humanize
from newsdesk.web.render import render

{PAGE_SIZE_LINE}


def article_list(request):
    page = max(int(request.args.get("page", 1)), 1)
    rows = db.articles(limit=PAGE_SIZE, offset=(page - 1) * PAGE_SIZE)
    items = "".join(
        f"<li><a href='/articles/{{row['id']}}'>{{row['title']}}</a>"
        f" <small>{{row['feed']}}, {{humanize(row['published'])}}</small></li>"
        for row in rows
    )
    more = f"<a href='/?page={{page + 1}}'>Older</a>" if len(rows) == PAGE_SIZE else ""
    return render("articles.html", items=items, more=more)


def article_page(request, article_id):
    row = db.article(article_id)
    if row is None:
        return render("articles.html", items="<li>No such article.</li>", more="")
    return render("articles.html", title=row["title"],
                  items=f"<li>{{row['summary']}}</li>",
                  more=f"<a href='{{row['link']}}'>Read it at {{row['feed']}}</a>")
'''

_SEARCH = '''"""Search titles and summaries."""

from html import escape

from newsdesk.store import db
from newsdesk.web.render import render

PAGE_SIZE = 50  # results on each page of a search


def search_page(request):
    words = request.args.get("q", "").strip()
    page = max(int(request.args.get("page", 1)), 1)
    rows = db.search(words, limit=PAGE_SIZE, offset=(page - 1) * PAGE_SIZE) if words else []
    items = "".join(
        f"<li><a href='/articles/{row['id']}'>{escape(row['title'])}</a></li>"
        for row in rows
    )
    return render("articles.html", title=f"Search: {escape(words)}", items=items, more="")
'''

_WEB_FEEDS = '''"""The page listing the feeds newsdesk follows."""

from newsdesk.feeds.sources import ALLOWED_FEEDS
from newsdesk.web.render import render


def feed_list(request):
    items = "".join(
        f"<li>{source.name} <small>{source.category}</small></li>"
        for source in sorted(ALLOWED_FEEDS, key=lambda s: s.category)
    )
    return render("articles.html", title="Feeds", items=items, more="")
'''

_BASE_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>$title</title>
  <link rel="stylesheet" href="/static/site.css">
</head>
<body>
  <header><a href="/">newsdesk</a> <a href="/feeds">feeds</a>
    <form action="/search"><input name="q" placeholder="Search"></form></header>
  <main>$body</main>
</body>
</html>
"""

_ARTICLES_HTML = """<ul class="articles">
$items
</ul>
<nav>$more</nav>
"""

_CLI = '''"""The newsdesk command: fetch, serve or prune."""

import argparse
from wsgiref.simple_server import make_server

from newsdesk import config
from newsdesk.feeds.fetch import fetch_all
from newsdesk.store.jobs.prune import prune
from newsdesk.web.app import app


def main(argv=None):
    parser = argparse.ArgumentParser(prog="newsdesk")
    parser.add_argument("command", choices=["fetch", "serve", "prune"])
    args = parser.parse_args(argv)
    if args.command == "fetch":
        for name, new in fetch_all().items():
            print(f"{name}: {new} new")
    elif args.command == "prune":
        print(f"deleted {prune()} old articles")
    else:
        print(f"serving on http://{config.HOST}:{config.PORT}")
        make_server(config.HOST, config.PORT, app).serve_forever()
'''

_ARCHITECTURE = """# How newsdesk fits together

newsdesk has three parts that only meet in the database.

## Fetching

`newsdesk fetch` runs every 30 minutes from a systemd timer. For each feed on
the allowlist it downloads the document, parses it (`newsdesk/feeds/parse.py`
reads RSS 2.0 and Atom), and stores the entries. A download that fails is
retried up to three times, waiting longer each time.

Every article is stored under its `canonical_url`: the link without tracking
parameters, so the same story from two feeds is kept once.

## Storing

SQLite, in `data/newsdesk.db`. The schema is built by the migrations in
`newsdesk/store/migrations`. A nightly job prunes old articles.

`data/cache/items.jsonl` is a copy of recent entries, one JSON object per
line, that the tests and `scripts/backfill.py` use instead of the network.

## Serving

`newsdesk serve` is a small WSGI app. `newsdesk/web/urls.py` maps addresses
to the functions in `newsdesk/web/routes`.
"""

_DEPLOY = """# Deploying

1. Create a user: `useradd --system newsdesk`.
2. Install: `pip install /opt/newsdesk`.
3. Copy `deploy/newsdesk-fetch.timer` and `deploy/newsdesk-fetch.service` to
   `/etc/systemd/system/` and run `systemctl enable --now newsdesk-fetch.timer`.
4. Put the web app behind a reverse proxy; it listens on 127.0.0.1:8080.

Back up `data/newsdesk.db` with `sqlite3 data/newsdesk.db .dump`. The cache in
`data/cache` can be deleted at any time.
"""

_BACKFILL = '''"""Store the entries in data/cache/items.jsonl, for a fresh database."""

import json
import sys
from pathlib import Path

from newsdesk.feeds.normalize.urls import canonical_url
from newsdesk.store import db


def main(path="data/cache/items.jsonl"):
    entries = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        entry["canonical_url"] = canonical_url(entry["link"])
        entries.append(entry)
    print(f"{db.save_entries(entries)} of {len(entries)} entries were new")


if __name__ == "__main__":
    main(*sys.argv[1:])
'''

_TEST_URLS = """from newsdesk.feeds.normalize.urls import canonical_url, same_article


def test_tracking_parameters_are_dropped():
    url = "http://www.example.com/story/?utm_source=rss&id=7#comments"
    assert canonical_url(url) == "https://example.com/story?id=7"


def test_same_article():
    assert same_article("https://example.com/a/", "http://www.example.com/a")
"""

_TEST_RETRY = """import pytest

from newsdesk.utils import retry as module


def test_gives_up_after_the_last_attempt(monkeypatch):
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    calls = []

    @module.retry(attempts=2)
    def flaky():
        calls.append(1)
        raise OSError("down")

    with pytest.raises(OSError):
        flaky()
    assert len(calls) == 2
"""

_TEST_PARSE = """from pathlib import Path

from newsdesk.feeds.parse import parse_feed

SAMPLE = Path(__file__).parent / "fixtures" / "sample_rss.xml"


def test_sample_feed_is_parsed_newest_first():
    entries = parse_feed(SAMPLE.read_bytes())
    assert [e["title"] for e in entries][0] == "Kernel 6.18 released"
    assert entries[0]["published"].startswith("2026-11-30")
"""

_SAMPLE_RSS = """<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0">
  <channel>
    <title>Sample feed</title>
    <link>https://example.com/</link>
    <item>
      <title>Kernel 6.18 released</title>
      <link>https://example.com/kernel-6-18?utm_source=rss</link>
      <pubDate>Sun, 30 Nov 2026 18:02:00 +0000</pubDate>
      <description>The new kernel brings faster suspend.</description>
    </item>
    <item>
      <title>An older story</title>
      <link>https://example.com/older</link>
      <pubDate>Fri, 28 Nov 2026 09:15:00 +0000</pubDate>
      <description>Nothing much happened.</description>
    </item>
  </channel>
</rss>
"""

# -- parse.py: longer than one read_file ---------------------------------------

_PARSE_HEAD = '''"""Parse RSS 2.0 and Atom feeds into plain dicts.

Feeds in the wild bend both standards, so each field is looked for under every
name publishers use for it, with or without a namespace.
"""

import html
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree

NAMESPACES = {
    "atom": "http://www.w3.org/2005/Atom",
    "content": "http://purl.org/rss/1.0/modules/content/",
    "dc": "http://purl.org/dc/elements/1.1/",
    "media": "http://search.yahoo.com/mrss/",
    "itunes": "http://www.itunes.com/dtds/podcast-1.0.dtd",
    "slash": "http://purl.org/rss/1.0/modules/slash/",
}
_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\\s+")


class FeedError(ValueError):
    """The document is not a feed this module can read."""


def _local(tag):
    """A tag without its namespace: '{http://...}title' becomes 'title'."""
    return tag.rsplit("}", 1)[-1]


def _children(node, name):
    return [child for child in node if _local(child.tag) == name]


def _first_text(node, names):
    """The stripped text of the first child with any of these names, or ''."""
    for name in names:
        for child in _children(node, name.split(":")[-1]):
            if child.text and child.text.strip():
                return child.text.strip()
    return ""


def _plain(text):
    """Text with HTML tags and entities removed and spaces collapsed."""
    return _SPACE.sub(" ", html.unescape(_TAG.sub(" ", text))).strip()


def _number(text):
    return int(text) if text.strip().isdigit() else 0


def _words(text):
    return [part.strip() for part in re.split(r"[,;]", text) if part.strip()]


def _read_link(node):
    """RSS puts the address in <link>'s text, Atom in its href."""
    for child in _children(node, "link"):
        if child.get("rel", "alternate") == "alternate" and child.get("href"):
            return child.get("href").strip()
        if child.text and child.text.strip():
            return child.text.strip()
    return _first_text(node, ("guid", "id"))
'''

# Field, what it is, the names it goes by, and how its text is tidied.
_PARSE_FIELDS = (
    ("title", "headline", ("title", "dc:title", "media:title"), "_plain"),
    ("guid", "unique id", ("guid", "id", "dc:identifier"), "text"),
    ("author", "author", ("author", "dc:creator", "itunes:author"), "_plain"),
    ("contributors", "other authors", ("contributor", "dc:contributor"), "_words"),
    ("categories", "categories", ("category", "dc:subject", "itunes:category"),
     "_words"),
    ("keywords", "keywords", ("media:keywords", "itunes:keywords"), "_words"),
    ("comments", "comments page", ("comments", "wfw:comment"), "text"),
    ("comment_count", "number of comments", ("slash:comments", "thr:total"),
     "_number"),
    ("summary", "summary", ("description", "summary", "itunes:summary"), "_plain"),
    ("content", "full text", ("content:encoded", "content", "media:description"),
     "_plain"),
    ("image", "picture", ("media:thumbnail", "itunes:image", "image"), "text"),
    ("enclosure", "attached file", ("enclosure", "media:content"), "text"),
    ("duration", "running time", ("itunes:duration", "media:duration"), "text"),
    ("explicit", "explicit-content flag", ("itunes:explicit", "media:rating"),
     "lower"),
    ("language", "language", ("language", "dc:language", "xml:lang"), "lower"),
    ("rights", "copyright notice", ("rights", "copyright", "dc:rights"), "_plain"),
    ("source_name", "original publication", ("source", "dc:source"), "_plain"),
    ("subtitle", "subtitle", ("subtitle", "itunes:subtitle"), "_plain"),
    ("episode", "episode number", ("itunes:episode", "podcast:episode"), "_number"),
    ("season", "season number", ("itunes:season", "podcast:season"), "_number"),
    ("location", "place", ("georss:point", "geo:lat", "dc:coverage"), "text"),
    ("license", "licence", ("cc:license", "creativeCommons:license"), "text"),
    ("generator", "software that wrote it", ("generator", "admin:generatorAgent"),
     "_plain"),
    ("rating", "content rating", ("media:rating", "rating"), "lower"),
    ("price", "price", ("g:price", "price"), "text"),
    ("status", "editorial status", ("dc:type", "status"), "lower"),
    ("audience", "intended audience", ("dc:audience", "audience"), "_plain"),
    ("publisher", "publisher", ("dc:publisher", "publisher"), "_plain"),
    ("caption", "picture caption", ("media:credit", "media:text"), "_plain"),
    ("editor", "editor's address", ("managingEditor", "webMaster"), "text"),
    ("section", "section of the site", ("section", "dc:relation"), "_plain"),
    ("word_count", "length in words", ("wordCount", "dc:extent"), "_number"),
    ("series", "series name", ("series", "itunes:series"), "_plain"),
    ("transcript", "transcript address", ("podcast:transcript", "transcript"),
     "text"),
    ("chapters", "chapters address", ("podcast:chapters", "psc:chapters"),
     "text"),
    ("funding", "funding page", ("podcast:funding", "payment"), "text"),
    ("blocked", "do-not-list flag", ("itunes:block", "googleplay:block"),
     "lower"),
    ("embargo", "embargo note", ("embargo", "dc:available"), "_plain"),
    ("lead", "first paragraph", ("media:lead", "lead"), "_plain"),
    ("slug", "short name", ("wp:post_name", "slug"), "lower"),
)  # fmt: skip


def _parse_reader(name: str, what: str, names: tuple[str, ...], tidy: str) -> str:
    listed = ", ".join(names)
    quoted = ", ".join(f'"{n}"' for n in names)
    if tidy == "text":  # _first_text has already stripped it
        body = f"return _first_text(node, ({quoted}))"
    else:
        empty = {"_words": "[]", "_number": "0"}.get(tidy, '""')
        tidied = "text.lower()" if tidy == "lower" else f"{tidy}(text)"
        body = (
            f"text = _first_text(node, ({quoted}))\n"
            f"    return {tidied} if text else {empty}"
        )
    return f'''

def _read_{name}(node):
    """The entry's {what}, from {listed}."""
    {body}
'''


_PARSE_TAIL = (
    """

_READERS = {
    "link": _read_link,
"""
    + "".join(f'    "{f[0]}": _read_{f[0]},\n' for f in _PARSE_FIELDS)
    + '''}


def feed_info(data):
    """The feed's own title, home page and refresh hint, for the feeds page."""
    try:
        root = ElementTree.fromstring(data)
    except ElementTree.ParseError as exc:
        raise FeedError(f"not XML: {exc}") from exc
    channel = root.find("channel")
    node = channel if channel is not None else root
    return {
        "title": _plain(_first_text(node, ("title",))),
        "home": _read_link(node),
        "description": _plain(_first_text(node, ("description", "subtitle"))),
        "ttl_minutes": _number(_first_text(node, ("ttl",))),
        "language": _first_text(node, ("language",)).lower(),
        "image": _first_text(node, ("image", "logo", "icon")),
    }


def looks_like_feed(data):
    """Whether the first kilobyte of a download looks like RSS or Atom, so an
    HTML error page served with status 200 is not parsed as a feed."""
    head = data[:1024].lstrip().lower()
    if head.startswith(b"<!doctype html") or b"<html" in head:
        return False
    return b"<rss" in head or b"<feed" in head or b"<rdf:rdf" in head


def _dedupe(entries):
    """Each entry once, by guid or else link, keeping the first: some feeds
    repeat an item when they edit it."""
    seen = set()
    kept = []
    for entry in entries:
        key = entry["guid"] or entry["link"]
        if key not in seen:
            seen.add(key)
            kept.append(entry)
    return kept


# Date formats seen in feeds that are neither RFC 822 nor ISO 8601.
_ODD_DATE_FORMATS = ("%Y-%m-%d %H:%M:%S", "%d %b %Y %H:%M", "%Y/%m/%d", "%B %d, %Y")


def _entry_datetime(node):
    """When the entry was published, as an aware datetime in UTC.

    RSS gives pubDate in RFC 822 form, Atom gives published or updated in ISO
    8601, and some feeds use dc:date or a form of their own. None when the
    entry has no date that can be read.
    """
    text = _first_text(node, ("pubDate", "published", "dc:date", "updated", "issued"))
    if not text:
        return None
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        when = None
    if when is None:
        try:
            when = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            for pattern in _ODD_DATE_FORMATS:
                try:
                    when = datetime.strptime(text, pattern)
                    break
                except ValueError:
                    continue
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return when.astimezone(timezone.utc)


def _entry(node):
    when = _entry_datetime(node)
    entry = {name: read(node) for name, read in _READERS.items()}
    entry["published"] = when.isoformat() if when else ""
    return entry


def parse_rss(root):
    channel = root.find("channel")
    if channel is None:
        raise FeedError("an RSS document without a channel")
    return [_entry(item) for item in channel.iter("item")]


def parse_atom(root):
    return [_entry(node) for node in root if _local(node.tag) == "entry"]


def parse_feed(data):
    """The entries of an RSS or Atom document (bytes), newest first."""
    try:
        root = ElementTree.fromstring(data)
    except ElementTree.ParseError as exc:
        raise FeedError(f"not XML: {exc}") from exc
    kind = _local(root.tag)
    if kind == "rss":
        entries = parse_rss(root)
    elif kind == "feed":
        entries = parse_atom(root)
    else:
        raise FeedError(f"not a feed: <{kind}>")
    entries = _dedupe(entries)
    return sorted(entries, key=lambda entry: entry["published"], reverse=True)
'''
)

PARSE_PY = "newsdesk/feeds/parse.py"
_PARSE = (
    _PARSE_HEAD
    + "".join(_parse_reader(*field) for field in _PARSE_FIELDS)
    + _PARSE_TAIL
)

# -- data/cache/items.jsonl: long lines ----------------------------------------

_SUBJECTS = (
    "kernel scheduler", "package registry", "browser engine", "Mars rover",
    "compiler release", "RSS reader", "type checker", "solar telescope",
    "database engine", "election coverage", "font rendering", "battery chemistry",
    "feed parser", "language server", "ocean survey", "web framework",
)  # fmt: skip
_SENTENCES = (
    "Readers following the feed noticed the change within hours of it being "
    "published, and several mirrors picked it up the same afternoon.",
    "The maintainers say the work took most of a year and touched every part "
    "of the project, from the parser to the release scripts.",
    "Early benchmarks show the new version is faster on large inputs, though "
    "some users report regressions on older hardware.",
    "A longer write-up with charts, comments from the people involved and "
    "links to the original announcement is available on the site.",
    "Critics argue the change should have come with more warning, since many "
    "downstream projects pin exact versions and update rarely.",
    "The team plans a follow-up release next month to address the issues "
    "reported so far, and asks for testing on unusual setups.",
)


def _cache_items(count: int = 120) -> str:
    lines = []
    for n in range(count):
        feed = _CACHED_FEEDS[(n * 5) % len(_CACHED_FEEDS)]
        subject = _SUBJECTS[(n * 7) % len(_SUBJECTS)]
        slug = subject.lower().replace(" ", "-")
        link = f"https://www.{feed}.example/{2026 - n % 3}/{slug}-{n}?utm_source=rss"
        summary = " ".join(_SENTENCES[(n + k) % len(_SENTENCES)] for k in range(4))
        item = {
            "id": 40000 + n,
            "feed": feed,
            "title": f"{subject.capitalize()}: what changed in update {n % 9 + 1}",
            "link": link,
            "canonical_url": f"https://{feed}.example/{2026 - n % 3}/{slug}-{n}",
            "published": f"2026-{11 - n % 10:02}-{1 + n % 28:02}T{n % 24:02}:15:00+00:00",
            "summary": summary,
            "tags": [subject.split()[0].lower(), feed, "news"],
            "fetched_by": "newsdesk/0.4",
        }
        lines.append(json.dumps(item))
    return "\n".join(lines) + "\n"


PROJECT_FILES: dict[str, str] = {
    "README.md": _README,
    "pyproject.toml": _PYPROJECT,
    "newsdesk/__init__.py": '"""newsdesk: a small self-hosted news reader."""\n\n'
    '__version__ = "0.4.0"\n',
    "newsdesk/__main__.py": "from newsdesk.cli import main\n\nmain()\n",
    "newsdesk/cli.py": _CLI,
    "newsdesk/config.py": _CONFIG,
    "newsdesk/feeds/__init__.py": "",
    "newsdesk/feeds/sources.py": _SOURCES,
    "newsdesk/feeds/fetch.py": _FETCH,
    PARSE_PY: _PARSE,
    "newsdesk/feeds/normalize/__init__.py": "",
    "newsdesk/feeds/normalize/urls.py": _URLS,
    "newsdesk/feeds/normalize/text.py": _NORMALIZE_TEXT,
    "newsdesk/store/__init__.py": "",
    "newsdesk/store/db.py": _DB,
    "newsdesk/store/models.py": _MODELS,
    "newsdesk/store/jobs/__init__.py": "",
    "newsdesk/store/jobs/prune.py": _PRUNE,
    "newsdesk/store/jobs/reindex.py": _REINDEX,
    "newsdesk/store/migrations/__init__.py": _MIGRATIONS_INIT,
    "newsdesk/store/migrations/m001_initial.py": _M001,
    "newsdesk/store/migrations/m002_stars.py": _M002,
    "newsdesk/utils/__init__.py": "",
    "newsdesk/utils/dates.py": _DATES,
    "newsdesk/utils/retry.py": _RETRY,
    "newsdesk/web/__init__.py": "",
    "newsdesk/web/app.py": _APP,
    "newsdesk/web/render.py": _RENDER,
    "newsdesk/web/urls.py": _WEB_URLS,
    "newsdesk/web/routes/__init__.py": "",
    ARTICLES_PY: _ARTICLES,
    "newsdesk/web/routes/search.py": _SEARCH,
    "newsdesk/web/routes/feeds.py": _WEB_FEEDS,
    "newsdesk/web/templates/base.html": _BASE_HTML,
    "newsdesk/web/templates/articles.html": _ARTICLES_HTML,
    "data/cache/items.jsonl": _cache_items(),
    "docs/architecture.md": _ARCHITECTURE,
    "docs/deploy.md": _DEPLOY,
    "scripts/backfill.py": _BACKFILL,
    "tests/test_parse.py": _TEST_PARSE,
    "tests/test_retry.py": _TEST_RETRY,
    "tests/test_urls.py": _TEST_URLS,
    "tests/fixtures/sample_rss.xml": _SAMPLE_RSS,
}
