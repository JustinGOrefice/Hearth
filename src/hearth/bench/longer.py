"""A larger copy of newsdesk, for tasks that fill the conversation budget (#137).

The `project-*` tasks need a file or two of newsdesk, so none comes near
HEARTH_CONTEXT_BUDGET, and the limits on conversation size could not be
measured (#37, #111). The two tasks on this copy need long files whole, and
need what they read early again at the end:

- reports.py has 42 report functions in about 1,500 lines. Documenting how
  many days each looks back takes every function's body: the number is in a
  timedelta, not in the name or docstring.
- atom.py and legacy_atom.py each read about twenty fields of an Atom entry,
  one function per field, in a different order. Which fields the old one keeps
  and the new one drops takes both files.

A model that searches well can shorten either, which is fine: the tasks are
there so that one that reads can be seen to run out of room. The rest of the
project is newsdesk as the other tasks have it, so their results stay
comparable.
"""

from __future__ import annotations

from .project import PROJECT_FILES

REPORTS_PY = "newsdesk/store/reports.py"
REPORTS_DOC = "docs/reports.md"
ATOM_PY = "newsdesk/feeds/atom.py"
LEGACY_ATOM_PY = "scripts/legacy_atom.py"

# -- reports.py ------------------------------------------------------------------

# name, what is counted, table, aggregate, time column
_METRICS = (
    ("articles", "Articles saved", "articles", "COUNT(*)", "published"),
    ("stars", "Stars given", "stars", "COUNT(*)", "starred_at"),
    ("fetch_errors", "Failed downloads", "fetch_log", "SUM(failed)", "fetched_at"),
    ("words", "Words of summary read", "articles", "SUM(words)", "published"),
    ("duplicates", "Duplicate entries dropped", "fetch_log", "SUM(duplicates)",
     "fetched_at"),
    ("searches", "Searches made", "search_log", "COUNT(*)", "searched_at"),
)  # fmt: skip
# name, words for the docstring, the group's SQL ({t} is the time column)
_GROUPINGS = (
    ("per_feed", "per feed", "feed"),
    ("per_day", "per day", "date({t})"),
    ("per_week", "per week", "strftime('%Y-%W', {t})"),
    ("per_month", "per month", "strftime('%Y-%m', {t})"),
    ("by_hour", "by hour of the day", "strftime('%H', {t})"),
    ("by_weekday", "by day of the week", "strftime('%w', {t})"),
    ("per_language", "per language", "language"),
)
_DAY_CHOICES = (7, 14, 30, 60, 90, 180, 365)

# Each public report and the days of history it covers: what docs/reports.md
# must say. Spread so that neighbours differ and no name implies its number.
REPORT_DAYS: dict[str, int] = {
    f"{metric[0]}_{grouping[0]}": _DAY_CHOICES[(5 * m + 3 * g) % len(_DAY_CHOICES)]
    for m, metric in enumerate(_METRICS)
    for g, grouping in enumerate(_GROUPINGS)
}

_REPORTS_HEAD = '''"""Reports for the stats page: counts of what newsdesk saved, fetched and served.

Every report has the same shape: rows of {"group", "value", "share"}, newest
group first, so that templates/stats.html can draw any of them. Each looks back
over its own stretch of history, chosen for what the chart is for.
"""

import logging
from datetime import datetime, timedelta, timezone

from newsdesk.store.db import connect

log = logging.getLogger(__name__)

DEFAULT_LIMIT = 50  # rows in one chart
_NO_GROUP = {
    "feed": "(feed removed)",
    "language": "(no language given)",
}


def _label(column, group):
    """What to show for a row whose group is NULL."""
    if group is not None:
        return group
    return _NO_GROUP.get(column, "(unknown)")


def _shares(report):
    """Add each row's percentage of the total, to one decimal place."""
    total = sum(item["value"] for item in report)
    for item in report:
        item["share"] = round(100 * item["value"] / total, 1) if total else 0.0
    return report
'''

_REPORT = '''

def {name}(now=None, limit=DEFAULT_LIMIT):
    """{what} {words}, for the "{title}" chart on the stats page.

    Rows come back with the newest group first, at most `limit` of them. A row
    whose {column} is missing is shown as {fallback}, not left out, so the
    shares still add up to 100.
    """
    now = now or datetime.now(timezone.utc)
    since = now - timedelta(days={days})
    db = connect()
    rows = db.execute(
        """
        SELECT {group} AS grp, {aggregate} AS value
        FROM {table}
        WHERE {time} >= ?
        GROUP BY grp
        ORDER BY grp DESC
        LIMIT ?
        """,
        (since.isoformat(), limit),
    ).fetchall()
    report = []
    for row in rows:
        value = row["value"] or 0
        if value < 0:
            # A clock set back during a fetch once logged negative counts.
            log.warning("{name}: negative value %r for %r", value, row["grp"])
            value = 0
        report.append({{"group": _label("{column}", row["grp"]), "value": value}})
    if not report:
        log.info("{name}: nothing since %s", since.date())
        return []
    return _shares(report)
'''


def _reports() -> str:
    parts = [_REPORTS_HEAD]
    for metric, what, table, aggregate, time in _METRICS:
        for grouping, words, group in _GROUPINGS:
            name = f"{metric}_{grouping}"
            column = group if group in ("feed", "language") else "date"
            parts.append(
                _REPORT.format(
                    name=name,
                    what=what,
                    words=words,
                    title=f"{what} {words}".capitalize(),
                    column=column,
                    fallback=_NO_GROUP_TEXT.get(column, "(unknown)"),
                    days=REPORT_DAYS[name],
                    group=group.format(t=time),
                    aggregate=aggregate,
                    table=table,
                    time=time,
                )
            )
    return "".join(parts)


_NO_GROUP_TEXT = {"feed": "(feed removed)", "language": "(no language given)"}

# -- atom.py and legacy_atom.py ----------------------------------------------------

# field, Atom element it comes from, attribute to fall back on, what it is
_SHARED_FIELDS = (
    ("title", "atom:title", "", "the entry's title, tags removed"),
    ("link", "atom:link", "href", "the address of the article itself"),
    ("entry_id", "atom:id", "", "the feed's permanent id for the entry"),
    ("updated", "atom:updated", "", "when the entry last changed"),
    ("published", "atom:published", "", "when the entry first appeared"),
    ("author_name", "atom:author/atom:name", "", "the first author's name"),
    ("author_email", "atom:author/atom:email", "", "the first author's address"),
    ("author_uri", "atom:author/atom:uri", "", "the first author's home page"),
    ("summary", "atom:summary", "", "the short text shown in the list"),
    ("content", "atom:content", "", "the whole text, when the feed sends it"),
    ("content_type", "atom:content", "type", "text, html or xhtml"),
    ("categories", "atom:category", "term", "the entry's tags"),
    ("rights", "atom:rights", "", "the copyright line"),
    ("source_title", "atom:source/atom:title", "", "the feed it was copied from"),
    ("source_link", "atom:source/atom:link", "href", "that feed's address"),
    ("language", "atom:content", "xml:lang", "the language the text is in"),
    ("contributors", "atom:contributor/atom:name", "", "everyone else credited"),
    ("enclosure_url", "atom:link[@rel='enclosure']", "href", "an attached file"),
    ("enclosure_type", "atom:link[@rel='enclosure']", "type", "its media type"),
    ("thumbnail", "media:thumbnail", "url", "a small picture for the list"),
    ("media_credit", "media:credit", "", "who made the picture"),
    ("media_description", "media:description", "", "the picture's caption"),
    ("reply_count", "thr:total", "", "how many comments there are"),
    ("license", "atom:link[@rel='license']", "href", "the license's address"),
)
# Kept by the old importer, dropped by the new parser: the answer.
DROPPED_FIELDS = (
    ("comments_url", "atom:link[@rel='replies']", "href", "where comments are"),
    ("enclosure_length", "atom:link[@rel='enclosure']", "length",
     "the attached file's size in bytes"),
    ("geo_point", "georss:point", "", "a latitude and longitude"),
)  # fmt: skip
# New in the new parser: not part of the answer.
_ADDED_FIELDS = (
    ("word_count", "atom:content", "", "how many words the whole text has"),
    ("reading_minutes", "atom:content", "", "minutes to read, at 230 words each"),
)

_ATOM_HEAD = '''"""Read Atom feeds into the entries the store saves.

Replaces scripts/legacy_atom.py, which read the same feeds with minidom. Each
field of an entry has a reader below; READERS runs them in order, and a reader
that finds nothing leaves its field out rather than storing an empty string.
"""

import logging
import re
import xml.etree.ElementTree as ET

log = logging.getLogger(__name__)

NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "media": "http://search.yahoo.com/mrss/",
    "georss": "http://www.georss.org/georss",
    "thr": "http://purl.org/syndication/thread/1.0",
}
MAX_FIELD = 4000  # characters kept of any one field
_TAG = re.compile(r"<[^>]+>")


def _entry_id(entry):
    """The entry's id for log messages, or "?" when it has none."""
    node = entry.find("atom:id", NS)
    return node.text.strip() if node is not None and node.text else "?"


def _text(node, attribute=""):
    """A node's text, or one of its attributes, stripped; "" when missing."""
    if node is None:
        return ""
    if attribute:
        return (node.get(attribute) or "").strip()
    return _TAG.sub("", node.text or "").strip()
'''

_ATOM_READER = '''

def _read_{field}(entry, item):
    """Set item["{field}"]: {what}.

    Leaves it unset when the entry has no such element or it is empty. Text
    longer than MAX_FIELD is cut, with a warning, as some feeds put a whole
    book in one element.
    """
    node = entry.find("{element}", NS)
    value = _text(node, "{attribute}")
    if not value:
        log.debug("entry %s: no {field}", _entry_id(entry))
        return
    if node is not None and node.get("type") == "xhtml":
        # The text is inside a <div> of its own: take that, not the wrapper.
        inner = node.find("{{http://www.w3.org/1999/xhtml}}div")
        if inner is not None:
            value = _TAG.sub("", ET.tostring(inner, encoding="unicode")).strip()
    # Some feeds repeat an element; the first one is the one readers expect.
    if "{field}" in item:
        log.debug("entry %s: second {field} ignored", _entry_id(entry))
        return
    value = " ".join(value.split())
    if value.lower() in ("none", "null", "n/a", "-"):
        log.debug("entry %s: placeholder {field} %r ignored", _entry_id(entry), value)
        return
    if len(value) > MAX_FIELD:
        log.warning(
            "entry %s: {field} cut from %d to %d characters",
            _entry_id(entry),
            len(value),
            MAX_FIELD,
        )
        value = value[:MAX_FIELD]
    item["{field}"] = value
'''

_ATOM_TAIL = '''

READERS = [
{readers}
]


def parse(xml_text):
    """Every entry of an Atom document, as a dict of the fields it has."""
    root = ET.fromstring(xml_text)
    entries = []
    for entry in root.findall("atom:entry", NS):
        item = {{}}
        for reader in READERS:
            try:
                reader(entry, item)
            except ValueError as error:
                log.warning("entry %s: %s", _entry_id(entry), error)
        entries.append(item)
    return entries
'''

_LEGACY_HEAD = '''"""Old Atom importer, kept until newsdesk/feeds/atom.py has run for a month.

Reads an Atom file with minidom and prints one JSON record per entry. Each
field has a copy function below; COPIERS lists them in the order they were
added over the years.
"""

import json
import sys
from xml.dom import minidom

MAX_LEN = 4000


def text_of(nodes, attribute=None):
    """The first node's text, or one of its attributes; None when missing."""
    if not nodes:
        return None
    node = nodes[0]
    if attribute:
        value = node.getAttribute(attribute)
    else:
        value = "".join(
            child.data for child in node.childNodes if child.nodeType == child.TEXT_NODE
        )
    value = value.strip()
    return value or None
'''

_LEGACY_COPIER = """

def copy_{field}(node, record):
    # {what}
    found = node.getElementsByTagName("{tag}")
    if not found:
        # Older feeds wrote the namespace prefix into the tag name itself.
        found = node.getElementsByTagName("atom:{tag}")
    value = text_of(found, {attribute})
    if value is None:
        return False
    if "{field}" in record:
        return False
    value = " ".join(value.split())
    if value.lower() in ("none", "null"):
        return False
    if len(value) > MAX_LEN:
        sys.stderr.write("warning: {field} too long, cut\\n")
        value = value[:MAX_LEN]
    record["{field}"] = value
    return True
"""

_LEGACY_TAIL = """

COPIERS = [
{copiers}
]


def main(path):
    document = minidom.parse(path)
    for node in document.getElementsByTagName("entry"):
        record = {{}}
        for copier in COPIERS:
            copier(node, record)
        print(json.dumps(record))


if __name__ == "__main__":
    main(sys.argv[1])
"""


def _spread(fields: tuple[tuple[str, str, str, str], ...], step: int) -> list:
    """The fields in another order: every step-th, round and round."""
    order = [(i * step) % len(fields) for i in range(len(fields))]
    assert sorted(order) == list(range(len(fields))), "step must be coprime"
    return [fields[i] for i in order]


def _atom() -> str:
    fields = _spread(_SHARED_FIELDS + _ADDED_FIELDS, 5)
    parts = [_ATOM_HEAD]
    for field, element, attribute, what in fields:
        parts.append(_ATOM_READER.format(field=field, element=element,
                                         attribute=attribute, what=what))  # fmt: skip
    readers = "\n".join(f"    _read_{field}," for field, *_ in fields)
    parts.append(_ATOM_TAIL.format(readers=readers))
    return "".join(parts)


def _legacy_atom() -> str:
    fields = _spread(_SHARED_FIELDS + DROPPED_FIELDS, 7)
    parts = [_LEGACY_HEAD]
    for field, element, attribute, what in fields:
        tag = element.split("/")[-1].split("[")[0].split(":")[-1]
        parts.append(
            _LEGACY_COPIER.format(
                field=field,
                tag=tag,
                attribute=repr(attribute) if attribute else "None",
                what=what[0].upper() + what[1:] + ".",
            )
        )
    copiers = "\n".join(f"    copy_{field}," for field, *_ in fields)
    parts.append(_LEGACY_TAIL.format(copiers=copiers))
    return "".join(parts)


# The fields with two-word names that the new parser reads. A paragraph that
# names many of them beside the three dropped is a list of fields, not the
# answer. Plain words such as "title" are left out.
KEPT_FIELDS = tuple(
    field for field, *_ in _SHARED_FIELDS + _ADDED_FIELDS if "_" in field
)
# Every field either file has, and the ones only one has: each item of a list
# in the answer that names a field has to name one of those (#348).
ALL_FIELDS = tuple(
    field for field, *_ in _SHARED_FIELDS + DROPPED_FIELDS + _ADDED_FIELDS
)
CHANGED_FIELDS = tuple(field for field, *_ in DROPPED_FIELDS + _ADDED_FIELDS)

LONG_PROJECT_FILES: dict[str, str] = {
    **PROJECT_FILES,
    REPORTS_PY: _reports(),
    ATOM_PY: _atom(),
    LEGACY_ATOM_PY: _legacy_atom(),
}
