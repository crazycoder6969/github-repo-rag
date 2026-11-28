"""Turning a question into a retrieval plan (heuristically, optionally refined by Claude)."""

from __future__ import annotations

import calendar
import re
from datetime import date, datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

from .index import Index

Intent = Literal[
    "commit_lookup", "file_history", "time_range", "rationale", "impact", "first_commits",
    "latest_commits", "author_activity", "release", "general",
]


class RetrievalPlan(BaseModel):
    """What to look up in the commit index. Every field is required (use [] / null when not applicable)."""

    intent: Intent = Field(description="The main kind of question being asked.")
    keywords: list[str] = Field(description="Search terms for commit messages and diffs: identifiers, "
                                            "error messages, feature names, issue numbers. 0-12 items.")
    commit_refs: list[str] = Field(description="Commit SHAs (full or abbreviated), tag names or branch names "
                                               "that the question explicitly mentions.")
    paths: list[str] = Field(description="File or directory paths the question mentions.")
    authors: list[str] = Field(description="Author names or emails the question mentions.")
    since: str | None = Field(description="Inclusive lower date bound, YYYY-MM-DD, only if the question "
                                          "states a time range.")
    until: str | None = Field(description="Exclusive upper date bound, YYYY-MM-DD, only if the question "
                                          "states a time range.")
    order: Literal["relevance", "oldest_first", "newest_first"] = Field(
        description="oldest_first for 'when was X introduced/first...', newest_first for 'latest/recent...'.")
    search_diffs: bool = Field(description="Whether code changes (diffs), not just messages, should be searched.")


_STOPWORDS = set("""
a an the and or but if then else of to in on at by for with from into onto over under about as is are was were be
been being do does did done doing have has had having it its this that these those there here what which who whom
whose when where why how all any both each few more most other some such no nor not only own same so than too very
can could should would will shall may might must i me my we our you your he she they them their his her
commit commits committed change changes changed changing repo repository project code file files history git
github please tell show explain describe list give find happened happen made make did introduce introduced added
add first last latest recent recently ever version versions between before after since during until up went
""".split())

_HEX_RE = re.compile(r"(?<![0-9A-Za-z])[0-9a-fA-F]{7,40}(?![0-9A-Za-z])")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./\-]*[A-Za-z0-9_]|[A-Za-z0-9_]")
_BACKTICK_RE = re.compile(r"`([^`]+)`")
_EXT_RE = re.compile(r"\.[A-Za-z0-9]{1,10}$")
_MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
_MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})
_MONTH_ALT = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DATE_EXPR = (
    rf"(?:\d{{4}}-\d{{2}}-\d{{2}}|\d{{4}}-\d{{2}}|(?:{_MONTH_ALT})\.?\s+\d{{1,2}},?\s+\d{{4}}|"
    rf"(?:{_MONTH_ALT})\.?\s+\d{{4}}|\d{{4}})"
)
_BETWEEN_RE = re.compile(rf"\b(?:between|from)\s+({_DATE_EXPR})\s+(?:and|to|until|-)\s+({_DATE_EXPR})\b", re.I)
_BEFORE_RE = re.compile(rf"\b(?:before|prior to|until|up to)\s+({_DATE_EXPR})\b", re.I)
_AFTER_RE = re.compile(rf"\b(after)\s+({_DATE_EXPR})\b", re.I)
_SINCE_RE = re.compile(rf"\b(since|starting)\s+({_DATE_EXPR})\b", re.I)
_IN_RE = re.compile(rf"\b(?:in|during|on|of)\s+({_DATE_EXPR})\b", re.I)


def date_range(expr: str) -> tuple[date, date] | None:
    """'2020' -> [2020-01-01, 2021-01-01); 'March 2020' -> month; '2020-03-15' -> that day."""
    s = expr.strip().rstrip(".,").lower().replace(",", "")
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
            d = date.fromisoformat(s)
            return d, date.fromordinal(d.toordinal() + 1)
        if re.fullmatch(r"\d{4}-\d{2}", s):
            y, m = map(int, s.split("-"))
            return _month(y, m)
        if re.fullmatch(r"\d{4}", s):
            y = int(s)
            if not 1970 <= y <= 2100:
                return None
            return date(y, 1, 1), date(y + 1, 1, 1)
        parts = s.replace(".", "").split()
        if len(parts) == 2 and parts[0] in _MONTHS:
            return _month(int(parts[1]), _MONTHS[parts[0]])
        if len(parts) == 3 and parts[0] in _MONTHS:
            d = date(int(parts[2]), _MONTHS[parts[0]], int(parts[1]))
            return d, date.fromordinal(d.toordinal() + 1)
    except ValueError:
        return None
    return None


def _month(y: int, m: int) -> tuple[date, date]:
    start = date(y, m, 1)
    end = date(y + 1, 1, 1) if m == 12 else date(y, m + 1, 1)
    return start, end


def to_ts(d: str | None) -> int | None:
    if not d:
        return None
    try:
        return int(datetime.fromisoformat(d[:10]).replace(tzinfo=timezone.utc).timestamp())
    except ValueError:
        return None


def _dates_from_question(q: str) -> tuple[str | None, str | None]:
    if m := _BETWEEN_RE.search(q):
        a, b = date_range(m.group(1)), date_range(m.group(2))
        if a and b:
            return a[0].isoformat(), b[1].isoformat()
    since = until = None
    if m := _SINCE_RE.search(q):
        if r := date_range(m.group(2)):
            since = r[0].isoformat()
    if m := _AFTER_RE.search(q):
        if r := date_range(m.group(2)):
            since = r[1].isoformat()
    if m := _BEFORE_RE.search(q):
        if r := date_range(m.group(1)):
            until = r[0].isoformat()
    if since or until:
        return since, until
    if m := _IN_RE.search(q):
        if r := date_range(m.group(1)):
            return r[0].isoformat(), r[1].isoformat()
    return None, None


def heuristic_plan(question: str, index: Index) -> RetrievalPlan:
    q = question.strip()
    low = q.lower()

    refs: list[str] = []
    for h in _HEX_RE.findall(q):
        if index.resolve_prefix(h):
            refs.append(h.lower())
    tokens = [t.strip(".,;:!?()[]{}'\"") for t in _TOKEN_RE.findall(q)]
    tokens += _BACKTICK_RE.findall(q)
    for t in tokens:
        if t and index.ref(t) is not None and t not in refs:
            refs.append(t)

    paths: list[str] = []
    for t in tokens:
        if not t or t in refs or not ("/" in t or _EXT_RE.search(t)):
            continue
        if re.fullmatch(r"v?\d+(\.\d+)+", t):
            continue  # version numbers, not files
        if index.path_exists(t):
            paths.append(t.rstrip("/"))
        else:
            paths += index.paths_ending_with(t, limit=3)
    paths = list(dict.fromkeys(paths))

    authors: list[str] = []
    for (name,) in index.conn.execute("SELECT DISTINCT author_name FROM commits LIMIT 20000"):
        if name and len(name) >= 3 and re.search(rf"(?<!\w){re.escape(name.lower())}(?!\w)", low):
            authors.append(name)

    since, until = _dates_from_question(q)

    if re.search(r"\b(first|initial|earliest|very first|original)\s+(commit|version|change)s?\b", low):
        intent: Intent = "first_commits"
    elif refs and not re.search(r"\b(release|tag|version)\b", low):
        intent = "commit_lookup"
    elif re.search(r"\b(release|tag|tagged|version)\b", low) and any(index.ref(r) is not None for r in refs):
        intent = "release"
    elif re.search(r"\bwhy\b|\breason|\bmotivat|\brationale|\bpurpose", low):
        intent = "rationale"
    elif re.search(r"\b(effect|impact|affect|consequence|result(ed)? in|break|broke|fix(ed)? (what|which))", low):
        intent = "impact"
    elif re.search(r"\b(latest|most recent|newest|last \d*\s*commits?|recent commits)\b", low):
        intent = "latest_commits"
    elif re.search(r"^\s*who\b|\bby whom\b|\bauthor", low) or authors:
        intent = "author_activity"
    elif paths:
        intent = "file_history"
    elif since or until:
        intent = "time_range"
    else:
        intent = "general"

    if re.search(r"\b(first|initial|introduc|originally|earliest|when was .* (added|created))", low):
        order = "oldest_first"
    elif re.search(r"\b(latest|most recent|newest|last|recently)\b", low):
        order = "newest_first"
    else:
        order = "relevance"

    consumed = {r.lower() for r in refs} | {a.lower() for a in authors}
    keywords: list[str] = []
    for t in tokens:
        tl = t.lower()
        if not t or tl in _STOPWORDS or tl in consumed or len(t) < 2 or _HEX_RE.fullmatch(t):
            continue
        if date_range(t) or tl in _MONTHS:
            continue
        keywords.append(t)
    keywords = list(dict.fromkeys(keywords))[:12]

    return RetrievalPlan(intent=intent, keywords=keywords, commit_refs=refs, paths=paths, authors=authors,
                         since=since, until=until, order=order, search_diffs=True)


def merge_plans(h: RetrievalPlan, llm: RetrievalPlan | None, index: Index) -> RetrievalPlan:
    """Combine heuristic and model plans; keep only references that exist in the index."""
    if llm is None:
        return h

    def valid_date(d: str | None) -> str | None:
        return d if d and to_ts(d) is not None else None

    refs = list(dict.fromkeys(h.commit_refs + [r for r in llm.commit_refs if _ref_exists(r, index)]))
    paths = list(h.paths)
    for p in llm.paths:
        p = p.strip().strip("`").rstrip("/")
        if not p:
            continue
        if index.path_exists(p):
            paths.append(p)
        else:
            paths += index.paths_ending_with(p, limit=3)
    authors = list(dict.fromkeys(h.authors + [a for a in llm.authors if a.strip()]))
    keywords = list(dict.fromkeys([k for k in llm.keywords if k.strip()] + h.keywords))[:16]
    return RetrievalPlan(
        intent=llm.intent, keywords=keywords, commit_refs=refs, paths=list(dict.fromkeys(paths)),
        authors=authors, since=valid_date(llm.since) or h.since, until=valid_date(llm.until) or h.until,
        order=llm.order if llm.order != "relevance" else h.order,
        search_diffs=llm.search_diffs or h.search_diffs,
    )


def _ref_exists(r: str, index: Index) -> bool:
    r = r.strip()
    if not r:
        return False
    if re.fullmatch(r"[0-9a-fA-F]{4,40}", r) and len(index.resolve_prefix(r)) == 1:
        return True
    return index.ref(r) is not None
