"""Mechanical verification of model claims against the evidence that was actually retrieved.

A citation is valid only if
  * its commit is one of the retrieved commits (no SHAs from memory),
  * a cited file was changed by that commit and its diff excerpt was shown,
  * its quote occurs verbatim (modulo whitespace / diff markers) in the cited source.
A claim survives only if it keeps at least one valid citation, and every SHA-like token and every date
in its text is consistent with the evidence. Everything else is dropped and reported.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .index import Index
from .llm import Answer, Claim
from .retrieval import EvidenceItem, EvidencePack

MIN_QUOTE_CHARS = 8
_ELLIPSIS_RE = re.compile(r"\s*(?:\.\.\.|…|\[\.\.\.\])\s*")
_SHA_TOKEN_RE = re.compile(r"(?<![0-9A-Za-z])[0-9a-f]{7,40}(?![0-9A-Za-z])")
_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
_MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
_MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})
_MONTH_ALT = "|".join(sorted(_MONTHS, key=len, reverse=True))
_MDY_RE = re.compile(rf"\b({_MONTH_ALT})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I)
_DMY_RE = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_ALT})\.?,?\s+(\d{{4}})\b", re.I)


@dataclass
class CheckedCitation:
    sha: str | None
    source: str
    path: str | None
    quote: str


@dataclass
class CheckedClaim:
    text: str
    kind: str
    citations: list[CheckedCitation]


@dataclass
class DroppedClaim:
    text: str
    reasons: list[str]


@dataclass
class VerifiedAnswer:
    status: str
    claims: list[CheckedClaim] = field(default_factory=list)
    dropped: list[DroppedClaim] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)


def _ws(s: str) -> str:
    return " ".join(s.split())


def _strip_markers(s: str) -> str:
    return "\n".join(line[1:] if line[:1] in "+-" else line for line in s.splitlines())


def _contains_ordered(haystack: str, parts: list[str]) -> bool:
    pos = 0
    for p in parts:
        i = haystack.find(p, pos)
        if i < 0:
            return False
        pos = i + len(p)
    return True


def quote_in(quote: str, source: str, *, diff: bool = False) -> bool:
    """True if `quote` (possibly with '...' gaps) occurs in `source`, ignoring whitespace differences."""
    if not quote or not source:
        return False
    parts = [_ws(p) for p in _ELLIPSIS_RE.split(quote.strip().strip('"').strip("'"))]
    parts = [p for p in parts if p]
    if not parts:
        return False
    total = sum(len(p) for p in parts)
    src_lines = {_ws(line) for line in source.splitlines()}
    is_whole_line = len(parts) == 1 and (parts[0] in src_lines or parts[0] == _ws(source))
    if total < MIN_QUOTE_CHARS and not is_whole_line:
        return False
    if len(parts) > 1 and any(len(p) < 4 for p in parts):
        return False
    variants_src = [_ws(source)]
    variants_q = [parts]
    if diff:
        variants_src.append(_ws(_strip_markers(source)))
        variants_q.append([_ws(_strip_markers(p)) for p in parts])
    return any(_contains_ordered(s, q) for s in variants_src for q in variants_q if all(q))


def _resolve_in_evidence(sha: str | None, items: dict[str, EvidenceItem]) -> str | None:
    if not sha:
        return None
    s = sha.strip().lower()
    if len(s) < 7 or not re.fullmatch(r"[0-9a-f]+", s):
        return None
    hits = [full for full in items if full.startswith(s)]
    return hits[0] if len(hits) == 1 else None


def _norm_path(p: str) -> str:
    p = p.strip().strip("`").lstrip("./")
    if p.startswith(("a/", "b/")):
        p = p[2:]
    return p


def check_citation(c, pack: EvidencePack, items: dict[str, EvidenceItem]) -> tuple[CheckedCitation | None, str | None]:
    if c.source == "repo_facts":
        if quote_in(c.quote, pack.facts):
            return CheckedCitation(sha=None, source="repo_facts", path=None, quote=c.quote), None
        return None, f"quote not found in repository facts: {c.quote[:80]!r}"

    full = _resolve_in_evidence(c.sha, items)
    if full is None:
        return None, f"cites commit {c.sha!r}, which is not among the retrieved commits"
    item = items[full]
    if c.source == "message":
        ok = quote_in(c.quote, item.message)
        return (CheckedCitation(full, "message", None, c.quote), None) if ok else \
            (None, f"quote not found in the message of {full[:12]}: {c.quote[:80]!r}")
    if c.source == "metadata":
        ok = quote_in(c.quote, item.metadata_text)
        return (CheckedCitation(full, "metadata", None, c.quote), None) if ok else \
            (None, f"quote not found in the metadata of {full[:12]}: {c.quote[:80]!r}")
    if c.source == "diff":
        if c.path:
            p = _norm_path(c.path)
            if p not in item.changed_paths:
                return None, f"{full[:12]} did not change {c.path!r}"
            if p not in item.diffs:
                return None, f"no diff excerpt of {c.path!r} in {full[:12]} was part of the evidence"
            if quote_in(c.quote, item.diffs[p], diff=True):
                return CheckedCitation(full, "diff", p, c.quote), None
            return None, f"quote not found in the diff of {p} in {full[:12]}: {c.quote[:80]!r}"
        for p, text in item.diffs.items():
            if quote_in(c.quote, text, diff=True):
                return CheckedCitation(full, "diff", p, c.quote), None
        return None, f"quote not found in any diff excerpt of {full[:12]}: {c.quote[:80]!r}"
    return None, f"unknown source {c.source!r}"


def _dates_in(text: str) -> list[str]:
    out = [f"{y}-{m}-{d}" for y, m, d in _ISO_DATE_RE.findall(text)]
    for mon, day, year in _MDY_RE.findall(text):
        out.append(f"{int(year):04d}-{_MONTHS[mon.lower()]:02d}-{int(day):02d}")
    for day, mon, year in _DMY_RE.findall(text):
        out.append(f"{int(year):04d}-{_MONTHS[mon.lower()]:02d}-{int(day):02d}")
    return out


def _commit_dates(index: Index, sha: str) -> set[str]:
    row = index.commit(sha)
    if row is None:
        return set()
    ds = {row["author_date"][:10], row["committer_date"][:10]}
    for ts in (row["author_ts"], row["committer_ts"]):
        ds.add(datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d"))
    return ds


def check_claim_text(claim: Claim, valid: list[CheckedCitation], pack: EvidencePack,
                     items: dict[str, EvidenceItem], index: Index) -> list[str]:
    """Problems with SHAs or dates written in the claim text itself."""
    problems = []
    cited_text = " ".join(
        (pack.facts if v.source == "repo_facts" else
         items[v.sha].message + "\n" + items[v.sha].metadata_text + "\n" + "\n".join(items[v.sha].diffs.values()))
        for v in valid
    )
    for tok in _SHA_TOKEN_RE.findall(claim.text.lower()):
        if not (re.search(r"\d", tok) and re.search(r"[a-f]", tok)):
            continue  # ordinary words or numbers
        if any(full.startswith(tok) for full in items) or tok in cited_text.lower():
            continue
        problems.append(f"mentions {tok!r}, which is not a retrieved commit")
    allowed: set[str] = set()
    for v in valid:
        if v.sha:
            allowed |= _commit_dates(index, v.sha)
    for d in _dates_in(claim.text):
        if d in allowed or d in cited_text:
            continue
        problems.append(f"date {d} does not match the cited commits or quoted text")
    return problems


def verify_answer(answer: Answer, pack: EvidencePack, index: Index, *, strict: bool) -> VerifiedAnswer:
    """Check every claim. With `strict`, any invalid citation drops the whole claim; otherwise invalid
    citations are removed and the claim is kept if valid ones remain (a judge pass should follow)."""
    items = pack.by_sha()
    out = VerifiedAnswer(status=answer.status, gaps=[g for g in answer.gaps if g.strip()])
    for claim in answer.claims:
        if not claim.text.strip():
            continue
        valid: list[CheckedCitation] = []
        reasons: list[str] = []
        for c in claim.citations:
            ok, why = check_citation(c, pack, items)
            if ok:
                valid.append(ok)
            else:
                reasons.append(why or "invalid citation")
        if not claim.citations:
            reasons.append("no citation")
        if valid:
            reasons += check_claim_text(claim, valid, pack, items, index)
        if not valid or (strict and reasons) or any("not a retrieved commit" in r or "date " in r for r in reasons):
            out.dropped.append(DroppedClaim(claim.text, reasons or ["no valid citation"]))
            continue
        out.claims.append(CheckedClaim(text=claim.text, kind=claim.kind, citations=valid))
    if not out.claims and out.status != "not_found":
        out.status = "not_found"
    elif out.dropped and out.status == "answered":
        out.status = "partial"
    return out
