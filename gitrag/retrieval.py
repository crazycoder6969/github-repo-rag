"""Executing a retrieval plan against the index and assembling a bounded evidence pack."""

from __future__ import annotations

import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .gitcmd import GitError, git_text
from .index import Filters, Index
from .planner import RetrievalPlan, to_ts

RRF_K = 60


@dataclass
class EvidenceItem:
    eid: str
    sha: str
    metadata_text: str
    message: str
    diffs: dict[str, str]          # path -> excerpt exactly as shown to the model
    changed_paths: set[str]        # every path (and old path) the commit touched
    why: list[str] = field(default_factory=list)

    def render(self) -> str:
        out = [f"=== [{self.eid}] commit {self.sha} ===", self.metadata_text, "--- message ---", self.message or "(empty)"]
        for path, text in self.diffs.items():
            out.append(f"--- diff excerpt: {path} ---")
            out.append(text.rstrip("\n"))
        return "\n".join(out)


@dataclass
class EvidencePack:
    plan: RetrievalPlan
    facts: str
    items: list[EvidenceItem]
    notes: list[str]

    def by_sha(self) -> dict[str, EvidenceItem]:
        return {i.sha: i for i in self.items}

    def render(self) -> str:
        parts = ["### Repository facts (computed from the index)", self.facts]
        if self.notes:
            parts += ["### Retrieval notes", *("- " + n for n in self.notes)]
        parts.append("### Retrieved commits")
        parts += [i.render() for i in self.items] or ["(no matching commits were found)"]
        return "\n\n".join(parts)


_CODE_TOKEN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]{3,}$")


def code_like(t: str) -> bool:
    """Identifiers worth an exact search: CamelCase, snake_case, dotted.names, or with digits."""
    return bool(_CODE_TOKEN_RE.match(t)) and not re.fullmatch(r"v?\d+(\.\d+)*", t) and (
        any(c.isupper() for c in t[1:]) or "_" in t or "." in t.strip(".") or any(c.isdigit() for c in t))


def pickaxe(git_dir: Path | None, revs: list[str], term: str, timeout: float = 30) -> list[str] | None:
    """`git log -S<term>`: commits (oldest first) that changed the number of occurrences of `term`."""
    if git_dir is None or not term or "\n" in term:
        return None
    try:
        out = git_text(git_dir, ["log", f"-S{term}", "--format=%H", "--topo-order", "--reverse", "--no-ext-diff",
                                 "--no-textconv", *revs, "--"], timeout=timeout)
    except Exception:  # noqa: BLE001 - timeouts or git errors just skip this signal
        return None
    return out.split()[:500]


def fts_and_query(terms: list[str]) -> str | None:
    toks = [w.lower() for t in terms for w in re.findall(r"[A-Za-z0-9]+", t) if len(w) >= 2]
    toks = list(dict.fromkeys(toks))[:8]
    return " AND ".join('"' + t + '"' for t in toks) if toks else None


def fts_query(terms: list[str]) -> str | None:
    """Build a safe FTS5 OR-query from free-text terms (every token is quoted)."""
    toks: list[str] = []
    for t in terms:
        for w in re.findall(r"[A-Za-z0-9_]+", t):
            for part in w.split("_"):
                if len(part) >= 2:
                    toks.append(part.lower())
        if " " in t.strip() or "_" in t or "." in t:
            phrase = " ".join(re.findall(r"[A-Za-z0-9]+", t.lower()))
            if phrase.count(" ") >= 1:
                toks.append(phrase)
    toks = list(dict.fromkeys(toks))
    if not toks:
        return None
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in toks[:24])


def resolve_ref(index: Index, ref: str) -> str | None:
    ref = ref.strip()
    if re.fullmatch(r"[0-9a-fA-F]{4,40}", ref):
        hits = index.resolve_prefix(ref)
        if len(hits) == 1:
            return hits[0]
    row = index.ref(ref)
    if row is not None and index.commit(row["sha"]) is not None:
        return row["sha"]
    return None


def first_tag_containing(git_dir: Path | None, sha: str) -> str | None:
    if git_dir is None:
        return None
    try:
        out = git_text(git_dir, ["tag", "--contains", sha, "--sort=creatordate"], timeout=20)
    except (GitError, OSError, Exception):  # noqa: BLE001 - optional enrichment only
        return None
    lines = out.split()
    return lines[0] if lines else None


_PRERELEASE_RE = re.compile(r"\d[._-]?(rc|alpha|beta|dev|pre|preview|a|b)[._-]?\d*$", re.I)


def _release_commits(git_dir: Path | None, index: Index, tag: str, limit: int) -> tuple[list[str], str | None]:
    """Commits reachable from `tag` but not from the previous tag (by creation date; pre-release tags
    are skipped when `tag` is a final release)."""
    if git_dir is None:
        return [], None
    names = [r["name"] for r in index.refs("tag")]
    if tag not in names:
        return [], None
    earlier = names[: names.index(tag)]
    if not _PRERELEASE_RE.search(tag):
        earlier = [t for t in earlier if not _PRERELEASE_RE.search(t)]
    prev = earlier[-1] if earlier else None
    args = ["rev-list", f"--max-count={limit}", f"refs/tags/{tag}"]
    if prev:
        args += ["--not", f"refs/tags/{prev}"]
    try:
        return git_text(git_dir, args, timeout=60).split(), prev
    except GitError:
        return [], prev


class Retriever:
    def __init__(self, index: Index, git_dir: Path | None = None, repo_slug: str = "",
                 max_commits: int = 15, char_budget: int = 60_000):
        self.index = index
        self.git_dir = git_dir
        self.repo_slug = repo_slug
        self.max_commits = max_commits
        self.char_budget = char_budget

    # ------------------------------------------------------------------
    def retrieve(self, plan: RetrievalPlan, question: str = "") -> EvidencePack:
        idx = self.index
        notes: list[str] = []
        extra_facts: list[str] = []
        filters = Filters(
            since_ts=to_ts(plan.since), until_ts=to_ts(plan.until),
            author=plan.authors[0] if len(plan.authors) == 1 else None,
            path_prefix=plan.paths[0] if len(plan.paths) == 1 else None,
        )
        time_filter = Filters(since_ts=filters.since_ts, until_ts=filters.until_ts, author=filters.author)
        newest = plan.order == "newest_first"

        ranked: list[tuple[str, list[str], float]] = []   # (name, shas, weight)
        pinned: list[str] = []
        why: dict[str, list[str]] = defaultdict(list)
        diff_hits: dict[str, list[sqlite3.Row]] = defaultdict(list)
        focus_paths: set[str] = set(plan.paths)

        for ref in plan.commit_refs:
            sha = resolve_ref(idx, ref)
            if sha:
                pinned.append(sha)
                why[sha].append(f"referenced as {ref!r}")
            else:
                notes.append(f"Reference {ref!r} does not match any indexed commit, tag or branch.")

        if plan.intent == "first_commits":
            roots = [r["sha"] for r in idx.roots()]
            for s in roots:
                why[s].append("root commit (no parents)")
            ranked.append(("first", roots + [r["sha"] for r in idx.list_commits(time_filter, limit=10)], 3.0))
        if plan.intent == "latest_commits":
            ranked.append(("latest", [r["sha"] for r in idx.list_commits(filters, limit=self.max_commits,
                                                                            newest_first=True)], 3.0))

        if plan.intent == "release":
            for ref in plan.commit_refs:
                if idx.ref(ref) is not None and idx.ref(ref)["kind"] == "tag":
                    shas, prev = _release_commits(self.git_dir, idx, ref, 200)
                    if shas:
                        rng = f"{prev}..{ref}" if prev else f"everything reachable from {ref}"
                        notes.append(f"{len(shas)} commit(s) are in {rng} (git rev-list).")
                        for s in shas:
                            why[s].append(f"in release range {rng}")
                        ranked.append(("release", shas, 2.0))

        for p in plan.paths:
            aliases = idx.path_aliases(p)
            hist = idx.path_history(p, time_filter, limit=200, newest_first=newest)
            if aliases:
                for alias, via in aliases.items():
                    extra_facts.append(f"Rename history: '{p}' is also known as '{alias}' (renamed in commit {via}).")
                    hist += idx.path_history(alias, time_filter, limit=200, newest_first=newest)
                hist = list({r["sha"]: r for r in sorted(hist, key=lambda r: r["seq"], reverse=newest)}.values())[:200]
            if hist:
                n = len(hist)
                notes.append(f"{n}{'+' if n == 200 else ''} commit(s) touched {p!r}"
                             + (" within the requested filters." if (plan.since or plan.until or filters.author) else "."))
                lst = [r["sha"] for r in hist]
                if plan.order == "relevance" and len(lst) > self.max_commits:
                    # Keep both ends of the file's history plus keyword matches (added below).
                    lst = lst[:5] + lst[-5:]
                for s in lst:
                    why[s].append(f"touched {p}" + (" (or a former/later name)" if aliases else ""))
                ranked.append((f"path:{p}", lst, 2.0))
            else:
                notes.append(f"No commit in the index touched {p!r}.")

        repo_name = self.repo_slug.rsplit("/", 1)[-1].lower()
        if repo_name and len(plan.keywords) > 1:
            # The project's own name matches a large share of commits and adds only noise.
            plan = plan.model_copy(update={"keywords": [k for k in plan.keywords if k.lower() != repo_name]})
        if plan.intent == "release" and any(idx.ref(r) is not None for r in plan.commit_refs):
            generic = {"release", "released", "releases", "tag", "tagged", "went", "contain", "contained",
                       "includes", "included", "shipped", "new"} | {r.lower() for r in plan.commit_refs}
            plan = plan.model_copy(update={"keywords": [k for k in plan.keywords if k.lower() not in generic]})
        msg_w, diff_w = {"rationale": (2.5, 1.0), "impact": (2.0, 1.5)}.get(plan.intent, (1.5, 1.0))
        match = fts_query(plan.keywords)
        if match:
            rows = idx.search_commits(match, filters, limit=40)
            if not rows and filters.path_prefix:
                rows = idx.search_commits(match, time_filter, limit=40)
            for r in rows:
                why[r["sha"]].append("message/path keyword match")
            ranked.append(("msg", [r["sha"] for r in rows], msg_w))
            if plan.search_diffs:
                drows = idx.search_diffs(match, filters, limit=60)
                order: list[str] = []
                for r in drows:
                    if r["sha"] not in diff_hits:
                        order.append(r["sha"])
                        why[r["sha"]].append(f"diff keyword match in {r['path']}")
                    diff_hits[r["sha"]].append(r)
                ranked.append(("diff", order, diff_w))
            if plan.order != "relevance" and (and_q := fts_and_query(plan.keywords)):
                drows = idx.search_diffs(and_q, filters, limit=20, order="oldest" if not newest else "newest")
                lst = list(dict.fromkeys(r["sha"] for r in drows))
                for r in drows:
                    diff_hits[r["sha"]].append(r)
                ranked.append(("diff-ordered", lst, 1.5))

        # Exact "when did this identifier/string appear or change" via git's pickaxe. Only for questions
        # about when something appeared/disappeared: for "why"/"what" questions it adds noise.
        literals = re.findall(r"`([^`\n]{3,80})`|\"([^\"\n]{3,80})\"", question)
        terms = [a or b for a, b in literals] + [k for k in plan.keywords if code_like(k)]
        revs = ["--branches"] if idx.get_meta("mode") == "branches" else ["HEAD"]
        wants_pickaxe = plan.order != "relevance" or bool(re.search(
            r"\b(add|added|introduc\w*|remov\w*|delet\w*|creat\w*|renam\w*|appear\w*|disappear\w*|drop\w*)\b",
            question, re.I))
        for term in (list(dict.fromkeys(terms))[:2] if wants_pickaxe else []):
            hits = pickaxe(self.git_dir, revs, term)
            if not hits:
                continue
            hits = [s for s in hits if idx.commit(s) is not None]
            if not hits:
                continue
            first, last = idx.commit(hits[0]), idx.commit(hits[-1])
            extra_facts.append(
                f"git log -S'{term}' (pickaxe, exact string): {len(hits)} commit(s) changed the number of "
                f"occurrences of '{term}'; earliest {first['sha']} authored {first['author_date']}; "
                f"most recent {last['sha']} authored {last['author_date']}")
            lst = hits if not newest else hits[::-1]
            if plan.order == "relevance" and len(lst) > 6:
                lst = lst[:3] + lst[-3:]
            for s in lst:
                why[s].append(f"pickaxe: occurrences of {term!r} changed")
            ranked.append((f"pickaxe:{term}", lst, 3.0 if plan.order != "relevance" else 0.8))

        has_filter = bool(plan.since or plan.until or plan.authors)
        if has_filter and not plan.paths:
            total = idx.count_commits(time_filter)
            lst = [r["sha"] for r in idx.list_commits(time_filter, limit=self.max_commits, newest_first=newest)]
            notes.append(f"{total} commit(s) match the date/author filters"
                         + (f"; listing the {'newest' if newest else 'oldest'} {len(lst)}." if total > len(lst) else "."))
            for s in lst:
                why[s].append("matches date/author filter")
            ranked.append(("filter", lst, 1.2 if match else 3.0))

        if not pinned and not any(lst for _, lst, _ in ranked):
            notes.append("No commits matched the question's terms or filters.")

        # Reciprocal rank fusion.
        scores: dict[str, float] = defaultdict(float)
        for _, lst, w in ranked:
            for rank, sha in enumerate(lst):
                scores[sha] += w / (RRF_K + rank + 1)
        chosen = list(dict.fromkeys(pinned))
        for sha, _ in sorted(scores.items(), key=lambda kv: -kv[1]):
            if len(chosen) >= self.max_commits:
                break
            if sha not in chosen:
                chosen.append(sha)
        chronological = plan.order != "relevance" or plan.intent in ("file_history", "time_range", "release",
                                                                     "author_activity")
        if chronological:
            seq = {s: idx.commit(s)["seq"] for s in chosen if idx.commit(s) is not None}
            rest = sorted([s for s in chosen if s not in pinned], key=lambda s: seq.get(s, 0), reverse=newest)
            chosen = list(dict.fromkeys(pinned)) + rest

        include_release = plan.intent == "release" or bool(re.search(r"release|version|tag", " ".join(plan.keywords), re.I))
        needles = list(dict.fromkeys(terms + [k for k in plan.keywords if len(k) >= 4]))
        items: list[EvidenceItem] = []
        budget = self.char_budget
        for i, sha in enumerate(chosen):
            row = idx.commit(sha)
            if row is None:
                continue
            item = self._make_item(f"E{len(items) + 1}", row, pinned=sha in pinned, focus_paths=focus_paths,
                                   diff_rows=diff_hits.get(sha, []), intent=plan.intent, needles=needles,
                                   per_commit_budget=max(2_000, min(12_000, budget // max(1, len(chosen) - i))),
                                   with_release=include_release)
            item.why = list(dict.fromkeys(why.get(sha, [])))
            size = len(item.render())
            if items and size > budget:
                notes.append(f"Evidence budget reached; {len(chosen) - i} lower-ranked commit(s) omitted.")
                break
            budget -= size
            items.append(item)

        facts = self._facts(plan, filters)
        if extra_facts:
            facts += "\n" + "\n".join(extra_facts)
        return EvidencePack(plan=plan, facts=facts, items=items, notes=notes)

    # ------------------------------------------------------------------
    def _facts(self, plan: RetrievalPlan, filters: Filters) -> str:
        ov = self.index.overview()
        lines = []
        if self.repo_slug:
            lines.append(f"Repository: {self.repo_slug}")
        scope = "all branches" if ov["mode"] == "branches" else f"history of {ov['head_ref'] or 'HEAD'}"
        lines.append(f"Indexed scope: {scope}")
        lines.append(f"Total commits indexed: {ov['commit_count']} (merge commits: {ov['merge_count']})")
        for sha in ov["root_commits"]:
            r = self.index.commit(sha)
            lines.append(f"Root commit (no parents): {sha} authored {r['author_date']}")
        if ov["last_commit"]:
            lines.append(f"Most recent indexed commit: {ov['last_commit']['sha']} authored {ov['last_commit']['author_date']}")
        if plan.since or plan.until or plan.authors or plan.paths:
            f_desc = []
            if plan.since:
                f_desc.append(f"authored on/after {plan.since}")
            if plan.until:
                f_desc.append(f"authored before {plan.until}")
            for a in plan.authors:
                f_desc.append(f"author matching '{a}'")
                lines.append(f"Commits by author matching '{a}': "
                             f"{self.index.count_commits(Filters(author=a, since_ts=filters.since_ts, until_ts=filters.until_ts))}")
            for p in plan.paths:
                lines.append(f"Commits touching '{p}'"
                             + (f" ({', '.join(x for x in f_desc if not x.startswith('author'))})" if (plan.since or plan.until) else "")
                             + " (including former/later names)"
                             + f": {self._count_path_with_aliases(p, Filters(since_ts=filters.since_ts, until_ts=filters.until_ts))}")
            if plan.since or plan.until:
                lines.append(f"Commits {' and '.join(x for x in f_desc if not x.startswith('author'))}: "
                             f"{self.index.count_commits(Filters(since_ts=filters.since_ts, until_ts=filters.until_ts))}")
        if plan.intent == "release" or ov["tag_count"] and re.search(r"release|version|tag", " ".join(plan.keywords), re.I):
            tags = self.index.refs("tag")
            lines.append(f"Tags ({len(tags)} total, oldest first): " + ", ".join(
                f"{t['name']} -> {t['sha'][:12]} ({(t['date'] or '')[:10]})" for t in tags[-40:]))
        return "\n".join(lines)

    def _count_path_with_aliases(self, p: str, f: Filters) -> int:
        names = [p, *self.index.path_aliases(p)]
        shas: set[str] = set()
        for n in names:
            shas |= {r["sha"] for r in self.index.path_history(n, f, limit=1_000_000)}
        return len(shas)

    def _make_item(self, eid: str, row: sqlite3.Row, *, pinned: bool, focus_paths: set[str],
                   diff_rows: list[sqlite3.Row], intent: str, per_commit_budget: int,
                   with_release: bool, needles: list[str] | None = None) -> EvidenceItem:
        idx = self.index
        sha = row["sha"]
        files = idx.files(sha)
        changed: set[str] = set()
        flines = []
        for f in files:
            changed.add(f["path"])
            if f["old_path"]:
                changed.add(f["old_path"])
            label = {"A": "added", "D": "deleted", "M": "modified", "R": "renamed", "C": "copied"}.get(f["status"], f["status"])
            src = f" (from {f['old_path']})" if f["old_path"] else ""
            extra = " [binary]" if f["binary"] else ""
            flines.append(f"  {label}: {f['path']}{src} (+{f['additions']} -{f['deletions']}){extra}")
        if len(flines) > 60:
            flines = flines[:60] + [f"  ... and {len(files) - 60} more files"]

        meta = [
            f"Author: {row['author_name']}",
            f"Authored: {row['author_date']}",
        ]
        if row["committer_date"] != row["author_date"] or row["committer_name"] != row["author_name"]:
            meta.append(f"Committed: {row['committer_date']} by {row['committer_name']}")
        parents = row["parents"].split()
        meta.append("Parents: " + (", ".join(parents) if parents else "none (root commit)")
                    + (" [merge commit; file list is relative to the first parent]" if len(parents) > 1 else ""))
        tags = idx.tags_pointing_at(sha)
        if tags:
            meta.append("Tags pointing at this commit: " + ", ".join(tags))
        if with_release:
            t = first_tag_containing(self.git_dir, sha)
            meta.append(f"Earliest-created tag containing this commit: {t}" if t else
                        "No tag contains this commit.")
        meta.append(f"Files changed: {len(files)} (+{row['additions']} -{row['deletions']})")
        meta += flines

        message = row["message"] or ""
        if len(message) > 6000:
            message = message[:6000] + "\n[... message truncated ...]"

        # Choose diff excerpts.
        diffs: dict[str, str] = {}
        budget = per_commit_budget
        candidates: list[tuple[int, str, str]] = []  # (priority, path, text)
        seen_chunks: set[int] = set()
        for r in diff_rows[:4]:
            seen_chunks.add(r["chunk_id"])
            candidates.append((0, r["path"], r["text"]))
        for r in idx.chunks_containing(sha, needles or []):
            if r["chunk_id"] not in seen_chunks:
                seen_chunks.add(r["chunk_id"])
                candidates.append((0, r["path"], r["text"]))
        whole = pinned or intent in ("impact", "rationale", "commit_lookup", "file_history", "first_commits")
        for f in files:
            focused = any(f["path"] == p or f["path"].startswith(p.rstrip("/") + "/") or f["old_path"] == p
                          for p in focus_paths)
            if not (focused or whole) or f["binary"] or f["text_skipped"]:
                continue
            text = idx.file_diff(f["id"])
            if text:
                candidates.append((1 if focused else 2, f["path"], text + ("[... diff truncated at index time ...]\n" if f["truncated"] else "")))
        for _, path, text in sorted(candidates, key=lambda c: c[0]):
            if budget <= 200:
                break
            if path in diffs and text in diffs[path]:
                continue
            piece = text if len(text) <= budget else _cut(text, budget)
            diffs[path] = (diffs[path] + piece) if path in diffs and piece not in diffs[path] else piece
            budget -= len(piece)
        return EvidenceItem(eid=eid, sha=sha, metadata_text="\n".join(meta), message=message, diffs=diffs,
                            changed_paths=changed)


def _cut(text: str, n: int) -> str:
    cut = text[:n]
    nl = cut.rfind("\n")
    if nl > n // 2:
        cut = cut[: nl + 1]
    return cut + "[... excerpt truncated ...]\n"
