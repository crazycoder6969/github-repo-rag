"""SQLite (FTS5) index of a repository's full commit history: metadata, messages and diffs."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .gitcmd import GitError, git_text, run_git
from .gitlog import CommitDiff, DiffLimits, iter_commit_diffs, iter_commit_meta

SCHEMA_VERSION = "1"
_TOKENIZER = "porter unicode61 remove_diacritics 2"

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS commits(
    seq INTEGER PRIMARY KEY,
    sha TEXT NOT NULL UNIQUE,
    parents TEXT NOT NULL,
    author_name TEXT, author_email TEXT, author_date TEXT, author_ts INTEGER,
    committer_name TEXT, committer_email TEXT, committer_date TEXT, committer_ts INTEGER,
    subject TEXT, body TEXT, message TEXT,
    is_merge INTEGER NOT NULL DEFAULT 0,
    files_changed INTEGER NOT NULL DEFAULT 0,
    additions INTEGER NOT NULL DEFAULT 0,
    deletions INTEGER NOT NULL DEFAULT 0,
    paths TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS commits_author_ts ON commits(author_ts);
CREATE TABLE IF NOT EXISTS file_changes(
    id INTEGER PRIMARY KEY,
    sha TEXT NOT NULL,
    path TEXT NOT NULL,
    old_path TEXT,
    status TEXT NOT NULL,
    additions INTEGER, deletions INTEGER,
    binary INTEGER NOT NULL DEFAULT 0,
    truncated INTEGER NOT NULL DEFAULT 0,
    text_skipped TEXT
);
CREATE INDEX IF NOT EXISTS fc_sha ON file_changes(sha);
CREATE INDEX IF NOT EXISTS fc_path ON file_changes(path);
CREATE INDEX IF NOT EXISTS fc_old_path ON file_changes(old_path);
CREATE TABLE IF NOT EXISTS diff_chunks(
    id INTEGER PRIMARY KEY,
    file_change_id INTEGER NOT NULL,
    sha TEXT NOT NULL,
    path TEXT NOT NULL,
    chunk_no INTEGER NOT NULL,
    text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS dc_fc ON diff_chunks(file_change_id, chunk_no);
CREATE INDEX IF NOT EXISTS dc_sha ON diff_chunks(sha);
CREATE TABLE IF NOT EXISTS refs(
    name TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    sha TEXT NOT NULL,
    date TEXT,
    message TEXT
);
CREATE VIRTUAL TABLE IF NOT EXISTS commits_fts USING fts5(
    subject, body, paths, content='commits', content_rowid='seq', tokenize='{_TOKENIZER}'
);
CREATE VIRTUAL TABLE IF NOT EXISTS diffs_fts USING fts5(
    path, text, content='diff_chunks', content_rowid='id', tokenize='{_TOKENIZER}'
);
"""


@dataclass
class Filters:
    since_ts: int | None = None
    until_ts: int | None = None
    author: str | None = None
    path_prefix: str | None = None


@dataclass
class BuildStats:
    new_commits: int
    total_commits: int
    rebuilt: bool
    seconds: float


def chunk_diff(text: str, max_chars: int = 2500) -> list[str]:
    """Split a file diff into retrieval chunks along hunk boundaries."""
    if len(text) <= max_chars:
        return [text] if text else []
    hunks: list[str] = []
    cur: list[str] = []
    for line in text.splitlines(keepends=True):
        if line.startswith("@@") and cur:
            hunks.append("".join(cur))
            cur = []
        cur.append(line)
    if cur:
        hunks.append("".join(cur))
    chunks: list[str] = []
    buf = ""
    for h in hunks:
        if len(h) > max_chars:
            if buf:
                chunks.append(buf)
                buf = ""
            piece = ""
            for line in h.splitlines(keepends=True):
                if piece and len(piece) + len(line) > max_chars:
                    chunks.append(piece)
                    piece = ""
                piece += line
            if piece:
                chunks.append(piece)
        elif len(buf) + len(h) > max_chars:
            chunks.append(buf)
            buf = h
        else:
            buf += h
    if buf:
        chunks.append(buf)
    return chunks


def _filter_sql(f: Filters | None, alias: str = "c") -> tuple[str, list]:
    if f is None:
        return "", []
    clauses, params = [], []
    if f.since_ts is not None:
        clauses.append(f"{alias}.author_ts >= ?")
        params.append(f.since_ts)
    if f.until_ts is not None:
        clauses.append(f"{alias}.author_ts < ?")
        params.append(f.until_ts)
    if f.author:
        clauses.append(f"({alias}.author_name LIKE ? ESCAPE '\\' OR {alias}.author_email LIKE ? ESCAPE '\\')")
        pat = "%" + _like_escape(f.author) + "%"
        params += [pat, pat]
    if f.path_prefix:
        p = f.path_prefix.rstrip("/")
        clauses.append(
            f"EXISTS (SELECT 1 FROM file_changes x WHERE x.sha = {alias}.sha AND "
            "(x.path = ? OR x.path LIKE ? ESCAPE '\\' OR x.old_path = ? OR x.old_path LIKE ? ESCAPE '\\'))"
        )
        params += [p, _like_escape(p) + "/%", p, _like_escape(p) + "/%"]
    return (" AND " + " AND ".join(clauses)) if clauses else "", params


def _like_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class Index:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(_SCHEMA)

    def close(self) -> None:
        self.conn.close()

    # ------------------------------------------------------------------ meta
    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, value))

    @property
    def is_built(self) -> bool:
        return self.get_meta("tips") is not None

    def _reset(self) -> None:
        for t in ("commits_fts", "diffs_fts", "diff_chunks", "file_changes", "commits", "refs", "meta"):
            self.conn.execute(f"DROP TABLE IF EXISTS {t}")
        self.conn.executescript(_SCHEMA)

    # ----------------------------------------------------------------- build
    def build(self, git_dir: Path, *, all_branches: bool = False, limits: DiffLimits | None = None,
              force_rebuild: bool = False, progress: Callable[[str], None] | None = None) -> BuildStats:
        t0 = time.time()
        limits = limits or DiffLimits()
        say = progress or (lambda _m: None)
        mode = "branches" if all_branches else "head"
        if mode == "head":
            tips = [git_text(git_dir, ["rev-parse", "--verify", "HEAD^{commit}"]).strip()]
        else:
            tips = sorted(set(git_text(git_dir, ["for-each-ref", "--format=%(objectname)", "refs/heads"]).split()))
        if not tips:
            raise RuntimeError("Repository has no commits to index.")

        old_tips = json.loads(self.get_meta("tips") or "[]")
        rebuild = (
            force_rebuild or self.get_meta("schema") != SCHEMA_VERSION or self.get_meta("mode") != mode
            or self._diff_limits_key(limits) != self.get_meta("limits")
            or (mode == "head" and old_tips and not self._is_ancestor(git_dir, old_tips[0], tips[0]))
        )
        if rebuild:
            if old_tips:
                say("History was rewritten or settings changed; rebuilding the index from scratch.")
            self._reset()
            old_tips = []

        new_count = 0
        if set(tips) != set(old_tips):
            revs = list(tips) + (["--not", *old_tips] if old_tips else [])
            new_count = self._ingest(git_dir, revs, limits, say)

        self._refresh_refs(git_dir)
        self.set_meta("schema", SCHEMA_VERSION)
        self.set_meta("mode", mode)
        self.set_meta("limits", self._diff_limits_key(limits))
        self.set_meta("tips", json.dumps(tips))
        self.set_meta("indexed_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        head = git_text(git_dir, ["symbolic-ref", "--quiet", "HEAD"], check=False).strip()
        self.set_meta("head_ref", head.removeprefix("refs/heads/"))
        self.conn.commit()
        total = self.conn.execute("SELECT COUNT(*) FROM commits").fetchone()[0]
        return BuildStats(new_commits=new_count, total_commits=total, rebuilt=rebuild, seconds=time.time() - t0)

    @staticmethod
    def _diff_limits_key(limits: DiffLimits) -> str:
        return json.dumps([limits.max_file_bytes, limits.max_commit_bytes, list(limits.skip_text_globs),
                           limits.merge_diff_text])

    @staticmethod
    def _is_ancestor(git_dir: Path, old: str, new: str) -> bool:
        try:
            run_git(git_dir, ["cat-file", "-e", f"{old}^{{commit}}"])
        except GitError:
            return False
        return run_git(git_dir, ["merge-base", "--is-ancestor", old, new], check=False).returncode == 0

    def _ingest(self, git_dir: Path, revs: Sequence[str], limits: DiffLimits, say) -> int:
        c = self.conn
        first_seq = (c.execute("SELECT COALESCE(MAX(seq), -1) FROM commits").fetchone()[0]) + 1
        seq = first_seq
        merges: set[str] = set()
        say("Reading commit metadata...")
        for m in iter_commit_meta(git_dir, revs):
            cur = c.execute(
                "INSERT OR IGNORE INTO commits(seq, sha, parents, author_name, author_email, author_date, author_ts,"
                " committer_name, committer_email, committer_date, committer_ts, subject, body, message, is_merge)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (seq, m.sha, " ".join(m.parents), m.author_name, m.author_email, m.author_date, m.author_ts,
                 m.committer_name, m.committer_email, m.committer_date, m.committer_ts, m.subject, m.body,
                 m.message, int(len(m.parents) > 1)),
            )
            if cur.rowcount:
                seq += 1
                if len(m.parents) > 1:
                    merges.add(m.sha)
            if (seq - first_seq) % 5000 == 0:
                c.commit()
        new = seq - first_seq
        say(f"Indexed metadata for {new} commits; reading diffs...")
        done = 0
        for cd in iter_commit_diffs(git_dir, revs, limits, merges):
            self._store_diff(cd)
            done += 1
            if done % 2000 == 0:
                c.commit()
                say(f"  diffs: {done}/{new} commits")
        c.execute(
            "INSERT INTO commits_fts(rowid, subject, body, paths) SELECT seq, subject, body, paths FROM commits"
            " WHERE seq >= ?", (first_seq,),
        )
        c.commit()
        return new

    def _store_diff(self, cd: CommitDiff) -> None:
        c = self.conn
        row = c.execute("SELECT files_changed FROM commits WHERE sha = ?", (cd.sha,)).fetchone()
        if row is None or row["files_changed"]:
            return  # unknown commit, or already stored
        adds = dels = 0
        paths: list[str] = []
        for fd in cd.files:
            cur = c.execute(
                "INSERT INTO file_changes(sha, path, old_path, status, additions, deletions, binary, truncated,"
                " text_skipped) VALUES (?,?,?,?,?,?,?,?,?)",
                (cd.sha, fd.path, fd.old_path, fd.status, fd.additions, fd.deletions, int(fd.binary),
                 int(fd.truncated), fd.text_skipped),
            )
            fc_id = cur.lastrowid
            adds += fd.additions
            dels += fd.deletions
            paths.append(fd.path)
            if fd.old_path and fd.old_path != fd.path:
                paths.append(fd.old_path)
            for n, chunk in enumerate(chunk_diff(fd.text)):
                cur = c.execute(
                    "INSERT INTO diff_chunks(file_change_id, sha, path, chunk_no, text) VALUES (?,?,?,?,?)",
                    (fc_id, cd.sha, fd.path, n, chunk),
                )
                c.execute("INSERT INTO diffs_fts(rowid, path, text) VALUES (?,?,?)", (cur.lastrowid, fd.path, chunk))
        c.execute(
            "UPDATE commits SET files_changed = ?, additions = ?, deletions = ?, paths = ? WHERE sha = ?",
            (len(cd.files), adds, dels, "\n".join(paths), cd.sha),
        )

    def _refresh_refs(self, git_dir: Path) -> None:
        fmt = "%(refname)%00%(objectname)%00%(*objectname)%00%(creatordate:iso-strict)%00%(contents:subject)%00"
        out = git_text(git_dir, ["for-each-ref", f"--format={fmt}", "refs/tags", "refs/heads"])
        self.conn.execute("DELETE FROM refs")
        for line in out.splitlines():
            parts = line.split("\x00")
            if len(parts) < 5:
                continue
            refname, obj, peeled, date, subject = parts[:5]
            kind = "tag" if refname.startswith("refs/tags/") else "branch"
            name = refname.removeprefix("refs/tags/").removeprefix("refs/heads/")
            sha = peeled or obj
            message = subject if (kind == "tag" and peeled) else None  # annotated tags only
            self.conn.execute("INSERT OR REPLACE INTO refs(name, kind, sha, date, message) VALUES (?,?,?,?,?)",
                              (name, kind, sha, date, message))

    # ----------------------------------------------------------------- reads
    def commit(self, sha: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM commits WHERE sha = ?", (sha,)).fetchone()

    def resolve_prefix(self, prefix: str) -> list[str]:
        prefix = prefix.lower()
        rows = self.conn.execute("SELECT sha FROM commits WHERE sha >= ? AND sha < ? LIMIT 2",
                                 (prefix, prefix + "g")).fetchall()
        return [r["sha"] for r in rows]

    def files(self, sha: str) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM file_changes WHERE sha = ? ORDER BY id", (sha,)).fetchall()

    def file_diff(self, file_change_id: int) -> str:
        rows = self.conn.execute("SELECT text FROM diff_chunks WHERE file_change_id = ? ORDER BY chunk_no",
                                 (file_change_id,)).fetchall()
        return "".join(r["text"] for r in rows)

    def ref(self, name: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM refs WHERE name = ?", (name,)).fetchone()

    def refs(self, kind: str | None = None) -> list[sqlite3.Row]:
        q = "SELECT * FROM refs" + (" WHERE kind = ?" if kind else "") + " ORDER BY date"
        return self.conn.execute(q, (kind,) if kind else ()).fetchall()

    def tags_pointing_at(self, sha: str) -> list[str]:
        return [r["name"] for r in self.conn.execute("SELECT name FROM refs WHERE kind = 'tag' AND sha = ?", (sha,))]

    def search_commits(self, match: str, f: Filters | None = None, limit: int = 30) -> list[sqlite3.Row]:
        where, params = _filter_sql(f)
        return self.conn.execute(
            "SELECT c.*, bm25(commits_fts, 4.0, 1.5, 1.0) AS score FROM commits_fts"
            " JOIN commits c ON c.seq = commits_fts.rowid"
            f" WHERE commits_fts MATCH ? {where} ORDER BY score LIMIT ?",
            [match, *params, limit],
        ).fetchall()

    def search_diffs(self, match: str, f: Filters | None = None, limit: int = 40,
                     order: str = "score") -> list[sqlite3.Row]:
        where, params = _filter_sql(f)
        order_sql = {"score": "score", "oldest": "c.seq ASC", "newest": "c.seq DESC"}[order]
        return self.conn.execute(
            "SELECT d.id AS chunk_id, d.sha, d.path, d.text, d.file_change_id, bm25(diffs_fts, 2.0, 1.0) AS score"
            " FROM diffs_fts JOIN diff_chunks d ON d.id = diffs_fts.rowid JOIN commits c ON c.sha = d.sha"
            f" WHERE diffs_fts MATCH ? {where} ORDER BY {order_sql} LIMIT ?",
            [match, *params, limit],
        ).fetchall()

    def chunks_containing(self, sha: str, needles: Sequence[str], limit: int = 6) -> list[sqlite3.Row]:
        """Diff chunks of one commit that contain any of `needles` (case-insensitive substring)."""
        needles = [n for n in needles if len(n) >= 3][:12]
        if not needles:
            return []
        cond = " OR ".join("instr(lower(text), ?) > 0" for _ in needles)
        return self.conn.execute(
            f"SELECT id AS chunk_id, sha, path, text, file_change_id FROM diff_chunks WHERE sha = ? AND ({cond})"
            " ORDER BY id LIMIT ?", [sha, *[n.lower() for n in needles], limit],
        ).fetchall()

    def path_history(self, path: str, f: Filters | None = None, limit: int = 50,
                     newest_first: bool = False) -> list[sqlite3.Row]:
        p = path.rstrip("/")
        where, params = _filter_sql(f)
        order = "DESC" if newest_first else "ASC"
        return self.conn.execute(
            "SELECT DISTINCT c.* FROM commits c JOIN file_changes x ON x.sha = c.sha"
            " WHERE (x.path = ? OR x.path LIKE ? ESCAPE '\\' OR x.old_path = ? OR x.old_path LIKE ? ESCAPE '\\')"
            f" {where} ORDER BY c.seq {order} LIMIT ?",
            [p, _like_escape(p) + "/%", p, _like_escape(p) + "/%", *params, limit],
        ).fetchall()

    def path_aliases(self, path: str, max_depth: int = 6) -> dict[str, str]:
        """Other names of a file or directory, following renames in both directions.

        Returns {alias: sha of the renaming commit}. Copies are not followed.
        """
        start = path.rstrip("/")
        found: dict[str, str] = {}
        frontier = [start]
        for _ in range(max_depth):
            nxt: list[str] = []
            for q in frontier:
                edges = self.conn.execute(
                    "SELECT old_path AS other, sha FROM file_changes WHERE status = 'R' AND path = ?"
                    " UNION ALL SELECT path AS other, sha FROM file_changes WHERE status = 'R' AND old_path = ?",
                    (q, q)).fetchall()
                if not edges:  # maybe a directory: derive the renamed parent directory from its files
                    pat = _like_escape(q) + "/%"
                    rows = self.conn.execute(
                        "SELECT path, old_path, sha FROM file_changes WHERE status = 'R' AND path LIKE ? ESCAPE '\\'"
                        " UNION ALL SELECT old_path, path, sha FROM file_changes WHERE status = 'R'"
                        " AND old_path LIKE ? ESCAPE '\\' LIMIT 5000", (pat, pat)).fetchall()
                    for r in rows:
                        suffix = r[0][len(q) + 1:]
                        other = r[1]
                        if other.endswith("/" + suffix):
                            d = other[: -len(suffix) - 1]
                            if d and d != q:
                                edges.append({"other": d, "sha": r[2]})
                for e in edges:
                    o = e["other"]
                    if o and o != start and o not in found:
                        found[o] = e["sha"]
                        nxt.append(o)
            if not nxt:
                break
            frontier = nxt
        return found

    def count_path(self, path: str, f: Filters | None = None) -> int:
        p = path.rstrip("/")
        where, params = _filter_sql(f)
        return self.conn.execute(
            "SELECT COUNT(DISTINCT c.sha) FROM commits c JOIN file_changes x ON x.sha = c.sha"
            " WHERE (x.path = ? OR x.path LIKE ? ESCAPE '\\' OR x.old_path = ? OR x.old_path LIKE ? ESCAPE '\\')"
            f" {where}", [p, _like_escape(p) + "/%", p, _like_escape(p) + "/%", *params],
        ).fetchone()[0]

    def list_commits(self, f: Filters | None = None, limit: int = 50, newest_first: bool = False,
                     merges: bool | None = None) -> list[sqlite3.Row]:
        where, params = _filter_sql(f)
        if merges is not None:
            where += " AND c.is_merge = ?"
            params.append(int(merges))
        order = "DESC" if newest_first else "ASC"
        return self.conn.execute(
            f"SELECT c.* FROM commits c WHERE 1=1 {where} ORDER BY c.seq {order} LIMIT ?", [*params, limit]
        ).fetchall()

    def count_commits(self, f: Filters | None = None) -> int:
        where, params = _filter_sql(f)
        return self.conn.execute(f"SELECT COUNT(*) FROM commits c WHERE 1=1 {where}", params).fetchone()[0]

    def roots(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM commits WHERE parents = '' ORDER BY seq").fetchall()

    def path_exists(self, path: str) -> bool:
        p = path.rstrip("/")
        return self.conn.execute(
            "SELECT 1 FROM file_changes WHERE path = ? OR old_path = ? OR path LIKE ? ESCAPE '\\' LIMIT 1",
            (p, p, _like_escape(p) + "/%"),
        ).fetchone() is not None

    def paths_ending_with(self, suffix: str, limit: int = 5) -> list[str]:
        s = suffix.lstrip("/")
        rows = self.conn.execute(
            "SELECT DISTINCT path FROM file_changes WHERE path = ? OR path LIKE ? ESCAPE '\\' LIMIT ?",
            (s, "%/" + _like_escape(s), limit),
        ).fetchall()
        return [r["path"] for r in rows]

    def overview(self) -> dict:
        c = self.conn
        n = c.execute("SELECT COUNT(*) FROM commits").fetchone()[0]
        first = c.execute("SELECT sha, author_date, subject FROM commits ORDER BY seq LIMIT 1").fetchone()
        last = c.execute("SELECT sha, author_date, subject FROM commits ORDER BY seq DESC LIMIT 1").fetchone()
        dr = c.execute("SELECT MIN(author_ts), MAX(author_ts) FROM commits").fetchone()
        authors = c.execute(
            "SELECT author_name, COUNT(*) n FROM commits GROUP BY author_name ORDER BY n DESC LIMIT 15").fetchall()
        top_dirs = c.execute(
            "SELECT CASE WHEN instr(path, '/') > 0 THEN substr(path, 1, instr(path, '/')) ELSE path END AS top,"
            " COUNT(*) n FROM file_changes GROUP BY top ORDER BY n DESC LIMIT 40").fetchall()
        tags = c.execute("SELECT name, date FROM refs WHERE kind = 'tag' ORDER BY date DESC LIMIT 40").fetchall()
        return {
            "commit_count": n,
            "merge_count": c.execute("SELECT COUNT(*) FROM commits WHERE is_merge = 1").fetchone()[0],
            "root_commits": [r["sha"] for r in self.roots()],
            "first_commit": dict(first) if first else None,
            "last_commit": dict(last) if last else None,
            "author_ts_range": [dr[0], dr[1]],
            "top_authors": [(r["author_name"], r["n"]) for r in authors],
            "top_level_paths": [r["top"] for r in top_dirs],
            "recent_tags": [r["name"] for r in tags],
            "tag_count": c.execute("SELECT COUNT(*) FROM refs WHERE kind = 'tag'").fetchone()[0],
            "mode": self.get_meta("mode"),
            "head_ref": self.get_meta("head_ref"),
            "indexed_at": self.get_meta("indexed_at"),
        }


def iter_rows(rows: Iterable[sqlite3.Row]) -> list[dict]:
    return [dict(r) for r in rows]
