"""Streaming extraction of commit metadata and per-file diffs from a git repository."""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

from .gitcmd import stream_git, stream_git_records

_META_FORMAT = "%H%x1f%P%x1f%an%x1f%ae%x1f%aI%x1f%at%x1f%cn%x1f%ce%x1f%cI%x1f%ct%x1f%B"
_N_META_FIELDS = 11

# Diff text for these files is not stored (stats still are): lockfiles and minified/generated output.
DEFAULT_SKIP_TEXT_GLOBS = (
    "*.lock", "package-lock.json", "npm-shrinkwrap.json", "pnpm-lock.yaml", "go.sum",
    "*.min.js", "*.min.css", "*.map", "*.pb.go", "*_pb2.py",
)


@dataclass
class CommitMeta:
    sha: str
    parents: list[str]
    author_name: str
    author_email: str
    author_date: str
    author_ts: int
    committer_name: str
    committer_email: str
    committer_date: str
    committer_ts: int
    message: str

    @property
    def subject(self) -> str:
        return self.message.split("\n", 1)[0].strip()

    @property
    def body(self) -> str:
        parts = self.message.split("\n", 1)
        return parts[1].strip("\n") if len(parts) > 1 else ""


@dataclass
class FileDiff:
    path: str
    old_path: str | None = None
    status: str = "M"            # A added, D deleted, M modified, R renamed, C copied
    additions: int = 0
    deletions: int = 0
    binary: bool = False
    text_parts: list[str] = field(default_factory=list)
    text_bytes: int = 0
    truncated: bool = False
    text_skipped: str | None = None

    @property
    def text(self) -> str:
        return "".join(self.text_parts)


@dataclass
class CommitDiff:
    sha: str
    files: list[FileDiff] = field(default_factory=list)


@dataclass
class DiffLimits:
    max_file_bytes: int = 64_000
    max_commit_bytes: int = 2_000_000
    skip_text_globs: Sequence[str] = DEFAULT_SKIP_TEXT_GLOBS
    merge_diff_text: bool = False


def iter_commit_meta(git_dir: Path, revs: Sequence[str]) -> Iterator[CommitMeta]:
    """Yield commits oldest-first (parents before children)."""
    args = ["log", "-z", "--topo-order", "--reverse", f"--format={_META_FORMAT}", *revs, "--"]
    for rec in stream_git_records(git_dir, args, b"\x00"):
        if not rec.strip():
            continue
        fields = rec.decode("utf-8", "replace").split("\x1f", _N_META_FIELDS - 1)
        if len(fields) != _N_META_FIELDS:
            continue
        sha, parents, an, ae, ad, at, cn, ce, cd, ct, msg = fields
        yield CommitMeta(
            sha=sha.strip(), parents=parents.split(), author_name=an, author_email=ae,
            author_date=ad, author_ts=int(at or 0), committer_name=cn, committer_email=ce,
            committer_date=cd, committer_ts=int(ct or 0), message=msg.rstrip("\n"),
        )


_ESCAPES = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, '"': 34, "\\": 92}


def unquote_git_path(s: str) -> str:
    """Undo git's C-style quoting of unusual path names ("a/caf\\303\\251.txt")."""
    if len(s) < 2 or not (s.startswith('"') and s.endswith('"')):
        return s
    body, out, i = s[1:-1], bytearray(), 0
    while i < len(body):
        c = body[i]
        if c == "\\" and i + 1 < len(body):
            nxt = body[i + 1]
            if nxt in _ESCAPES:
                out.append(_ESCAPES[nxt])
                i += 2
                continue
            if i + 4 <= len(body) and all(ch in "01234567" for ch in body[i + 1:i + 4]):
                out.append(int(body[i + 1:i + 4], 8))
                i += 4
                continue
        out.extend(c.encode("utf-8"))
        i += 1
    return out.decode("utf-8", "replace")


def _strip_prefix(p: str, prefix: str) -> str:
    p = unquote_git_path(p.rstrip("\t").rstrip("\n"))
    return p[len(prefix):] if p.startswith(prefix) else p


def _paths_from_diff_git(rest: str) -> tuple[str, str]:
    """Parse the `a/<old> b/<new>` part of a `diff --git` header."""
    rest = rest.rstrip("\n")
    if rest.startswith('"'):
        end = rest.find('" ', 1)
        while end != -1 and rest[end - 1] == "\\":
            end = rest.find('" ', end + 1)
        if end != -1:
            a, b = rest[: end + 1], rest[end + 2:]
            return _strip_prefix(a, "a/"), _strip_prefix(b, "b/")
    if rest.endswith('"'):
        start = rest.rfind(' "')
        if start != -1:
            return _strip_prefix(rest[:start], "a/"), _strip_prefix(rest[start + 1:], "b/")
    # Unquoted: the common case has identical old/new paths, so split symmetrically.
    if rest.startswith("a/") and (len(rest) - 5) % 2 == 0:
        n = (len(rest) - 5) // 2
        p = rest[2:2 + n]
        if rest == f"a/{p} b/{p}":
            return p, p
    idx = rest.rfind(" b/")
    if idx != -1:
        return _strip_prefix(rest[:idx], "a/"), rest[idx + 3:]
    return rest, rest


class _FileBuilder:
    def __init__(self, header_rest: str):
        self.a_path, self.b_path = _paths_from_diff_git(header_rest)
        self.minus: str | None = None
        self.plus: str | None = None
        self.rename_from: str | None = None
        self.rename_to: str | None = None
        self.copy = False
        self.new_file = False
        self.deleted = False
        self.fd = FileDiff(path="")
        self.in_hunks = False

    def header_line(self, line: str) -> None:
        if line.startswith("@@"):
            self.in_hunks = True
        elif line.startswith("new file mode"):
            self.new_file = True
        elif line.startswith("deleted file mode"):
            self.deleted = True
        elif line.startswith("rename from "):
            self.rename_from = unquote_git_path(line[12:].rstrip("\n"))
        elif line.startswith("rename to "):
            self.rename_to = unquote_git_path(line[10:].rstrip("\n"))
        elif line.startswith("copy from "):
            self.rename_from, self.copy = unquote_git_path(line[10:].rstrip("\n")), True
        elif line.startswith("copy to "):
            self.rename_to, self.copy = unquote_git_path(line[8:].rstrip("\n")), True
        elif line.startswith("--- "):
            v = line[4:].rstrip("\n").rstrip("\t")
            self.minus = None if v == "/dev/null" else _strip_prefix(v, "a/")
            if v == "/dev/null":
                self.new_file = True
        elif line.startswith("+++ "):
            v = line[4:].rstrip("\n").rstrip("\t")
            self.plus = None if v == "/dev/null" else _strip_prefix(v, "b/")
            if v == "/dev/null":
                self.deleted = True
        elif line.startswith("Binary files ") or line.startswith("GIT binary patch"):
            self.fd.binary = True

    def finish(self) -> FileDiff:
        fd = self.fd
        new = self.rename_to or self.plus or self.b_path
        old = self.rename_from or self.minus or self.a_path
        if self.new_file:
            fd.status, fd.path = "A", new
        elif self.deleted:
            fd.status, fd.path = "D", old
        elif self.rename_from is not None:
            fd.status, fd.path, fd.old_path = ("C" if self.copy else "R"), new, old
        else:
            fd.status, fd.path = "M", new
        return fd


def iter_commit_diffs(git_dir: Path, revs: Sequence[str], limits: DiffLimits,
                      merges: set[str] | None = None) -> Iterator[CommitDiff]:
    """Yield per-commit file diffs in the same order as `iter_commit_meta`.

    Merge commits are diffed against their first parent (what the merge brought into the line of
    history); their diff text is only stored if `limits.merge_diff_text` is set.
    """
    args = [
        "log", "-p", "--topo-order", "--reverse", "--format=%x1e%H", "--no-color", "--no-ext-diff",
        "--no-textconv", "-M", "--src-prefix=a/", "--dst-prefix=b/", "--diff-merges=first-parent",
        *revs, "--",
    ]
    commit: CommitDiff | None = None
    fb: _FileBuilder | None = None
    commit_bytes = 0
    keep_text = True

    def close_file() -> None:
        nonlocal fb
        if fb is not None and commit is not None:
            fd = fb.finish()
            if fd.text_skipped is None and _skip_text(fd.path, limits):
                fd.text_parts, fd.text_bytes, fd.text_skipped = [], 0, "generated-or-lockfile"
            commit.files.append(fd)
        fb = None

    for raw in stream_git(git_dir, args):
        if raw.startswith(b"\x1e"):
            close_file()
            if commit is not None:
                yield commit
            sha = raw[1:].strip().decode("ascii", "replace")
            commit = CommitDiff(sha=sha)
            commit_bytes = 0
            keep_text = limits.merge_diff_text or not (merges and sha in merges)
            continue
        if raw.startswith(b"diff --git "):
            close_file()
            fb = _FileBuilder(raw[11:].decode("utf-8", "replace"))
            if not keep_text:
                fb.fd.text_skipped = "merge-commit"
            continue
        if fb is None:
            continue
        line = raw.decode("utf-8", "replace")
        if not fb.in_hunks:
            fb.header_line(line)
            if not fb.in_hunks:
                continue
        fd = fb.fd
        c = line[:1]
        if c == "+":
            fd.additions += 1
        elif c == "-":
            fd.deletions += 1
        if fd.text_skipped is not None or fd.truncated:
            continue
        n = len(raw)
        if fd.text_bytes + n > limits.max_file_bytes or commit_bytes + n > limits.max_commit_bytes:
            fd.truncated = True
            continue
        fd.text_parts.append(line if line.endswith("\n") else line + "\n")
        fd.text_bytes += n
        commit_bytes += n
    close_file()
    if commit is not None:
        yield commit


def _skip_text(path: str, limits: DiffLimits) -> bool:
    name = path.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatch(name, g) for g in limits.skip_text_globs)
