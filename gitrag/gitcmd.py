"""Running git safely: no credentials, no user config, no repository-defined programs."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Iterator, Sequence

# Environment variables that could supply credentials or redirect git to other programs.
_STRIP_ENV_PREFIXES = ("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
_STRIP_ENV = {
    "GIT_ASKPASS", "SSH_ASKPASS", "GIT_SSH", "GIT_SSH_COMMAND", "GIT_CONFIG_COUNT",
    "GIT_CONFIG_PARAMETERS", "GIT_CONFIG", "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_EXTERNAL_DIFF",
    "GIT_PAGER", "GIT_TRACE", "GIT_CURL_VERBOSE",
}

# Applied to every invocation. Empty values reset multi-valued keys.
_SAFE_CONFIG = (
    "credential.helper=",
    "core.askPass=",
    "http.extraHeader=",
    "core.quotePath=false",
    "core.pager=cat",
    "log.showSignature=false",
    "i18n.logOutputEncoding=UTF-8",
)


class GitError(RuntimeError):
    def __init__(self, args: Sequence[str], returncode: int, stderr: str):
        self.git_args = list(args)
        self.returncode = returncode
        self.stderr = stderr
        super().__init__(f"git {' '.join(args[:3])}... failed ({returncode}): {stderr.strip()[:500]}")


def git_env() -> dict[str, str]:
    env = {
        k: v for k, v in os.environ.items()
        if k not in _STRIP_ENV and not k.startswith(_STRIP_ENV_PREFIXES)
    }
    env.update({
        "GIT_TERMINAL_PROMPT": "0",      # never prompt for a username/password
        "GCM_INTERACTIVE": "never",       # Git Credential Manager
        "GIT_CONFIG_NOSYSTEM": "1",       # ignore /etc/gitconfig
        "GIT_CONFIG_GLOBAL": os.devnull,  # ignore ~/.gitconfig (tokens, insteadOf rewrites)
        "LC_ALL": "C",
        "LANG": "C",
    })
    return env


def _argv(git_dir: Path | None, args: Sequence[str]) -> list[str]:
    argv = ["git"]
    for kv in _SAFE_CONFIG:
        argv += ["-c", kv]
    if git_dir is not None:
        argv += ["--git-dir", str(git_dir)]
    argv += list(args)
    return argv


def run_git(git_dir: Path | None, args: Sequence[str], *, timeout: float | None = None,
            check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        _argv(git_dir, args), env=git_env(), stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout,
    )
    if check and proc.returncode != 0:
        raise GitError(args, proc.returncode, proc.stderr.decode("utf-8", "replace"))
    return proc


def git_text(git_dir: Path | None, args: Sequence[str], **kw) -> str:
    return run_git(git_dir, args, **kw).stdout.decode("utf-8", "replace")


def stream_git(git_dir: Path, args: Sequence[str]) -> Iterator[bytes]:
    """Yield raw stdout lines (including the trailing newline) of a long-running git command."""
    proc = subprocess.Popen(
        _argv(git_dir, args), env=git_env(), stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=1 << 20,
    )
    assert proc.stdout is not None and proc.stderr is not None
    try:
        for line in proc.stdout:
            yield line
    finally:
        proc.stdout.close()
        stderr = proc.stderr.read().decode("utf-8", "replace")
        proc.stderr.close()
        rc = proc.wait()
    if rc != 0:
        raise GitError(args, rc, stderr)


def stream_git_records(git_dir: Path, args: Sequence[str], sep: bytes = b"\x00") -> Iterator[bytes]:
    """Yield `sep`-terminated records from a git command's stdout without buffering it all."""
    buf = b""
    proc = subprocess.Popen(
        _argv(git_dir, args), env=git_env(), stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None
    try:
        while True:
            chunk = proc.stdout.read(1 << 20)
            if not chunk:
                break
            buf += chunk
            *records, buf = buf.split(sep)
            yield from records
        if buf.strip():
            yield buf
    finally:
        proc.stdout.close()
        stderr = proc.stderr.read().decode("utf-8", "replace")
        proc.stderr.close()
        rc = proc.wait()
    if rc != 0:
        raise GitError(args, rc, stderr)
