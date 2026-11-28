"""Anonymous cloning and updating of public GitHub repositories (full history, bare)."""

from __future__ import annotations

import shutil
from pathlib import Path

from .gitcmd import GitError, git_text, run_git

_AUTH_HINTS = (
    "authentication failed", "could not read username", "terminal prompts disabled",
    "repository not found", "returned error: 401", "returned error: 403", "returned error: 404",
    "access denied", "permission denied",
)


class RepoAccessError(RuntimeError):
    """The repository could not be read anonymously (missing, private, or unreachable)."""


def _explain(err: GitError, remote: str) -> RepoAccessError:
    low = err.stderr.lower()
    if any(h in low for h in _AUTH_HINTS):
        return RepoAccessError(
            f"{remote} could not be read without authentication. It either does not exist or is "
            "private; only public repositories are supported."
        )
    return RepoAccessError(f"Could not fetch {remote}: {err.stderr.strip()[:400]}")


def check_public(remote: str, timeout: float = 60) -> str | None:
    """Confirm the repository is anonymously readable. Returns the default branch name if known."""
    try:
        out = git_text(None, ["ls-remote", "--symref", "--", remote, "HEAD"], timeout=timeout)
    except GitError as e:
        raise _explain(e, remote) from e
    for line in out.splitlines():
        if line.startswith("ref: ") and line.endswith("\tHEAD"):
            ref = line[len("ref: "):].split("\t", 1)[0]
            return ref.removeprefix("refs/heads/")
    if not out.strip():
        raise RepoAccessError(f"{remote} has no commits.")
    return None


def clone_or_update(remote: str, git_dir: Path, timeout: float | None = None) -> bool:
    """Ensure `git_dir` is a complete (non-shallow) bare mirror of the remote's branches and tags.

    Returns True if a fresh clone was made, False if an existing clone was updated.
    """
    default_branch = check_public(remote)
    fresh = not (git_dir / "HEAD").exists()
    if fresh:
        if git_dir.exists():
            shutil.rmtree(git_dir)
        git_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp = git_dir.with_name(git_dir.name + ".partial")
        if tmp.exists():
            shutil.rmtree(tmp)
        try:
            run_git(None, ["clone", "--bare", "--quiet", "--no-local", "--", remote, str(tmp)], timeout=timeout)
        except GitError as e:
            shutil.rmtree(tmp, ignore_errors=True)
            raise _explain(e, remote) from e
        tmp.rename(git_dir)
    else:
        try:
            run_git(git_dir, [
                "fetch", "--quiet", "--prune", "--force", "--", remote,
                "+refs/heads/*:refs/heads/*", "+refs/tags/*:refs/tags/*",
            ], timeout=timeout)
        except GitError as e:
            raise _explain(e, remote) from e
        if default_branch:
            run_git(git_dir, ["symbolic-ref", "HEAD", f"refs/heads/{default_branch}"], check=False)

    if git_text(git_dir, ["rev-parse", "--is-shallow-repository"]).strip() == "true":
        try:
            run_git(git_dir, ["fetch", "--quiet", "--unshallow", "--", remote], timeout=timeout)
        except GitError as e:
            raise _explain(e, remote) from e
    return fresh
