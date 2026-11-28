"""Validation and normalisation of GitHub repository URLs.

Only public repositories on github.com are supported, and URLs that carry
credentials are rejected outright: the tool never authenticates.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

_OWNER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_REPO_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
_SSH_RE = re.compile(r"^(?:ssh://)?git@github\.com[:/](?P<path>.+)$", re.IGNORECASE)
_SHORTHAND_RE = re.compile(r"^(?P<owner>[A-Za-z0-9-]+)/(?P<repo>[A-Za-z0-9._-]+)$")
_ALLOWED_HOSTS = {"github.com", "www.github.com"}


class InvalidRepoURL(ValueError):
    """Raised when a string is not a usable public GitHub repository URL."""


@dataclass(frozen=True)
class RepoRef:
    owner: str
    name: str

    @property
    def slug(self) -> str:
        return f"{self.owner}/{self.name}"

    @property
    def clone_url(self) -> str:
        return f"https://github.com/{self.owner}/{self.name}.git"

    @property
    def web_url(self) -> str:
        return f"https://github.com/{self.owner}/{self.name}"

    @property
    def storage_key(self) -> str:
        # GitHub owner/repo names are case-insensitive.
        return f"{self.owner.lower()}__{self.name.lower()}"


def parse_github_url(url: str) -> RepoRef:
    """Parse and validate a GitHub repository reference.

    Accepted forms::

        https://github.com/owner/repo[.git][/tree/main/...]
        http://github.com/owner/repo           (upgraded to https)
        github.com/owner/repo
        git@github.com:owner/repo.git          (fetched over anonymous https)
        owner/repo
    """
    if not isinstance(url, str) or not url.strip():
        raise InvalidRepoURL("Repository URL is empty.")
    raw = url.strip()
    if any(c.isspace() for c in raw):
        raise InvalidRepoURL("Repository URL must not contain whitespace.")

    path: str
    ssh = _SSH_RE.match(raw)
    short = _SHORTHAND_RE.match(raw)
    if ssh:
        path = ssh.group("path")
    elif short and "." not in short.group("owner"):
        path = raw
    else:
        candidate = raw if "://" in raw else f"https://{raw}"
        parts = urlsplit(candidate)
        if parts.scheme not in ("http", "https"):
            raise InvalidRepoURL(f"Unsupported URL scheme {parts.scheme!r}; use https://github.com/<owner>/<repo>.")
        if parts.username is not None or parts.password is not None or "@" in parts.netloc:
            raise InvalidRepoURL("URLs containing credentials are not accepted: only public repositories are supported, without authentication.")
        host = (parts.hostname or "").lower()
        if host not in _ALLOWED_HOSTS:
            raise InvalidRepoURL(f"Only github.com repositories are supported (got host {host or '<none>'!r}).")
        if parts.port not in (None, 443, 80):
            raise InvalidRepoURL("Unexpected port in GitHub URL.")
        path = parts.path

    segments = [s for s in path.split("/") if s]
    if len(segments) < 2:
        raise InvalidRepoURL("URL must point to a repository: https://github.com/<owner>/<repo>.")
    owner, name = segments[0], segments[1]
    if name.lower().endswith(".git"):
        name = name[:-4]
    if not _OWNER_RE.match(owner):
        raise InvalidRepoURL(f"Invalid GitHub owner name {owner!r}.")
    if not _REPO_RE.match(name) or name in {".", ".."}:
        raise InvalidRepoURL(f"Invalid GitHub repository name {name!r}.")
    return RepoRef(owner=owner, name=name)
