"""User-facing descriptions of the errors the CLI and web server can hit."""

from __future__ import annotations

from .fetch import RepoAccessError
from .gitcmd import GitError
from .llm import LLMError
from .urls import InvalidRepoURL


def describe_error(e: BaseException) -> str | None:
    """A short message for an expected failure, or None for an unexpected one (a bug)."""
    if isinstance(e, (InvalidRepoURL, RepoAccessError, LLMError, ValueError)):
        return str(e)
    if isinstance(e, KeyError):
        return str(e.args[0]) if e.args else "Not found."
    if isinstance(e, GitError):
        return f"git error: {e}"
    try:
        import anthropic
    except ImportError:  # pragma: no cover
        return None
    if isinstance(e, anthropic.AuthenticationError):
        return ("Claude API credentials are missing or invalid. Set ANTHROPIC_API_KEY (or run `ant auth login`), "
                "or switch to retrieval-only mode.")
    if isinstance(e, anthropic.RateLimitError):
        return "Rate limited by the Claude API; try again shortly."
    if isinstance(e, anthropic.APIStatusError):
        return f"The Claude API returned {e.status_code}: {e.message}"
    if isinstance(e, anthropic.APIConnectionError):
        return "Could not reach the Claude API."
    return None
