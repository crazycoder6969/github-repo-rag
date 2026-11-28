"""gitrag: a retrieval-augmented, source-cited question-answering tool for a public GitHub repository's
full commit history."""

from .rag import RepoRAG, Result
from .urls import InvalidRepoURL, RepoRef, parse_github_url

__all__ = ["RepoRAG", "Result", "InvalidRepoURL", "RepoRef", "parse_github_url"]
__version__ = "0.1.0"
