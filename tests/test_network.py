"""Optional: real anonymous fetch from github.com. Run with `pytest -m network`."""

import pytest

from gitrag.fetch import RepoAccessError
from gitrag.rag import RepoRAG

pytestmark = pytest.mark.network


def test_index_public_repo(tmp_path):
    rag = RepoRAG("https://github.com/octocat/Hello-World", data_dir=tmp_path)
    try:
        stats = rag.sync()
    except RepoAccessError as e:  # offline sandbox
        pytest.skip(str(e))
    assert stats.total_commits >= 3
    roots = [r["sha"] for r in rag.index.roots()]
    assert "553c2077f0edc3d5dc5d17262f6aa498e69d6f8e" in roots
    res = rag.ask("What was the first commit?", use_llm=False)
    assert res.extractive[0]["sha"] == "553c2077f0edc3d5dc5d17262f6aa498e69d6f8e"


def test_missing_repo_is_reported_as_not_public(tmp_path):
    rag = RepoRAG("https://github.com/octocat/this-repo-does-not-exist-9f3a1c", data_dir=tmp_path)
    with pytest.raises(RepoAccessError, match="without authentication|Could not fetch"):
        rag.sync()
