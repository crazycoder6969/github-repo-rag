import pytest

from gitrag.gitlog import _paths_from_diff_git, unquote_git_path
from gitrag.index import chunk_diff
from gitrag.urls import InvalidRepoURL, parse_github_url


@pytest.mark.parametrize("url", [
    "https://github.com/pallets/flask",
    "https://github.com/pallets/flask.git",
    "https://github.com/pallets/flask/",
    "http://github.com/pallets/flask",
    "https://www.github.com/pallets/flask",
    "github.com/pallets/flask",
    "https://github.com/pallets/flask/tree/main/src/flask",
    "https://github.com/pallets/flask/commit/abc123",
    "git@github.com:pallets/flask.git",
    "pallets/flask",
    "  https://github.com/pallets/flask  ",
])
def test_valid_urls(url):
    ref = parse_github_url(url)
    assert (ref.owner, ref.name) == ("pallets", "flask")
    assert ref.clone_url == "https://github.com/pallets/flask.git"


@pytest.mark.parametrize("url", [
    "",
    "https://gitlab.com/pallets/flask",
    "https://github.com/pallets",
    "https://token@github.com/pallets/flask",
    "https://user:pass@github.com/pallets/flask",
    "ftp://github.com/pallets/flask",
    "https://github.com/-bad/flask",
    "https://github.com/pallets/..",
    "https://github.com.evil.com/pallets/flask",
    "https://github.com/pallets/fla sk",
    "file:///etc/passwd",
])
def test_invalid_urls(url):
    with pytest.raises(InvalidRepoURL):
        parse_github_url(url)


def test_unquote_git_path():
    assert unquote_git_path('"caf\\303\\251.txt"') == "café.txt"
    assert unquote_git_path('"a\\tb"') == "a\tb"
    assert unquote_git_path("plain.txt") == "plain.txt"


def test_paths_from_diff_git_header():
    assert _paths_from_diff_git("a/src/x.py b/src/x.py\n") == ("src/x.py", "src/x.py")
    assert _paths_from_diff_git("a/dir with space/f b/dir with space/f") == ("dir with space/f", "dir with space/f")
    assert _paths_from_diff_git('"a/caf\\303\\251" "b/caf\\303\\251"') == ("café", "café")


def test_chunk_diff_splits_on_hunks():
    hunk = "@@ -1,3 +1,3 @@\n" + "".join(f"+line {i}\n" for i in range(50))
    chunks = chunk_diff(hunk * 6, max_chars=1000)
    assert len(chunks) > 1
    assert "".join(chunks) == hunk * 6
    assert all(len(c) <= 1000 for c in chunks)
