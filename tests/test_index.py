from gitrag.gitcmd import run_git
from gitrag.index import Index

from conftest import _git, commit_all


def test_full_history_indexed_in_order(demo_index):
    idx, shas, _ = demo_index
    rows = idx.conn.execute("SELECT sha, seq FROM commits ORDER BY seq").fetchall()
    assert rows[0]["sha"] == shas["initial"]
    assert rows[-1]["sha"] == shas["delete_logo"]
    assert len(rows) == 10
    assert [r["sha"] for r in idx.roots()] == [shas["initial"]]


def test_file_changes(demo_index):
    idx, shas, _ = demo_index
    (ren,) = idx.files(shas["rename"])
    assert (ren["status"], ren["path"], ren["old_path"]) == ("R", "src/settings.py", "src/config.py")
    fix = idx.files(shas["fix_empty"])[0]
    assert (fix["status"], fix["additions"], fix["deletions"]) == ("M", 4, 1)
    assets = {f["path"]: f for f in idx.files(shas["assets"])}
    assert assets["logo.bin"]["binary"] == 1
    assert "docs dir/notes café.md" in assets
    (deleted,) = idx.files(shas["delete_logo"])
    assert (deleted["status"], deleted["path"]) == ("D", "logo.bin")


def test_diff_text_and_merge(demo_index):
    idx, shas, _ = demo_index
    fix = idx.files(shas["fix_empty"])[0]
    assert "+    if not data.strip():" in idx.file_diff(fix["id"])
    merge = idx.commit(shas["merge"])
    assert merge["is_merge"] == 1
    (mf,) = idx.files(shas["merge"])
    assert mf["path"] == "src/cache.py" and mf["text_skipped"] == "merge-commit"


def test_refs_and_metadata(demo_index):
    idx, shas, _ = demo_index
    tag = idx.ref("v1.0.0")
    assert tag["kind"] == "tag" and tag["sha"] == shas["fix_empty"] and tag["message"] == "Release 1.0.0"
    row = idx.commit(shas["rename"])
    assert row["author_name"] == "Bob Maintainer"
    assert row["author_date"] == "2020-03-01T12:00:00+00:00"
    assert idx.resolve_prefix(shas["rename"][:8]) == [shas["rename"]]


def test_fts_search(demo_index):
    idx, shas, _ = demo_index
    hits = [r["sha"] for r in idx.search_commits('"toml"')]
    assert shas["add_config"] in hits
    dhits = [r["sha"] for r in idx.search_diffs('"cache"')]
    assert shas["feature"] in dhits


def test_incremental_update_and_rewrite(tmp_path):
    from conftest import make_repo
    shas = make_repo(tmp_path)
    src = tmp_path / "src_repo"
    git_dir = tmp_path / "mirror.git"
    run_git(None, ["clone", "--bare", "--quiet", "--", str(src), str(git_dir)])
    idx = Index(tmp_path / "i.sqlite")
    first = idx.build(git_dir)
    assert first.total_commits == 10 and first.rebuilt

    (src / "NEW.md").write_text("new\n")
    new_sha = commit_all(src, "Add NEW file", "2021-01-01T00:00:00+00:00")
    run_git(git_dir, ["fetch", "--quiet", "--", str(src), "+refs/heads/*:refs/heads/*"])
    second = idx.build(git_dir)
    assert (second.new_commits, second.total_commits, second.rebuilt) == (1, 11, False)
    assert idx.commit(new_sha)["seq"] == 10
    assert idx.search_commits('"new"')

    # Rewrite history (drop the last commit): the index must be rebuilt, not appended to.
    _git(src, "reset", "-q", "--hard", "HEAD~2")
    (src / "OTHER.md").write_text("other\n")
    other = commit_all(src, "Different history", "2021-02-01T00:00:00+00:00")
    run_git(git_dir, ["fetch", "--quiet", "--force", "--", str(src), "+refs/heads/*:refs/heads/*"])
    third = idx.build(git_dir)
    assert third.rebuilt
    assert idx.commit(new_sha) is None and idx.commit(shas["delete_logo"]) is None
    assert idx.commit(other) is not None
    idx.close()
