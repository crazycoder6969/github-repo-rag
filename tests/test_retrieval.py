from gitrag.planner import date_range, heuristic_plan
from gitrag.retrieval import Retriever, code_like, fts_query


def test_date_range():
    assert [d.isoformat() for d in date_range("2020")] == ["2020-01-01", "2021-01-01"]
    assert [d.isoformat() for d in date_range("March 2020")] == ["2020-03-01", "2020-04-01"]
    assert [d.isoformat() for d in date_range("2020-12")] == ["2020-12-01", "2021-01-01"]
    assert [d.isoformat() for d in date_range("Mar 15, 2020")] == ["2020-03-15", "2020-03-16"]
    assert date_range("12345") is None


def test_fts_query_is_quoted():
    q = fts_query(['load_config', 'a "quoted" OR NEAR(x'])
    assert '"load"' in q and '"config"' in q and '"load config"' in q
    assert "NEAR(" not in q


def test_code_like():
    assert code_like("TimedSerializer") and code_like("load_config") and code_like("os.path")
    assert not code_like("timeout") and not code_like("1.2.3") and not code_like("v2.0")


def test_plan_detects_sha_path_dates_and_intent(demo_index):
    idx, shas, _ = demo_index
    p = heuristic_plan(f"What changed in {shas['fix_empty'][:9]}?", idx)
    assert p.intent == "commit_lookup" and p.commit_refs == [shas["fix_empty"][:9]]

    p = heuristic_plan("What is the history of settings.py between January 2020 and March 2020?", idx)
    assert p.paths == ["src/settings.py"]
    assert (p.since, p.until) == ("2020-01-01", "2020-04-01")

    p = heuristic_plan("Why was the config file loader changed to handle empty files?", idx)
    assert p.intent == "rationale"

    assert heuristic_plan("What was the very first commit?", idx).intent == "first_commits"
    assert heuristic_plan("What did Bob Maintainer change?", idx).authors == ["Bob Maintainer"]
    assert "v1.0.0" in heuristic_plan("What is in release v1.0.0?", idx).commit_refs


def test_retrieval_finds_rationale_commit(demo_index):
    idx, shas, git_dir = demo_index
    r = Retriever(idx, git_dir, "demo/demo")
    pack = r.retrieve(heuristic_plan("Why does load_config return an empty dict for empty files?", idx))
    assert pack.items[0].sha == shas["fix_empty"]
    first = pack.items[0]
    assert "Fixes #12" in first.message
    assert any("if not data.strip():" in d for d in first.diffs.values())
    assert "Total commits indexed: 10" in pack.facts


def test_retrieval_pickaxe_finds_introduction(demo_index):
    idx, shas, git_dir = demo_index
    r = Retriever(idx, git_dir, "demo/demo")
    q = "When was DEFAULT_TIMEOUT introduced?"
    pack = r.retrieve(heuristic_plan(q, idx), q)
    assert pack.items[0].sha == shas["timeout_no_reason"]
    assert f"earliest {shas['timeout_no_reason']}" in pack.facts


def test_retrieval_path_history_follows_rename(demo_index):
    idx, shas, git_dir = demo_index
    r = Retriever(idx, git_dir, "demo/demo")
    pack = r.retrieve(heuristic_plan("Show the history of src/config.py", idx))
    got = {i.sha for i in pack.items}
    assert {shas["add_config"], shas["rename"]} <= got


def test_retrieval_unknown_reference_is_reported(demo_index):
    idx, _, git_dir = demo_index
    r = Retriever(idx, git_dir)
    pack = r.retrieve(heuristic_plan("What happened in nonexistent/file.rs?", idx))
    assert not any(i for i in pack.items if "nonexistent" in " ".join(i.changed_paths))


def test_release_range(demo_index):
    idx, shas, git_dir = demo_index
    r = Retriever(idx, git_dir)
    pack = r.retrieve(heuristic_plan("What went into release v1.0.0?", idx))
    got = {i.sha for i in pack.items}
    assert {shas["initial"], shas["add_config"], shas["rename"], shas["fix_empty"]} <= got
    assert any("in release range" in w for i in pack.items for w in i.why)
    assert "v1.0.0 ->" in pack.facts


def test_path_history_follows_rename_backwards(demo_index):
    idx, shas, git_dir = demo_index
    assert idx.path_aliases("src/settings.py") == {"src/config.py": shas["rename"]}
    r = Retriever(idx, git_dir, "demo/demo")
    pack = r.retrieve(heuristic_plan("What is the history of src/settings.py?", idx))
    order = [i.sha for i in pack.items]
    assert order[:3] == [shas["add_config"], shas["rename"], shas["fix_empty"]]   # chronological
    assert "is also known as 'src/config.py'" in pack.facts
