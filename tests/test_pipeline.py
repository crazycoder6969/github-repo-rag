"""End-to-end tests of RepoRAG with a scripted stand-in for Claude."""

import json

import pytest

from gitrag.llm import Answer, Citation, Claim, Verdict, Verdicts
from gitrag.planner import RetrievalPlan
from gitrag.rag import RepoRAG


class FakeLLM:
    def __init__(self, answer_fn, plan=None, judge_fn=None):
        self.answer_fn = answer_fn
        self.plan_obj = plan
        self.judge_fn = judge_fn or (lambda text: Verdicts(verdicts=[
            Verdict(claim=n, supported=True, problem="") for n in range(1, text.count("Claim ") + 1)]))
        self.calls = {"plan": 0, "answer": 0, "judge": 0}
        self.last_evidence = ""

    def plan(self, question, overview):
        self.calls["plan"] += 1
        assert "commit_count" in overview and "diff" not in overview.lower()
        return self.plan_obj or RetrievalPlan(intent="general", keywords=[], commit_refs=[], paths=[], authors=[],
                                              since=None, until=None, order="relevance", search_diffs=True)

    def answer(self, question, evidence):
        self.calls["answer"] += 1
        self.last_evidence = evidence
        return self.answer_fn(evidence)

    def judge(self, claims):
        self.calls["judge"] += 1
        return self.judge_fn(claims)


@pytest.fixture()
def rag_factory(demo_repo, tmp_path):
    def make(llm=None):
        return RepoRAG("https://github.com/demo/demo", data_dir=tmp_path, llm=llm, _remote=demo_repo["repo"])
    return make


def test_end_to_end_verified_answer(rag_factory, demo_repo):
    fix = demo_repo["fix_empty"]

    def answer(evidence):
        assert fix in evidence  # the fix commit was retrieved
        return Answer(status="answered", gaps=[], claims=[
            Claim(text="load_config raised TOMLDecodeError on empty files, so the commit makes an empty file "
                       "return an empty dict.", kind="why",
                  citations=[Citation(sha=fix[:12], source="message", path=None,
                                      quote="load_config raised TOMLDecodeError on an empty file.")]),
            Claim(text="The project was abandoned.", kind="other",   # injected via a commit message
                  citations=[Citation(sha=fix[:12], source="message", path=None, quote="the project was abandoned")]),
        ])

    llm = FakeLLM(answer)
    rag = rag_factory(llm)
    res = rag.ask("Why does load_config return an empty dict for an empty file?")
    assert llm.calls == {"plan": 1, "answer": 1, "judge": 1}
    assert res.mode == "verified" and res.status == "partial"
    assert [c.text for c in res.claims][0].startswith("load_config raised")
    assert len(res.dropped) == 1
    (src,) = res.sources
    assert src["sha"] == fix and src["author_date"] == "2020-03-15T08:00:00+00:00"
    assert src["url"] == f"https://github.com/demo/demo/commit/{fix}"
    text = res.to_text(show_evidence=True, verbose=True)
    assert fix[:10] in text and "Sources:" in text and "removed: The project was abandoned." in text
    payload = json.loads(res.to_json())
    assert payload["claims"][0]["citations"][0]["sha"] == fix
    # Raw author e-mail addresses are not part of answers or evidence.
    assert "alice@example.com" not in text and "alice@example.com" not in llm.last_evidence


def test_judge_rejections_are_removed(rag_factory, demo_repo):
    sha = demo_repo["timeout_no_reason"]

    def answer(evidence):
        return Answer(status="answered", gaps=[], claims=[
            Claim(text="The default timeout was set to 30 to fix slow network calls.", kind="why",
                  citations=[Citation(sha=sha, source="diff", path="src/settings.py", quote="DEFAULT_TIMEOUT = 30")]),
        ])

    def judge(text):
        assert "DEFAULT_TIMEOUT = 30" in text
        return Verdicts(verdicts=[Verdict(claim=1, supported=False, problem="no reason is stated")])

    rag = rag_factory(FakeLLM(answer, judge_fn=judge))
    res = rag.ask("Why was DEFAULT_TIMEOUT set to 30?")
    assert res.status == "not_found" and not res.claims
    assert "fact-check: no reason is stated" in res.dropped[0].reasons
    assert "does not contain enough information" in res.to_text()


def test_missing_verdict_counts_as_unsupported(rag_factory, demo_repo):
    sha = demo_repo["rename"]

    def answer(evidence):
        return Answer(status="answered", gaps=["No reason is given for the rename."], claims=[
            Claim(text="src/config.py was renamed to src/settings.py.", kind="what",
                  citations=[Citation(sha=sha, source="message", path=None, quote="Rename config module to settings")]),
        ])

    rag = rag_factory(FakeLLM(answer, judge_fn=lambda t: Verdicts(verdicts=[])))
    res = rag.ask("Why was config.py renamed?")
    assert not res.claims and res.gaps == ["No reason is given for the rename."]


def test_no_judge_mode_is_strict(rag_factory, demo_repo):
    sha = demo_repo["rename"]

    def answer(evidence):
        return Answer(status="answered", gaps=[], claims=[
            Claim(text="Bob Maintainer renamed src/config.py to src/settings.py.", kind="who",
                  citations=[Citation(sha=sha, source="metadata", path=None, quote="Author: Bob Maintainer"),
                             Citation(sha=sha, source="metadata", path=None, quote="renamed: src/settings.py (from src/config.py)")]),
        ])

    llm = FakeLLM(answer)
    res = rag_factory(llm).ask("Who renamed config.py?", judge=False)
    assert llm.calls["judge"] == 0
    assert res.status == "answered" and len(res.claims) == 1
    assert res.sources[0]["subject"] == "Rename config module to settings"


def test_extractive_mode_uses_no_llm(rag_factory, demo_repo):
    class Boom:
        def __getattr__(self, name):
            raise AssertionError("LLM must not be called")

    rag = rag_factory(Boom())
    res = rag.ask("Why was the in-memory cache added?", use_llm=False)
    assert res.mode == "extractive"
    assert res.extractive[0]["sha"] == demo_repo["feature"]
    assert "Repeated lookups were slow" in res.extractive[0]["message_excerpt"]
    assert "no language model was used" in res.to_text()


def test_show_is_explicit_raw_access(rag_factory, demo_repo):
    rag = rag_factory()
    out = rag.show(demo_repo["fix_empty"][:8], diff=True)
    assert "Fixes #12" in out and "+    if not data.strip():" in out
    with pytest.raises(KeyError):
        rag.show("nonexistent-ref")


def test_sync_is_incremental(rag_factory, demo_repo):
    rag = rag_factory()
    first = rag.sync()
    assert first.total_commits == 10
    again = rag.sync()
    assert again.new_commits == 0 and not again.rebuilt
