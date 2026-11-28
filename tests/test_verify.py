import pytest

from gitrag.llm import Answer, Citation, Claim
from gitrag.planner import heuristic_plan
from gitrag.retrieval import Retriever
from gitrag.verify import quote_in, verify_answer


@pytest.fixture()
def pack(demo_index):
    idx, shas, git_dir = demo_index
    r = Retriever(idx, git_dir, "demo/demo")
    return r.retrieve(heuristic_plan("Why does load_config return an empty dict for empty files?", idx)), idx, shas


def _claim(text, *cits, kind="what"):
    return Claim(text=text, kind=kind, citations=[Citation(**c) for c in cits])


def test_quote_matching_rules():
    src = "Fix crash\n\nload_config raised TOMLDecodeError on an empty file.\nAn empty file now yields an empty dict."
    assert quote_in("load_config raised TOMLDecodeError", src)
    assert quote_in("load_config   raised\nTOMLDecodeError", src)           # whitespace-insensitive
    assert quote_in("load_config raised ... an empty dict", src)            # ordered ellipsis spans
    assert not quote_in("an empty dict ... load_config raised", src)        # wrong order
    assert not quote_in("load_config raised ValueError", src)
    assert not quote_in("empty", src)                                       # too short to be evidence
    assert quote_in("Fix crash", src)                                       # whole line is fine
    diff = "@@ -1 +1,2 @@\n-    return x\n+    if not data.strip():\n+        return {}\n"
    assert quote_in("if not data.strip():", diff, diff=True)
    assert quote_in("+    if not data.strip():", diff, diff=True)


def test_valid_claims_survive(pack):
    p, idx, shas = pack
    sha = shas["fix_empty"]
    ans = Answer(status="answered", gaps=[], claims=[
        _claim("load_config raised TOMLDecodeError on an empty file; it now returns an empty dict.",
               {"sha": sha[:12], "source": "message", "path": None,
                "quote": "load_config raised TOMLDecodeError on an empty file. An empty file now yields an empty dict."},
               kind="why"),
        _claim("The fix adds an explicit check for blank file content.",
               {"sha": sha, "source": "diff", "path": "src/settings.py", "quote": "if not data.strip():"}),
        _claim("The change was authored by Alice Dev on 2020-03-15.",
               {"sha": sha, "source": "metadata", "path": None, "quote": "Author: Alice Dev"}, kind="who"),
        _claim("The index holds 10 commits.",
               {"sha": None, "source": "repo_facts", "path": None, "quote": "Total commits indexed: 10"}, kind="count"),
    ])
    v = verify_answer(ans, p, idx, strict=True)
    assert [c.text for c in v.claims] == [c.text for c in ans.claims]
    assert v.status == "answered" and not v.dropped
    assert v.claims[1].citations[0].path == "src/settings.py"


@pytest.mark.parametrize("cit,reason", [
    ({"sha": "deadbeef1234", "source": "message", "path": None, "quote": "load_config raised TOMLDecodeError"},
     "not among the retrieved"),
    ({"sha": "FIX", "source": "message", "path": None, "quote": "Because users asked for it in the forum"},
     "quote not found"),
    ({"sha": "FIX", "source": "diff", "path": "src/cache.py", "quote": "if not data.strip():"},
     "did not change"),
    ({"sha": "FIX", "source": "diff", "path": None, "quote": "raise ValueError('empty')"},
     "quote not found"),
])
def test_fabrications_are_dropped(pack, cit, reason):
    p, idx, shas = pack
    if cit["sha"] == "FIX":
        cit = {**cit, "sha": shas["fix_empty"]}
    ans = Answer(status="answered", gaps=[], claims=[_claim("Some claim.", cit)])
    v = verify_answer(ans, p, idx, strict=True)
    assert not v.claims and v.status == "not_found"
    assert reason in " ".join(v.dropped[0].reasons)


def test_wrong_date_or_invented_sha_in_text_is_dropped(pack):
    p, idx, shas = pack
    sha = shas["fix_empty"]
    good = {"sha": sha, "source": "metadata", "path": None, "quote": "Author: Alice Dev"}
    ans = Answer(status="answered", gaps=[], claims=[
        _claim("Alice Dev made the fix on 2021-07-04.", good),
        _claim("Alice Dev made the fix on March 15, 2020.", good),
        _claim("It reverted commit 1a2b3c4d5e.", good),
    ])
    v = verify_answer(ans, p, idx, strict=False)
    assert [c.text for c in v.claims] == ["Alice Dev made the fix on March 15, 2020."]
    assert v.status == "partial"


def test_non_strict_keeps_claim_with_one_valid_citation(pack):
    p, idx, shas = pack
    sha = shas["fix_empty"]
    ans = Answer(status="answered", gaps=[], claims=[_claim(
        "An empty file now yields an empty dict.",
        {"sha": sha, "source": "message", "path": None, "quote": "An empty file now yields an empty dict."},
        {"sha": sha, "source": "message", "path": None, "quote": "made it 10x faster"},
    )])
    assert verify_answer(ans, p, idx, strict=True).claims == []
    loose = verify_answer(ans, p, idx, strict=False)
    assert len(loose.claims) == 1 and len(loose.claims[0].citations) == 1
