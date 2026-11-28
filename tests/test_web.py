"""The local web server: security checks, indexing and asking jobs (scripted stand-in for Claude)."""

import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from gitrag.llm import Answer, Citation, Claim
from gitrag.rag import RepoRAG
from gitrag.web.server import WebApp, make_server
from test_pipeline import FakeLLM


@pytest.fixture()
def server(demo_repo, tmp_path):
    fix = demo_repo["fix_empty"]

    def answer(evidence):
        return Answer(status="answered", gaps=[], claims=[Claim(
            text="Empty config files now yield an empty dict.", kind="effect",
            citations=[Citation(sha=fix[:12], source="message", path=None,
                                quote="An empty file now yields an empty dict.")])])

    llm = FakeLLM(answer)
    llm.rewrites = []

    def rewrite(history, question):
        llm.rewrites.append((history, question))
        return "Why does load_config return an empty dict for an empty config file?"
    llm.rewrite = rewrite

    llm.factory_kwargs = []

    def factory(url, **kw):
        llm.factory_kwargs.append(dict(kw))
        return RepoRAG("https://github.com/demo/demo", data_dir=tmp_path, llm=llm, _remote=demo_repo["repo"], **kw)

    srv = make_server("127.0.0.1", 0, WebApp(data_dir=tmp_path, rag_factory=factory))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    yield base, llm, demo_repo
    srv.shutdown()
    srv.server_close()


def call(base, path, body=None, headers=None):
    h = {"X-Gitrag": "1", "Content-Type": "application/json"} if body is not None else {}
    h.update(headers or {})
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), headers=h,
                                 method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def wait(base, job_id):
    for _ in range(200):
        _, _, body = call(base, f"/api/jobs/{job_id}")
        job = json.loads(body)
        if job["status"] != "running":
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_page_and_static_assets(server):
    base, _, _ = server
    status, headers, body = call(base, "/")
    assert status == 200 and b'id="ask-form"' in body
    assert "script-src 'self'" in headers["Content-Security-Policy"]
    for asset in ("app.js", "app.css", "favicon.svg"):
        assert call(base, f"/static/{asset}")[0] == 200
    assert call(base, "/static/..%2Fserver.py")[0] == 404


def test_cross_site_requests_are_rejected(server):
    base, _, _ = server
    body = {"url": "demo/demo"}
    assert call(base, "/api/index", body, {"X-Gitrag": ""})[0] == 403                      # no custom header
    assert call(base, "/api/index", body, {"Origin": "https://evil.example"})[0] == 403    # foreign origin
    assert call(base, "/api/repos", None, {"Host": "evil.example:8765"})[0] == 403         # DNS rebinding
    assert call(base, "/api/index", {"url": "https://gitlab.com/a/b"})[0] == 400           # invalid URL


def test_index_then_ask_verified_and_followup(server):
    base, llm, shas = server
    status, _, body = call(base, "/api/index", {"url": "https://github.com/demo/demo"})
    assert status == 202
    job = wait(base, json.loads(body)["job"])
    assert job["status"] == "done", job
    info = job["result"]
    assert info["commits"] == 10 and info["first_commit"]["sha"] == shas["initial"]
    assert any("Indexed 10 commits" in line for line in job["log"])

    repos = json.loads(call(base, "/api/repos")[2])["repos"]
    assert repos[0]["slug"] == "demo/demo" and repos[0]["commits"] == 10
    assert json.loads(call(base, "/api/info?repo=demo/demo")[2])["commits"] == 10

    _, _, body = call(base, "/api/ask", {"repo": "demo/demo", "question": "What happens with an empty config file?"})
    job = wait(base, json.loads(body)["job"])
    r = job["result"]
    assert r["mode"] == "verified" and r["status"] == "answered"
    assert r["sources"][0]["sha"] == shas["fix_empty"]
    assert r["interpreted_as"] is None and llm.rewrites == []
    assert any("Checking every citation" in line for line in job["log"])

    history = [{"question": "What happens with an empty config file?", "answer": r["answer_text"]}]
    _, _, body = call(base, "/api/ask", {"repo": "demo/demo", "question": "Why?", "history": history})
    r2 = wait(base, json.loads(body)["job"])["result"]
    assert r2["interpreted_as"] == "Why does load_config return an empty dict for an empty config file?"
    assert "Empty config files now yield an empty dict." in llm.rewrites[0][0]


def test_ask_retrieval_only_and_errors(server):
    base, llm, shas = server
    wait(base, json.loads(call(base, "/api/index", {"url": "demo/demo"})[2])["job"])
    calls_before = dict(llm.calls)
    _, _, body = call(base, "/api/ask", {"repo": "demo/demo", "question": "Why was the cache added?", "use_llm": False})
    r = wait(base, json.loads(body)["job"])["result"]
    assert r["mode"] == "extractive" and r["retrieved_commits"][0]["sha"] == shas["feature"]
    assert llm.calls == calls_before
    assert call(base, "/api/ask", {"repo": "demo/demo", "question": "  "})[0] == 400


def test_ask_before_indexing_reports_error(server):
    base, _, _ = server
    _, _, body = call(base, "/api/ask", {"repo": "demo/demo", "question": "Anything?"})
    job = wait(base, json.loads(body)["job"])
    assert job["status"] == "error" and "not indexed yet" in job["error"]


def test_health_and_provider_passthrough(server, monkeypatch):
    base, llm, _ = server
    h = json.loads(call(base, "/api/health")[2])
    assert set(h["providers"]) == {"anthropic", "openai"} and h["default_provider"] in ("anthropic", "openai")
    assert h["models"]["openai"] and h["models"]["anthropic"]
    wait(base, json.loads(call(base, "/api/index", {"url": "demo/demo"})[2])["job"])
    _, _, body = call(base, "/api/ask", {"repo": "demo/demo", "question": "Empty config file?", "provider": "openai"})
    r = wait(base, json.loads(body)["job"])["result"]
    assert {"provider": "openai"} in llm.factory_kwargs
    assert r["mode"] == "verified"
    assert call(base, "/api/ask", {"repo": "demo/demo", "question": "x", "provider": "mistral"})[0] == 400
