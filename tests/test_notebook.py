from gitrag.notebook import render_html
from gitrag.rag import RepoRAG


def test_render_html_escapes_repository_text(demo_repo, tmp_path):
    rag = RepoRAG("https://github.com/demo/demo", data_dir=tmp_path, _remote=demo_repo["repo"])
    res = rag.ask("Why was the in-memory cache added?", use_llm=False)
    res.extractive[0]["subject"] = '<img src=x onerror="alert(1)">'
    html = render_html(res)
    assert "<img" not in html and "&lt;img" in html
    assert "Retrieval only" in html and demo_repo["feature"][:10] in html
