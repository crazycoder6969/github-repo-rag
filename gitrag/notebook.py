"""In-notebook chat for Jupyter / Kaggle: `from gitrag.notebook import chat; chat()`.

Kaggle (and most hosted notebooks) can't open a localhost web page, so this renders the same verified,
source-cited answers inside the notebook with ipywidgets. All repository text is HTML-escaped.
"""

from __future__ import annotations

import html
import json

from .rag import RepoRAG, Result


def _e(s) -> str:
    return html.escape(str(s or ""))


def _link(url: str, text: str) -> str:
    if not str(url).startswith("https://github.com/"):
        return _e(text)
    return f'<a href="{_e(url)}" target="_blank" rel="noopener noreferrer"><code>{_e(text)}</code></a>'


def render_html(res: Result) -> str:
    """HTML for one answer (everything taken from the repository is escaped)."""
    d = json.loads(res.to_json())
    badge = {"answered": ("#1f7a4d", "Verified answer"), "partial": ("#8a5a00", "Partially answered"),
             "not_found": ("#5d6677", "Not found in the history")}.get(d["status"], ("#5d6677", d["status"]))
    if d["mode"] == "extractive":
        badge = ("#5d6677", "Retrieval only · no AI")
    out = [f'<div style="font-family:system-ui,sans-serif;line-height:1.5">'
           f'<span style="background:{badge[0]};color:#fff;border-radius:9px;padding:1px 8px;font-size:12px">'
           f'{badge[1]}</span>']
    if d.get("answered_by"):
        out.append(f' <span style="color:#888;font-size:12px">written by {_e(d["answered_by"])}, checked against the repository</span>')
    if d["mode"] == "extractive":
        rows = d.get("retrieved_commits") or []
        out.append("<p>No commits in the history match this question.</p>" if not rows else "<ul>")
        for c in rows:
            out.append(f'<li>{_link(c["url"], c["sha"][:10])} {_e(c["author_date"])} · {_e(c["author"])}<br>'
                       f'<b>{_e(c["subject"])}</b>'
                       + (f'<pre style="white-space:pre-wrap">{_e(c["message_excerpt"])}</pre>' if c.get("message_excerpt") else "")
                       + "</li>")
        if rows:
            out.append("</ul>")
    elif not d["claims"]:
        out.append("<p>The commit history does not contain enough information to answer this question.</p>")
    else:
        url = {s["sha"]: s["url"] for s in d["sources"]}
        out.append("<ul>")
        for c in d["claims"]:
            shas = list(dict.fromkeys(x["sha"] or "facts" for x in c["citations"]))
            chips = " ".join("<small>[repo facts]</small>" if s == "facts" else _link(url.get(s, ""), s[:10]) for s in shas)
            out.append(f"<li>{_e(c['text'])} {chips}</li>")
        out.append("</ul>")
    if d["gaps"]:
        out.append("<b>Not documented in the history</b><ul>" + "".join(f"<li>{_e(g)}</li>" for g in d["gaps"]) + "</ul>")
    if d["sources"]:
        out.append("<b>Sources</b><ul>")
        for s in d["sources"]:
            files = f'<br><small><code>{_e(", ".join(s["cited_paths"]))}</code></small>' if s["cited_paths"] else ""
            out.append(f'<li>{_link(s["url"], s["sha"][:10])} {_e(s["author_date"])} · {_e(s["author"])}<br>'
                       f'<b>{_e(s["subject"])}</b>{files}</li>')
        out.append("</ul>")
    if d["claims"]:
        quotes = "".join(f'<li><small>#{i} {_e(x["source"])} {_e(x["path"] or "")} {_e((x["sha"] or "")[:10])}</small>'
                         f'<pre style="white-space:pre-wrap;margin:0">{_e(x["quote"])}</pre></li>'
                         for i, c in enumerate(d["claims"], 1) for x in c["citations"])
        out.append(f"<details><summary>Evidence behind each statement</summary><ul>{quotes}</ul></details>")
    if d["removed_unverifiable"]:
        rem = "".join(f"<li>{_e(r['text'])}<br><small>{_e('; '.join(r['reasons']))}</small></li>" for r in d["removed_unverifiable"])
        out.append(f"<details><summary>{len(d['removed_unverifiable'])} statement(s) removed as unverifiable</summary><ul>{rem}</ul></details>")
    out.append("</div>")
    return "".join(out)


def ask(repo: str, question: str, *, provider: str | None = None, use_llm: bool = True, judge: bool = True,
        show: bool = True) -> Result:
    """One question from a notebook cell. Indexes the repository first if needed."""
    rag = RepoRAG(repo, provider=provider)
    try:
        res = rag.ask(question, use_llm=use_llm, judge=judge, progress=print)
    finally:
        rag.close()
    if show:
        from IPython.display import HTML, display
        display(HTML(render_html(res)))
    return res


def chat(repo: str = "", provider: str | None = None):
    """Show a small chat UI: repository box, question box, answers with sources. Follow-ups work."""
    import ipywidgets as w
    from IPython.display import HTML, display

    from .errors import describe_error

    repo_box = w.Text(value=repo, placeholder="https://github.com/owner/repo", description="Repo",
                      layout=w.Layout(width="70%"))
    load_btn = w.Button(description="Load", button_style="primary")
    update_btn = w.Button(description="Fetch new commits")
    use_llm = w.Checkbox(value=True, description="Use an AI model", indent=False)
    prov = w.Dropdown(options=[("Auto (whichever key is set)", None), ("OpenAI", "openai"), ("Claude", "anthropic")],
                      value=provider, description="Model")
    question = w.Textarea(placeholder="Ask about the repository's history...", layout=w.Layout(width="85%", height="60px"))
    ask_btn = w.Button(description="Ask", button_style="primary")
    status = w.Output()
    thread = w.Output()
    state = {"slug": None, "history": []}

    def _rag(**kw) -> RepoRAG:
        return RepoRAG(repo_box.value.strip(), provider=prov.value, **kw)

    def load(update: bool) -> None:
        status.clear_output()
        with status:
            try:
                rag = _rag()
                try:
                    if update or not rag.index.is_built:
                        st = rag.sync(progress=print)
                        print(f"Indexed {st.total_commits} commits ({st.new_commits} new) in {st.seconds:.1f}s.")
                    ov = rag.index.overview()
                    if state["slug"] != rag.repo.slug:
                        state["slug"], state["history"] = rag.repo.slug, []
                        thread.clear_output()
                    print(f"Ready: {rag.repo.slug}, {ov['commit_count']} commits, {ov['tag_count']} tags.")
                finally:
                    rag.close()
            except Exception as e:  # noqa: BLE001
                print("Error:", describe_error(e) or repr(e))

    def on_ask(_=None) -> None:
        q = question.value.strip()
        if not q:
            return
        if state["slug"] is None:
            load(False)
            if state["slug"] is None:
                return
        question.value = ""
        status.clear_output()
        with status:
            try:
                rag = _rag()
                try:
                    asked = rag.contextualize(q, state["history"]) if use_llm.value and state["history"] else q
                    res = rag.ask(asked, use_llm=use_llm.value, progress=print)
                finally:
                    rag.close()
            except Exception as e:  # noqa: BLE001
                print("Error:", describe_error(e) or repr(e))
                return
        status.clear_output()
        state["history"].append((asked, res.to_text()))
        with thread:
            display(HTML(f'<p style="text-align:right"><b>You:</b> {html.escape(q)}</p>'
                         + (f'<p style="color:#888"><i>Interpreted as: {html.escape(asked)}</i></p>' if asked != q else "")
                         + render_html(res) + "<hr>"))

    load_btn.on_click(lambda _: load(False))
    update_btn.on_click(lambda _: load(True))
    ask_btn.on_click(on_ask)
    display(w.VBox([w.HBox([repo_box, load_btn, update_btn]), w.HBox([use_llm, prov]), thread,
                    w.HBox([question, ask_btn]), status]))
    if repo:
        load(False)
