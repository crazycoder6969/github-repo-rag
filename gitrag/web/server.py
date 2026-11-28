"""A small local web app: paste a GitHub URL, let it index, then chat about the repository's history.

Standard library only (http.server). Long operations (cloning/indexing, answering) run as background
jobs that the page polls. The server binds to 127.0.0.1 by default and rejects requests from other
origins, so other websites cannot make it clone repositories or spend API credits.
"""

from __future__ import annotations

import json
import mimetypes
import re
import sqlite3
import threading
import time
import traceback
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit

from ..errors import describe_error
from ..llm import DEFAULT_MODEL, configured_providers, resolve_provider
from ..rag import RepoRAG, default_home
from ..urls import parse_github_url

STATIC_DIR = Path(__file__).with_name("static")
MAX_BODY = 64 * 1024
MAX_JOBS = 300
_LOOPBACK = {"127.0.0.1", "localhost", "::1"}

RagFactory = Callable[..., RepoRAG]


@dataclass
class Job:
    id: str
    kind: str
    repo: str
    status: str = "running"            # running | done | error
    log: list[str] = field(default_factory=list)
    result: Any = None
    error: str | None = None
    started: float = field(default_factory=time.time)
    finished: float | None = None

    def view(self) -> dict:
        return {"id": self.id, "kind": self.kind, "repo": self.repo, "status": self.status,
                "log": self.log[-50:], "result": self.result, "error": self.error,
                "elapsed": round((self.finished or time.time()) - self.started, 1)}


class WebApp:
    def __init__(self, data_dir: str | Path | None = None, rag_factory: RagFactory | None = None,
                 model: str | None = None, provider: str | None = None):
        self.data_dir = Path(data_dir or default_home())
        self.model = model
        self.provider = provider
        self.rag_factory: RagFactory = rag_factory or self._default_factory
        self.jobs: dict[str, Job] = {}
        self.jobs_lock = threading.Lock()
        self.repo_locks: defaultdict[str, threading.Lock] = defaultdict(threading.Lock)

    def _default_factory(self, url: str, **kw) -> RepoRAG:
        provider = kw.pop("provider", None) or self.provider
        # --model belongs to the provider it was given for; another provider uses its own default.
        model = self.model if resolve_provider(self.provider, self.model) == resolve_provider(provider, None) else None
        return RepoRAG(url, data_dir=self.data_dir, model=model, provider=provider, **kw)

    def health(self) -> dict:
        from ..llm_openai import DEFAULT_OPENAI_MODEL
        default = resolve_provider(self.provider, self.model)
        models = {"anthropic": DEFAULT_MODEL, "openai": DEFAULT_OPENAI_MODEL}
        if self.model:
            models[default] = self.model
        return {"ok": True, "providers": configured_providers(), "default_provider": default, "models": models}

    # ------------------------------------------------------------------ jobs
    def submit(self, kind: str, repo: str, fn: Callable[[Job], Any]) -> Job:
        job = Job(id=uuid.uuid4().hex[:16], kind=kind, repo=repo)
        with self.jobs_lock:
            self.jobs[job.id] = job
            if len(self.jobs) > MAX_JOBS:
                for old in sorted(self.jobs.values(), key=lambda j: j.started)[: len(self.jobs) - MAX_JOBS]:
                    if old.status != "running":
                        self.jobs.pop(old.id, None)

        def run() -> None:
            try:
                job.result = fn(job)
                job.status = "done"
            except Exception as e:  # noqa: BLE001 - reported to the page
                msg = describe_error(e)
                if msg is None:
                    traceback.print_exc()
                    msg = f"Unexpected error: {type(e).__name__}: {e}"
                job.error, job.status = msg, "error"
            finally:
                job.finished = time.time()

        threading.Thread(target=run, name=f"gitrag-{kind}-{job.id}", daemon=True).start()
        return job

    def job(self, job_id: str) -> Job | None:
        with self.jobs_lock:
            return self.jobs.get(job_id)

    # ------------------------------------------------------------------ actions
    def list_repos(self) -> list[dict]:
        out = []
        if not self.data_dir.exists():
            return out
        for db in sorted(self.data_dir.glob("*/index.sqlite")):
            try:
                con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
                meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
                n = con.execute("SELECT COUNT(*) FROM commits").fetchone()[0]
                con.close()
            except sqlite3.Error:
                continue
            if "tips" not in meta:
                continue
            slug = meta.get("repo_slug") or db.parent.name.replace("__", "/", 1)
            out.append({"slug": slug, "commits": n, "indexed_at": meta.get("indexed_at"),
                        "mode": meta.get("mode")})
        return sorted(out, key=lambda r: r["indexed_at"] or "", reverse=True)

    def start_index(self, url: str, update: bool, all_branches: bool) -> Job:
        ref = parse_github_url(url)  # raises InvalidRepoURL before any job starts

        def work(job: Job) -> dict:
            with self.repo_locks[ref.storage_key]:
                rag = self.rag_factory(ref.slug, all_branches=all_branches)
                try:
                    if update or not rag.index.is_built or (all_branches and rag.index.get_meta("mode") != "branches"):
                        stats = rag.sync(progress=job.log.append)
                        job.log.append(f"Indexed {stats.total_commits} commits ({stats.new_commits} new) "
                                       f"in {stats.seconds:.1f}s.")
                    else:
                        job.log.append("Already indexed; opening it.")
                    return repo_info(rag)
                finally:
                    rag.close()

        return self.submit("index", ref.slug, work)

    def start_ask(self, repo: str, question: str, history: list[dict], use_llm: bool, judge: bool,
                  provider: str | None = None) -> Job:
        ref = parse_github_url(repo)
        provider = resolve_provider(provider) if provider else None   # validates the name
        question = (question or "").strip()
        if not question:
            raise ValueError("Question is empty.")
        if len(question) > 4000:
            raise ValueError("Question is too long (4000 characters max).")
        turns = [(str(h.get("question", "")), str(h.get("answer", ""))) for h in history[-3:]
                 if isinstance(h, dict) and h.get("question")]

        def work(job: Job) -> dict:
            rag = self.rag_factory(ref.slug, provider=provider) if provider else self.rag_factory(ref.slug)
            try:
                if not rag.index.is_built:
                    raise ValueError(f"{ref.slug} is not indexed yet. Load it first.")
                asked = question
                if use_llm and turns:
                    job.log.append("Resolving references to earlier messages...")
                    asked = rag.contextualize(question, turns)
                res = rag.ask(asked, use_llm=use_llm, judge=judge, progress=job.log.append)
                payload = json.loads(res.to_json())
                payload["asked"] = question
                payload["interpreted_as"] = asked if asked != question else None
                payload["answer_text"] = res.to_text()
                return payload
            finally:
                rag.close()

        return self.submit("ask", ref.slug, work)


def repo_info(rag: RepoRAG) -> dict:
    ov = rag.index.overview()
    return {
        "slug": rag.repo.slug,
        "url": rag.repo.web_url,
        "commits": ov["commit_count"],
        "merges": ov["merge_count"],
        "first_commit": ov["first_commit"],
        "last_commit": ov["last_commit"],
        "tags": ov["tag_count"],
        "recent_tags": ov["recent_tags"][:5],
        "top_authors": ov["top_authors"][:5],
        "scope": "all branches" if ov["mode"] == "branches" else (ov["head_ref"] or "HEAD"),
        "indexed_at": ov["indexed_at"],
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "gitrag"
    app: WebApp                      # set on the subclass created by make_server
    bind_host: str = "127.0.0.1"

    def log_message(self, fmt: str, *args) -> None:  # quieter than the default access log
        if not str(args[0] if args else "").startswith(("GET /api/jobs", '"GET /api/jobs')):
            super().log_message(fmt, *args)

    # ------------------------------------------------------------- security
    def _host_ok(self) -> bool:
        """Block DNS-rebinding: when bound to loopback, the Host header must name loopback."""
        if self.bind_host not in _LOOPBACK:
            return True
        host = (self.headers.get("Host") or "").strip().lower()
        hostname = host[1:].split("]", 1)[0] if host.startswith("[") else host.split(":", 1)[0]
        return hostname in _LOOPBACK

    def _origin_ok(self) -> bool:
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        return urlsplit(origin).netloc.lower() == (self.headers.get("Host") or "").lower()

    # ------------------------------------------------------------- responses
    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
                         "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, data: Any) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    # ------------------------------------------------------------- routing
    def do_GET(self) -> None:  # noqa: N802
        if not self._host_ok():
            return self._error(HTTPStatus.FORBIDDEN, "Unexpected Host header.")
        parts = urlsplit(self.path)
        path = parts.path
        if path in ("/", "/index.html"):
            return self._static("index.html")
        if m := re.fullmatch(r"/static/([A-Za-z0-9_.-]+)", path):
            return self._static(m.group(1))
        if path == "/api/repos":
            return self._json(200, {"repos": self.app.list_repos()})
        if m := re.fullmatch(r"/api/jobs/([0-9a-f]{16})", path):
            job = self.app.job(m.group(1))
            return self._json(200, job.view()) if job else self._error(404, "No such job.")
        if path == "/api/health":
            return self._json(200, self.app.health())
        if path == "/api/info":
            repo = (parse_qs(parts.query).get("repo") or [""])[0]
            try:
                rag = self.app.rag_factory(parse_github_url(repo).slug)
            except Exception as e:  # noqa: BLE001
                return self._error(400, describe_error(e) or str(e))
            try:
                if not rag.index.is_built:
                    return self._error(404, "Not indexed yet.")
                return self._json(200, repo_info(rag))
            finally:
                rag.close()
        return self._error(404, "Not found.")

    do_HEAD = do_GET

    def do_POST(self) -> None:  # noqa: N802
        if not self._host_ok() or not self._origin_ok():
            return self._error(HTTPStatus.FORBIDDEN, "Cross-origin requests are not allowed.")
        if self.headers.get("X-Gitrag") != "1" or not (self.headers.get("Content-Type") or "").startswith("application/json"):
            return self._error(HTTPStatus.FORBIDDEN, "Missing X-Gitrag header or JSON content type.")
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if not 0 <= length <= MAX_BODY:
            return self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Request body too large.")
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            return self._error(400, "Body must be a JSON object.")
        path = urlsplit(self.path).path
        try:
            if path == "/api/index":
                job = self.app.start_index(str(body.get("url", "")), bool(body.get("update")),
                                           bool(body.get("all_branches")))
            elif path == "/api/ask":
                history = body.get("history") if isinstance(body.get("history"), list) else []
                job = self.app.start_ask(str(body.get("repo", "")), str(body.get("question", "")), history,
                                         bool(body.get("use_llm", True)), bool(body.get("judge", True)),
                                         str(body["provider"]) if body.get("provider") else None)
            else:
                return self._error(404, "Not found.")
        except Exception as e:  # noqa: BLE001 - validation errors before the job starts
            msg = describe_error(e)
            if msg is None:
                raise
            return self._error(400, msg)
        return self._json(202, {"job": job.id, "repo": job.repo})

    def _static(self, name: str) -> None:
        f = (STATIC_DIR / name).resolve()
        if f.parent != STATIC_DIR.resolve() or not f.is_file():
            return self._error(404, "Not found.")
        ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "image/svg+xml"):
            ctype += "; charset=utf-8"
        self._send(200, f.read_bytes(), ctype)


def make_server(host: str = "127.0.0.1", port: int = 8765, app: WebApp | None = None) -> ThreadingHTTPServer:
    app = app or WebApp()
    handler = type("GitragHandler", (Handler,), {"app": app, "bind_host": host})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def serve(host: str = "127.0.0.1", port: int = 8765, data_dir: str | None = None, model: str | None = None,
          provider: str | None = None, open_browser: bool = False) -> None:
    app = WebApp(data_dir=data_dir, model=model, provider=provider)
    server = make_server(host, port, app)
    h = app.health()
    keys = ", ".join(p for p, ok in h["providers"].items() if ok) or "none (retrieval-only mode still works)"
    print(f"Default model: {h['models'][h['default_provider']]} ({h['default_provider']}). API keys found: {keys}.")
    url = f"http://{'localhost' if host in _LOOPBACK else host}:{server.server_address[1]}/"
    print(f"gitrag web UI running at {url}  (Ctrl-C to stop)", flush=True)
    if host not in _LOOPBACK:
        print("warning: listening on a non-loopback address; anyone who can reach it can use your API key.")
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
