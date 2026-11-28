"""RepoRAG: the public entry point tying fetching, indexing, retrieval, answering and verification."""

from __future__ import annotations

import json
import os
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .fetch import clone_or_update
from .gitlog import DiffLimits
from .index import BuildStats, Index
from .llm import Answer, LLMBackend, Verdicts, overview_text
from .planner import RetrievalPlan, heuristic_plan, merge_plans
from .retrieval import EvidencePack, Retriever, resolve_ref
from .urls import RepoRef, parse_github_url
from .verify import CheckedClaim, DroppedClaim, VerifiedAnswer, verify_answer


def default_home() -> Path:
    return Path(os.environ.get("GITRAG_HOME") or Path.home() / ".cache" / "gitrag")


@dataclass
class Result:
    question: str
    repo: RepoRef
    mode: str                                  # "verified" (LLM + checks) or "extractive" (no LLM)
    status: str                                # answered | partial | not_found
    claims: list[CheckedClaim] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    dropped: list[DroppedClaim] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    extractive: list[dict] = field(default_factory=list)
    plan: RetrievalPlan | None = None
    notes: list[str] = field(default_factory=list)
    answered_by: str | None = None             # e.g. "claude-opus-5-5 (anthropic)"

    # ------------------------------------------------------------- rendering
    def to_text(self, *, show_evidence: bool = False, verbose: bool = False) -> str:
        out: list[str] = []
        if self.mode == "extractive":
            out.append("Retrieved commits (verbatim from the repository; no language model was used):")
            if not self.extractive:
                out.append("  No commits in the history match this question.")
            for e in self.extractive:
                out.append(f"- [{e['sha'][:12]}] {e['author_date']}  {e['author']}  \"{e['subject']}\"")
                if e.get("message_excerpt"):
                    out.append(textwrap.indent(e["message_excerpt"], "      | "))
                if verbose and e.get("matched_because"):
                    out.append(f"      matched: {'; '.join(e['matched_because'])}")
            for n in self.notes:
                out.append(f"  note: {n}")
            return "\n".join(out)

        if self.status == "not_found" or not self.claims:
            out.append("The commit history does not contain enough information to answer this question.")
        else:
            label = {}
            for s in self.sources:
                label[s["sha"]] = s["sha"][:10]
            for c in self.claims:
                refs = ", ".join(dict.fromkeys(label.get(x.sha, "repo facts") if x.sha else "repo facts"
                                               for x in c.citations))
                out.append(f"- {c.text} [{refs}]")
                if show_evidence:
                    for x in c.citations:
                        where = x.source + (f" {x.path}" if x.path else "")
                        sha = x.sha[:10] if x.sha else "facts"
                        out.append(f"      > ({sha} {where}) {x.quote}")
        if self.gaps:
            out.append("")
            out.append("Not documented in the retrieved history:")
            out += [f"- {g}" for g in self.gaps]
        if self.sources:
            out.append("")
            out.append("Sources:")
            for s in self.sources:
                out.append(f"  {s['sha'][:10]}  {s['author_date']}  {s['author']}  \"{s['subject']}\"")
                if s["committer_date"] != s["author_date"]:
                    out.append(f"              committed {s['committer_date']}")
                if s["cited_paths"]:
                    out.append(f"              files: {', '.join(s['cited_paths'])}")
                out.append(f"              {s['url']}")
        if self.dropped:
            out.append("")
            out.append(f"({len(self.dropped)} statement(s) removed because they could not be verified against "
                       "the repository" + ("" if verbose else "; use --verbose to see them") + ")")
            if verbose:
                for d in self.dropped:
                    out.append(f"  removed: {d.text}")
                    out += [f"      reason: {r}" for r in d.reasons]
        if self.answered_by:
            out.append("")
            out.append(f"(written by {self.answered_by}; every statement above was checked against the repository)")
        return "\n".join(out)

    def to_json(self) -> str:
        return json.dumps({
            "repository": self.repo.slug,
            "question": self.question,
            "mode": self.mode,
            "status": self.status,
            "claims": [{"text": c.text, "kind": c.kind, "citations": [vars(x) for x in c.citations]}
                       for c in self.claims],
            "gaps": self.gaps,
            "sources": self.sources,
            "retrieved_commits": self.extractive if self.mode == "extractive" else None,
            "removed_unverifiable": [vars(d) for d in self.dropped],
            "plan": self.plan.model_dump() if self.plan else None,
            "notes": self.notes,
            "answered_by": self.answered_by,
        }, indent=2, ensure_ascii=False)


class RepoRAG:
    def __init__(self, url: str, data_dir: str | Path | None = None, *, all_branches: bool = False,
                 llm: LLMBackend | None = None, model: str | None = None, provider: str | None = None,
                 limits: DiffLimits | None = None,
                 max_commits: int = 15, char_budget: int = 60_000, _remote: str | None = None):
        self.repo = parse_github_url(url)
        self.home = Path(data_dir or default_home()) / self.repo.storage_key
        self.git_dir = self.home / "repo.git"
        self.index = Index(self.home / "index.sqlite")
        self.all_branches = all_branches
        self.limits = limits or DiffLimits()
        self._llm = llm
        self._model = model
        self._provider = provider
        self._remote = _remote or self.repo.clone_url
        self.retriever = Retriever(self.index, self.git_dir, self.repo.slug, max_commits, char_budget)

    # ------------------------------------------------------------- indexing
    def sync(self, *, force_rebuild: bool = False, progress: Callable[[str], None] | None = None) -> BuildStats:
        say = progress or (lambda _m: None)
        say(f"Fetching full history of {self.repo.web_url} (anonymous, read-only)...")
        fresh = clone_or_update(self._remote, self.git_dir)
        say("Cloned." if fresh else "Fetched updates.")
        stats = self.index.build(self.git_dir, all_branches=self.all_branches, limits=self.limits,
                                 force_rebuild=force_rebuild, progress=say)
        self.index.set_meta("repo_slug", self.repo.slug)
        self.index.conn.commit()
        return stats

    def ensure_index(self, progress: Callable[[str], None] | None = None) -> None:
        if not self.index.is_built:
            self.sync(progress=progress)

    @property
    def llm(self) -> LLMBackend:
        if self._llm is None:
            from .llm import make_backend
            self._llm = make_backend(self._provider, self._model)
        return self._llm

    # ------------------------------------------------------------- querying
    def plan(self, question: str, use_llm: bool = True) -> RetrievalPlan:
        h = heuristic_plan(question, self.index)
        if not use_llm:
            return h
        llm_plan = self.llm.plan(question, overview_text(self.index.overview(), self.repo.slug))
        return merge_plans(h, llm_plan, self.index)

    def retrieve(self, question: str, use_llm: bool = True) -> EvidencePack:
        return self.retriever.retrieve(self.plan(question, use_llm), question)

    def contextualize(self, question: str, history: list[tuple[str, str]]) -> str:
        """Rewrite a follow-up ("why was it changed?") into a standalone question using earlier turns.

        Only the question is rewritten; the answer is still built from freshly retrieved evidence alone.
        """
        if not history:
            return question
        turns = []
        for q, a in history[-3:]:
            turns.append(f"User: {q.strip()[:1000]}\nAssistant: {a.strip()[:2000]}")
        rewritten = self.llm.rewrite("\n\n".join(turns), question).strip()
        return rewritten or question

    def ask(self, question: str, *, use_llm: bool = True, judge: bool = True,
            progress: Callable[[str], None] | None = None) -> Result:
        if not question or not question.strip():
            raise ValueError("Question is empty.")
        say = progress or (lambda _m: None)
        self.ensure_index(progress)
        if not use_llm:
            say("Searching the commit history...")
            return self._extractive(question)
        say("Planning the lookup...")
        pack = self.retrieve(question, use_llm=True)
        say(f"Retrieved {len(pack.items)} commit(s); asking Claude to answer from them...")
        answer: Answer = self.llm.answer(question, pack.render())
        say("Checking every citation against the repository...")
        verified = verify_answer(answer, pack, self.index, strict=not judge)
        if judge and verified.claims:
            say(f"Fact-checking {len(verified.claims)} statement(s)...")
            verified = self._judge(verified, pack)
        return self._result(question, verified, pack)

    def _judge(self, v: VerifiedAnswer, pack: EvidencePack) -> VerifiedAnswer:
        items = pack.by_sha()
        blocks = []
        for n, c in enumerate(v.claims, 1):
            lines = [f"Claim {n} (kind: {c.kind}): {c.text}", "Cited evidence:"]
            for x in c.citations:
                if x.sha:
                    row = self.index.commit(x.sha)
                    head = (f"commit {x.sha[:12]} (author: {row['author_name']}; authored {row['author_date']}; "
                            f"committed {row['committer_date']}; subject: {row['subject']!r})")
                else:
                    head = "repository facts"
                where = x.source + (f" of {x.path}" if x.path else "")
                lines.append(f"  - {head} [{where}]: \"{x.quote}\"")
            blocks.append("\n".join(lines))
        verdicts: Verdicts = self.llm.judge("\n\n".join(blocks))
        by_n = {vd.claim: vd for vd in verdicts.verdicts}
        kept, dropped = [], list(v.dropped)
        for n, c in enumerate(v.claims, 1):
            vd = by_n.get(n)
            if vd is not None and vd.supported:
                kept.append(c)
            else:
                dropped.append(DroppedClaim(c.text, [f"fact-check: {vd.problem}" if vd else "fact-check returned no verdict"]))
        status = v.status
        if not kept:
            status = "not_found"
        elif len(dropped) > len(v.dropped) and status == "answered":
            status = "partial"
        return VerifiedAnswer(status=status, claims=kept, dropped=dropped, gaps=v.gaps)

    def _source(self, sha: str, paths: list[str]) -> dict:
        row = self.index.commit(sha)
        return {
            "sha": sha,
            "author": row["author_name"],
            "author_date": row["author_date"],
            "committer_date": row["committer_date"],
            "subject": row["subject"],
            "cited_paths": paths,
            "url": f"{self.repo.web_url}/commit/{sha}",
        }

    def _result(self, question: str, v: VerifiedAnswer, pack: EvidencePack) -> Result:
        cited: dict[str, list[str]] = {}
        for c in v.claims:
            for x in c.citations:
                if x.sha:
                    lst = cited.setdefault(x.sha, [])
                    if x.path and x.path not in lst:
                        lst.append(x.path)
        seq = {s: self.index.commit(s)["seq"] for s in cited}
        sources = [self._source(s, cited[s]) for s in sorted(cited, key=lambda s: seq[s])]
        model, provider = getattr(self.llm, "model", None), getattr(self.llm, "provider", None)
        answered_by = f"{model} ({provider})" if model and provider else model
        return Result(question, self.repo, "verified", v.status, claims=v.claims, gaps=v.gaps, dropped=v.dropped,
                      sources=sources, plan=pack.plan, notes=pack.notes, answered_by=answered_by)

    def _extractive(self, question: str) -> Result:
        pack = self.retrieve(question, use_llm=False)
        rows = []
        quote_body = pack.plan.intent in ("rationale", "impact", "commit_lookup")
        for item in pack.items[:10]:
            row = self.index.commit(item.sha)
            excerpt = None
            if quote_body and row["body"]:
                para = row["body"].strip().split("\n\n", 1)[0]
                excerpt = para[:600] + (" [...]" if len(para) > 600 else "")
            rows.append({
                "sha": item.sha, "author": row["author_name"], "author_date": row["author_date"],
                "subject": row["subject"], "message_excerpt": excerpt, "matched_because": item.why,
                "url": f"{self.repo.web_url}/commit/{item.sha}",
            })
        status = "answered" if rows else "not_found"
        return Result(question, self.repo, "extractive", status, extractive=rows, plan=pack.plan, notes=pack.notes)

    # ------------------------------------------------------------- raw data (explicit request only)
    def show(self, ref: str, *, diff: bool = False, path: str | None = None, max_chars: int = 200_000) -> str:
        self.ensure_index()
        sha = resolve_ref(self.index, ref)
        if sha is None:
            raise KeyError(f"{ref!r} does not match any indexed commit, tag or branch.")
        row = self.index.commit(sha)
        out = [f"commit {sha}", f"Author:    {row['author_name']} <{row['author_email']}>",
               f"Authored:  {row['author_date']}", f"Committer: {row['committer_name']} <{row['committer_email']}>",
               f"Committed: {row['committer_date']}", f"Parents:   {row['parents'] or '(none: root commit)'}",
               f"URL:       {self.repo.web_url}/commit/{sha}", "", textwrap.indent(row["message"], "    "), ""]
        for f in self.index.files(sha):
            if path and f["path"] != path and f["old_path"] != path:
                continue
            src = f" (from {f['old_path']})" if f["old_path"] else ""
            out.append(f"{f['status']}  {f['path']}{src}  +{f['additions']} -{f['deletions']}"
                       + (" [binary]" if f["binary"] else "") + (f" [text not stored: {f['text_skipped']}]" if f["text_skipped"] else ""))
            if diff and not f["binary"]:
                out.append(self.index.file_diff(f["id"]) + ("[... truncated at index time ...]\n" if f["truncated"] else ""))
        text = "\n".join(out)
        return text if len(text) <= max_chars else text[:max_chars] + "\n[... output truncated ...]"

    def info(self) -> dict:
        self.ensure_index()
        return {"repository": self.repo.slug, "storage": str(self.home), **self.index.overview()}

    def close(self) -> None:
        self.index.close()
