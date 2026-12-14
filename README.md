# gitrag: verified answers about a GitHub repository's history

`gitrag` takes a public GitHub repository URL, mirrors its **complete** commit history (from the root
commit onward), indexes every commit's metadata, message and diff, and answers questions about
*what* changed, *when*, *who* changed it, *why* (as documented), and *what effect it had* (as
documented or visible in the diff). Every answer cites commit SHAs, timestamps, and file paths. Any
statement that can't be traced to the repository is removed before you see it.

```bash
pip install -e .
export ANTHROPIC_API_KEY=...        # Claude (or `ant auth login`)
export OPENAI_API_KEY=...           # ...or OpenAI. Either one is enough; neither is needed for --no-llm

gitrag index https://github.com/psf/requests
gitrag ask   https://github.com/psf/requests "Why did requests switch from chardet to charset_normalizer?"
gitrag ask   psf/requests "What changed in src/requests/sessions.py during 2023?"
gitrag ask   psf/requests "When was the Session.mount method introduced?" --show-evidence
gitrag ask   psf/requests "What went into release v2.26.0?" --json
gitrag chat  psf/requests                       # interactive
gitrag ask   psf/requests "Why was chardet replaced?" --no-llm   # retrieval only, nothing generated
gitrag show  psf/requests 2ed84f55 --diff       # raw commit data, only when you ask for it
gitrag info  psf/requests
gitrag ask   psf/requests "Why was chardet replaced?" --provider openai --model gpt-5.5
```

Illustrative output shape (verified mode; the wording of claims comes from the model, everything in "Sources" comes from the index):

```
- The switch replaced the LGPL-licensed chardet with the MIT-licensed charset_normalizer. [2ed84f55b2]
- The stated reason is that an LGPL dependency made licensing unclear for downstream projects that bundle requests. [2ed84f55b2]

Sources:
  2ed84f55b2  2021-07-07T00:55:02+01:00  Ash Berlin-Taylor  "Switch LGPL'd chardet for MIT licensed charset_normalizer (#5797)"
              committed 2021-07-06T18:55:02-05:00
              https://github.com/psf/requests/commit/2ed84f55b22f19a1e1e8eea2e50963dce62052d3
```

## Web UI (localhost)

```bash
gitrag serve              # then open http://localhost:8765
gitrag serve --open --port 9000
```

Paste a GitHub link and press **Load**. The first load clones and indexes the repository, with live
progress; repositories already indexed open instantly, and **Fetch new commits** pulls in anything
newer. Then chat:

* Every answer shows a status badge (verified / partial / not found), statements with commit chips
  linking to GitHub, what the history *doesn't* document, a Sources list (SHA, timestamps, author,
  subject, files), the verified quote behind each statement, and any statements that were removed.
* Follow-ups such as "why was it changed?" are first rewritten into a standalone question, shown as
  "Interpreted as: ...". The answer is still built only from freshly retrieved evidence, never from
  earlier answers.
* Pick **Claude** or **OpenAI** under Answer mode. Untick **Use an AI model** for retrieval-only mode:
  matching commits copied word for word, no AI.

The server binds to `127.0.0.1` by default. It rejects requests from other websites (custom header,
same-origin check) and requests whose Host header isn't localhost (DNS rebinding), and it serves a
strict Content-Security-Policy. Repository text is always rendered as plain text, never as HTML. Don't
run it with `--host 0.0.0.0` on an untrusted network: anyone who can reach it would be using your API
key.

## How it works

```
URL ──validate──▶ anonymous bare clone (full history, all tags) ──▶ streaming `git log -p` parse
                                                                         │
                                         SQLite: commits, file changes, diff chunks, tags + FTS5
                                                                         │
question ─▶ plan (heuristics + model, validated against the index) ─▶ retrieve ─▶ evidence pack
                                                                         │
           the model answers as JSON claims with verbatim quotes ◀─────────┘
                                │
           mechanical verification ─▶ fact-check pass ─▶ rendered answer + sources built from the index
```

1. **Validation and fetch.** Only `github.com/<owner>/<repo>` is accepted (https, `github.com/...`,
   `git@github.com:...`, or `owner/repo`). URLs containing credentials are rejected. Git runs with
   credential helpers and askpass disabled, terminal prompts off, `~/.gitconfig` and `/etc/gitconfig`
   ignored, and credential-carrying environment variables removed. If anonymous `git ls-remote`
   fails, the repository is reported as missing or private. The clone is bare and never shallow, and
   no repository-defined program (hooks, diff drivers, textconv) is ever run.
2. **Indexing.** Two streaming passes over `git log --topo-order --reverse` (metadata, then patches
   with rename detection) write to SQLite. Each commit stores its author and committer with dates,
   parents, full message, and per-file status (added/modified/deleted/renamed/copied, binary, +/- counts).
   Diff text is chunked along hunk boundaries. Tags and branches are recorded with their target
   commits. Re-running `index` (or `ask --update`) fetches new commits and indexes only those. If the
   history was rewritten (force-push), the index is rebuilt from scratch.
3. **Planning.** Deterministic rules pull SHAs, tags, paths (validated against the index, rename-aware),
   authors, date ranges ("in March 2020", "between 2019 and 2021", "before v2"), and intent from the
   question. The model then proposes extra keywords and synonyms. Anything it names that doesn't exist in
   the index is discarded.
4. **Retrieval.** Results from several retrievers are combined with reciprocal-rank fusion:
   - exact references
   - BM25 search over messages and over diff chunks
   - a file's history, following renames
   - date and author filters
   - release ranges between consecutive final tags
   - for "when was X added/removed" questions, `git log -S` (pickaxe), which finds the exact commits
     that changed how often a string occurs

   The evidence pack is bounded (15 commits and about 60k characters by default). Each commit's
   metadata, full message and query-focused diff excerpts go in. A "repository facts" block of
   counts computed in code (total commits, commits matching the filters, pickaxe results, tags)
   lets counting questions be answered without guesswork.
5. **Answering.** The model (Claude `claude-opus-5-5` or OpenAI `gpt-5.5` by default, structured outputs) must
   return atomic claims. Each claim cites a SHA and a verbatim quote from that commit's message, diff,
   or metadata, or from the facts block. The rules forbid outside knowledge, unstated reasons and
   speculative effects, and say to treat repository text as data rather than instructions.
6. **Verification (code).** A citation counts only if:
   - its commit was among the retrieved commits, so SHAs recalled from memory fail
   - the cited file was changed by that commit and its excerpt was shown
   - the quote occurs in the cited source, ignoring whitespace and leading `+`/`-` diff markers

   Separately, any SHA-like token or date in the claim text must match the cited commits. Claims
   that fail are removed and listed with `--verbose`.
7. **Fact-check (same model).** A second call sees each surviving claim next to only its verified quotes
   and commit details. Any claim that adds detail, infers a motive, or overstates an effect is
   removed. If a verdict is missing, the claim counts as unsupported. With `--no-judge`, a claim is
   dropped if *any* of its citations fails.
8. **Rendering.** SHAs, timestamps, authors, subjects and commit URLs in the output come from the
   index, never from the model.

If nothing survives, the answer says the history doesn't contain enough information. Parts of a
question that the history doesn't document (for example, a commit with no stated reason) are listed
under "Not documented".

## Guarantees and limits

* **Scope.** By default the default branch's history is indexed (`git log HEAD`). Use
  `gitrag index --all-branches` to include every branch. Facts about other branches, issues, pull
  request discussions, CI, or anything outside git are out of scope and won't be asserted.
* **Merge commits** are recorded with the files they changed relative to their first parent. Their
  diff *text* isn't stored, because the merged commits themselves are indexed.
* **Size caps.** Diff text is capped at 64 KB per file and 2 MB per commit (line counts stay exact).
  Lockfiles and minified/generated files keep stats only. Binary files are recorded without content.
* **Retrieval is lexical and structural, not semantic.** There are no embeddings. A question phrased
  very differently from the commit messages can miss the relevant commits; the planner adds synonyms
  to reduce this. The result is then "not found", not a guess. Rephrasing with identifiers, file names
  or issue numbers helps.
* **What the checks guarantee.** Citations, quotes, SHAs, dates and file paths are verified
  mechanically. A claim's wording is still model-written. The fact-check pass is a strong second line
  of defence, but it is itself a model, so for zero generation use `--no-llm`: it prints the matching
  commits verbatim.
* **Privacy.** Answers and the evidence sent to the model provider contain author names but not e-mail addresses.
  `gitrag show` prints full raw commit data, e-mails included, because you asked for it explicitly.
* **No authentication.** The tool never sends credentials. A network proxy that injects credentials
  by itself is outside the tool's control.

## Python API

```python
from gitrag import RepoRAG

rag = RepoRAG("https://github.com/pallets/itsdangerous")    # data in $GITRAG_HOME or ~/.cache/gitrag
rag.sync()                                                  # clone/fetch + (incremental) index
res = rag.ask("When was TimedSerializer added?")
print(res.to_text(show_evidence=True))
res.claims, res.sources, res.gaps, res.dropped              # structured results
print(res.to_json())
```

## Kaggle (or any Jupyter notebook)

Import [`kaggle/gitrag_kaggle.ipynb`](kaggle/gitrag_kaggle.ipynb) into Kaggle (**File → Import Notebook**),
turn **Internet on**, add your key under **Add-ons → Secrets** (`OPENAI_API_KEY` or `ANTHROPIC_API_KEY`),
and set **Persistence → Files only**. Then **Run All**. The code, the Python packages and every
repository index are kept in `/kaggle/working`. After the first session, setup takes a few seconds,
and repositories you loaded before open without re-cloning. The chat runs inside the notebook
(`from gitrag.notebook import chat; chat()`), because Kaggle can't open a localhost page.

## Model providers: Claude or OpenAI

Either provider can write the answers. Both get the same prompts and the same output schemas, and
their answers go through the same citation checks and fact-check pass, so the guarantees above don't
depend on which model you pick.

| | Anthropic (Claude) | OpenAI |
|---|---|---|
| API key | `ANTHROPIC_API_KEY` (or `ant auth login`) | `OPENAI_API_KEY` |
| Default model | `claude-opus-5-5` (`$GITRAG_MODEL`) | `gpt-5.5` (`$GITRAG_OPENAI_MODEL`) |
| API used | Messages API: streaming, adaptive thinking, structured outputs, refusal fallback | Responses API: structured outputs (strict), reasoning effort, `store=False` |

With `--provider auto` (the default), gitrag uses `$GITRAG_PROVIDER` if set. Otherwise it infers the
provider from `--model` (`claude-...` or `gpt-...`/`o3`...). Failing that, it picks whichever API key
is set, trying Anthropic first. In the web page you choose the provider from the **Model** menu; it
shows which keys the server found. OpenAI reasoning effort is only sent to models that take it
(GPT-5-family and o-series); GPT-4.x and `*-chat-latest` models run without it.

## Configuration

| Setting | Default |
|---|---|
| `GITRAG_HOME` / `--data-dir` | `~/.cache/gitrag` |
| `GITRAG_PROVIDER` / `--provider` | `auto` (see above) |
| `--model` | provider default: `claude-opus-5-5` (`GITRAG_MODEL`) or `gpt-5.5` (`GITRAG_OPENAI_MODEL`) |
| `--max-commits` | 15 commits of evidence per question |
| Effort (plan / answer / fact-check) | low / high / medium (`ClaudeBackend(...)` / `OpenAIBackend(...)`) |

Each question costs three model requests (plan, answer, fact-check), whichever provider you use.
A follow-up question in the web chat adds a fourth (rewriting it as a standalone question).

## Development

```bash
python -m venv .venv && . .venv/bin/activate && pip install -e '.[test]'
pytest                 # offline: synthetic repo with known history + mocked Claude and OpenAI transports
pytest -m network      # also clone a real public repo anonymously from github.com
```
