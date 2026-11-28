"""Command-line interface: gitrag index | ask | chat | show | info."""

from __future__ import annotations

import argparse
import sys

from .fetch import RepoAccessError
from .gitcmd import GitError
from .urls import InvalidRepoURL


def _progress(quiet: bool):
    return (lambda _m: None) if quiet else (lambda m: print(m, file=sys.stderr, flush=True))


def _make(args):
    from .rag import RepoRAG
    return RepoRAG(args.url, data_dir=args.data_dir, all_branches=getattr(args, "all_branches", False),
                   model=getattr(args, "model", None), max_commits=getattr(args, "max_commits", 15))


def _answer(rag, args, question: str) -> int:
    res = rag.ask(question, use_llm=not args.no_llm, judge=not args.no_judge, progress=_progress(args.quiet))
    if args.json:
        print(res.to_json())
    else:
        print(res.to_text(show_evidence=args.show_evidence, verbose=args.verbose))
    return 0 if res.status != "not_found" else 3


def cmd_index(args) -> int:
    rag = _make(args)
    st = rag.sync(force_rebuild=args.rebuild, progress=_progress(args.quiet))
    print(f"{rag.repo.slug}: {st.total_commits} commits indexed ({st.new_commits} new"
          f"{', full rebuild' if st.rebuilt else ''}) in {st.seconds:.1f}s. Data: {rag.home}")
    return 0


def cmd_ask(args) -> int:
    rag = _make(args)
    if args.update:
        rag.sync(progress=_progress(args.quiet))
    return _answer(rag, args, args.question)


def cmd_chat(args) -> int:
    rag = _make(args)
    if args.update:
        rag.sync(progress=_progress(args.quiet))
    rag.ensure_index(_progress(args.quiet))
    print(f"Ask about the history of {rag.repo.slug}. Empty line or Ctrl-D to quit.", file=sys.stderr)
    while True:
        try:
            q = input("? ").strip()
        except EOFError:
            break
        if not q:
            break
        try:
            _answer(rag, args, q)
        except Exception as e:  # keep the session alive on per-question errors
            print(f"error: {e}", file=sys.stderr)
        print()
    return 0


def cmd_show(args) -> int:
    rag = _make(args)
    print(rag.show(args.ref, diff=args.diff, path=args.path))
    return 0


def cmd_info(args) -> int:
    rag = _make(args)
    info = rag.info()
    print(f"Repository:     {info['repository']}  ({'all branches' if info['mode'] == 'branches' else info['head_ref']})")
    print(f"Commits:        {info['commit_count']} (merges: {info['merge_count']})")
    if info["first_commit"]:
        print(f"First commit:   {info['first_commit']['sha'][:12]}  {info['first_commit']['author_date']}  "
              f"\"{info['first_commit']['subject']}\"")
        print(f"Latest commit:  {info['last_commit']['sha'][:12]}  {info['last_commit']['author_date']}  "
              f"\"{info['last_commit']['subject']}\"")
    print(f"Tags:           {info['tag_count']}")
    print(f"Indexed at:     {info['indexed_at']}")
    print(f"Storage:        {info['storage']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gitrag", description="Source-cited answers about a public GitHub "
                                "repository's commit history.")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", help="Where clones and indexes are stored (default: $GITRAG_HOME or ~/.cache/gitrag).")
    common.add_argument("-q", "--quiet", action="store_true", help="No progress messages.")
    common.add_argument("--all-branches", action="store_true",
                        help="Index every branch instead of only the default branch's history.")
    asking = argparse.ArgumentParser(add_help=False)
    asking.add_argument("--no-llm", action="store_true", help="Do not call Claude: list matching commits verbatim.")
    asking.add_argument("--no-judge", action="store_true",
                        help="Skip the second-pass fact-check (claims with any invalid citation are then dropped).")
    asking.add_argument("--model", help="Claude model ID (default: $GITRAG_MODEL or claude-opus-5-5).")
    asking.add_argument("--max-commits", type=int, default=15, help="Max commits given to the model as evidence.")
    asking.add_argument("--update", action="store_true", help="Fetch and index new commits before answering.")
    asking.add_argument("--json", action="store_true", help="Machine-readable output.")
    asking.add_argument("--show-evidence", action="store_true", help="Print the verified quote behind each claim.")
    asking.add_argument("-v", "--verbose", action="store_true", help="Also list removed (unverifiable) statements.")

    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("index", parents=[common], help="Clone/fetch the full history and (re)build the index.")
    s.add_argument("url")
    s.add_argument("--rebuild", action="store_true", help="Rebuild the index from scratch.")
    s.set_defaults(func=cmd_index)

    s = sub.add_parser("ask", parents=[common, asking], help="Answer one question.")
    s.add_argument("url")
    s.add_argument("question")
    s.set_defaults(func=cmd_ask)

    s = sub.add_parser("chat", parents=[common, asking], help="Interactive questions.")
    s.add_argument("url")
    s.set_defaults(func=cmd_chat)

    s = sub.add_parser("show", parents=[common], help="Print raw data of one commit (explicit request).")
    s.add_argument("url")
    s.add_argument("ref", help="Commit SHA (or unique prefix), tag, or branch.")
    s.add_argument("--diff", action="store_true", help="Include the stored diff.")
    s.add_argument("--path", help="Only this file.")
    s.set_defaults(func=cmd_show)

    s = sub.add_parser("info", parents=[common], help="Summary of the indexed repository.")
    s.add_argument("url")
    s.set_defaults(func=cmd_info)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (InvalidRepoURL, RepoAccessError, KeyError, ValueError) as e:
        print(f"error: {e.args[0] if e.args else e}", file=sys.stderr)
        return 2
    except GitError as e:
        print(f"git error: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    except Exception as e:  # API errors: give a clear message instead of a traceback
        try:
            import anthropic
        except ImportError:
            raise e
        if isinstance(e, anthropic.AuthenticationError):
            print("error: Claude API credentials are missing or invalid. Set ANTHROPIC_API_KEY (or run "
                  "`ant auth login`), or use --no-llm.", file=sys.stderr)
        elif isinstance(e, anthropic.RateLimitError):
            print("error: rate limited by the Claude API; retry later.", file=sys.stderr)
        elif isinstance(e, anthropic.APIStatusError):
            print(f"error: Claude API returned {e.status_code}: {e.message}", file=sys.stderr)
        elif isinstance(e, anthropic.APIConnectionError):
            print("error: could not reach the Claude API.", file=sys.stderr)
        else:
            from .llm import LLMError
            if isinstance(e, LLMError):
                print(f"error: {e}", file=sys.stderr)
            else:
                raise
        return 1


if __name__ == "__main__":
    sys.exit(main())
