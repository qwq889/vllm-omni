# Linux pre-commit comparison

2026-12-22 · Linux aarch64 · Python 3.11.6 · pre-commit 4.7.0 · same host, isolated checkouts, same hook cache. The default pre-commit stage includes the Python 3.10 mypy target. Manual stages were not run.

| Snapshot | Scope | Passed | Failed | Skipped | Exit |
|---|---|---:|---:|---:|---:|
| [PR 5b683d2a9](head.log) | All files | 24 | 5 | 0 | 1 |
| [Upstream d3243b4be](base.log) | All files | 24 | 5 | 0 | 1 |
| [PR 5b683d2a9](focus.log) | [15 changed files](pr-files.txt) | 21 | 0 | 8 | 0 |

Both full runs failed markdownlint-cli2, mypy (Python 3.10 target), CI test marks, ShellCheck and SPDX headers. Neither full run was green. The 211 Markdown diagnostics and 964 mypy error lines match including multiplicity. One mypy batch checked 774 files on the PR and 773 on the base, with 144 errors in each. No diagnostic identified a changed PR file. All eight focused skips had no matching files.

The hooks edited the same 947 paths in each disposable checkout. The recorded SHA-256 hashes of the two git diff --no-ext-diff outputs match. Neither [head](head-changed.txt) nor [base](base-changed.txt) edits touched a PR path. No auto-fixes were committed. The [run metadata](runs.json) records the full SHAs and patch hashes. The patches are not included. The logs have ANSI colors removed and temporary paths normalized.

## Verify the recorded results

From the evidence checkout run python3 verify.py for the SHA-256 manifest and benchmark checks, then python3 linux-precommit/verify.py for hook outcomes, diagnostic multisets and file lists. The latter compares the recorded patch hashes. To regenerate them, run each command below in a separate clean checkout of the indicated code revision with the same toolchain.

    # Run once on each of the base and head revisions
    pre-commit run --all-files --color never
    git diff --no-ext-diff | sha256sum
    git diff --name-only

    # Run on a fresh head checkout with both revisions available
    git diff --name-only d3243b4be 5b683d2a9 > pr-files.txt
    pre-commit run --files $(cat pr-files.txt) --color never

These checks cover repository hygiene. Runtime measurements and videos remain pinned to e1c5075cb, the parent of the comment-only follow-up.
