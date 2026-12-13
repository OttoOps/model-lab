# Contributing to model-lab

Bug reports, fixes, tests, documentation, and ports to new model families are
welcome. model-lab is pre-1.0, so module layout, CLI flags, and data formats
may still change.

Participation follows the [Code of Conduct](CODE_OF_CONDUCT.md). Report
suspected vulnerabilities through the private route in the
[security policy](SECURITY.md).

## Contributor signoff

Every human author, the maintainer included, must certify their contributions
under the [Developer Certificate of Origin 1.1](https://developercertificate.org/).
Read it before adding a `Signed-off-by` trailer to each commit you author:

```sh
git commit -s -m "fix: describe the change" --trailer "Github-Issue:#123"
```

Leave out the issue trailer when no issue applies.

**Your identity.** `-s` records your name and email from Git configuration, so
check that they identify you before committing. The signoff is a public, lasting
record, and a GitHub noreply email is acceptable when it matches your commit
identity. A DCO signoff is a rights attestation. It is separate from a
cryptographic commit signature and from GitHub's Verified badge.

**What you certify.** By signing off, you certify that you may submit the work
under the project's licenses: [Apache 2.0](../LICENSE) for code, and
[CC-BY-4.0](../docs/LICENSE) for Markdown prose and figures under `docs/`. The
Code of Conduct keeps its own license. Confirm any employer permission you
need. Preserve third-party licenses and attribution, and raise unclear rights
with the maintainer before you submit the material. Do not commit model
weights, or datasets whose license does not allow redistribution; link to them
instead.

**AI-assisted contributions.** A human must review the result, its sources and
licenses, and their own authority to submit it, then authorize their own
signoff. A tool must not add someone else's certification without that
authorization.

**Co-authors.** Each human co-author must add their own signoff as well as any
`Co-authored-by` credit.

**Fixing a missing signoff.** If your latest commit lacks your signoff and you
can make the certification:

```sh
git commit --amend --no-edit --signoff
git push --force-with-lease
```

For several unsigned commits, use an interactive rebase to edit and sign only
the commits you can certify, then push with `--force-with-lease`. Coordinate
before rewriting a shared contribution branch. Keep the original authors and
their signoffs, and never sign for someone else. Published `main` history is
not rewritten.

**Before merge.** The `DCO` check must pass alongside `check`. It checks that
every human commit in the PR has a `Signed-off-by` matching its author's email;
bot commits are exempt. It does not read `Co-authored-by` trailers, so the
reviewer checks each co-author's signoff by hand. Commits made in GitHub's web
editor require a signoff too.

## How changes land

Pull requests merge with **Rebase and merge**: your commits are replayed onto
`main` one by one, with no merge commit, and history stays linear. So each
commit in your branch should stand on its own:

- a Conventional Commit subject (50-char limit, imperative mood),
- a signoff (`-s`),
- passing checks.

Squash fixup commits yourself before review ends.

## Releases

You do not bump the version or push tags. The maintainer cuts each release:
a `chore: release vX.Y.Z` pull request bumps the version in `pyproject.toml`
and moves the `Unreleased` entries in `CHANGELOG.md` under the new version,
and its merge commit is tagged `vX.Y.Z`. While the version is `0.x`, a `feat`
or a breaking change bumps the minor version and anything else the patch.

Add a line under `Unreleased` in `CHANGELOG.md` for any change a user of the
package would notice.

## What this project will and will not take

model-lab post-trains open-weights models on hardware a single person can
own. Changes that make a recipe fit a smaller GPU, measure a result more
honestly, or port a trainer to a new model family fit here. Changes that need
a multi-node cluster to run or test, or that add a hosted service that
model-lab depends on, are likely out of scope, so open an issue first.

Keep these out of code, fixtures, docs and issue text:

- secrets, tokens, API keys, and credentials,
- machine-specific absolute paths,
- personal data or private email addresses,
- private repository or dataset names,
- model weights and datasets you may not redistribute.

Test fixtures use small synthetic data and made-up names.

## Find or propose work

Search [existing issues](https://github.com/OttoOps/model-lab/issues) before
opening one. Describe the problem you want to solve and how someone can
reproduce it. Discuss the approach in an issue before implementing a
substantial feature or a change to:

- the CLI flags of a trainer or the `model_lab.rlm.main` commands,
- a dataset, trajectory or checkpoint format,
- the `models/` registry layout,
- the `wl_kquant` codec's Python interface.

Small fixes and documentation changes can go straight to a pull request.

Look for work in issues labeled
[good first issue](https://github.com/OttoOps/model-lab/labels/good%20first%20issue)
or [help wanted](https://github.com/OttoOps/model-lab/labels/help%20wanted).
Comment on an issue you plan to take so others can coordinate with you. New bug
reports and feature requests start with `needs-triage`, and maintainers handle
the triage labels.

Issues use the `## Flow` metadata block (`Parent`, `Blocked by`, `Track`,
`Priority`, `Touches`) so automated workflow tools can read the dependency
graph.

## Development setup

**Requirements.** Use Linux, Python 3.12 or newer, [uv](https://docs.astral.sh/uv/),
and a Rust toolchain for the `wl_kquant` codec. To change a workflow, also
install [actionlint](https://github.com/rhysd/actionlint) and
[ShellCheck](https://www.shellcheck.net/).

**Get the code.** Fork the repository, clone your fork, and create a branch:

```sh
git clone https://github.com/YOUR_USERNAME/model-lab.git
cd model-lab
git remote add upstream https://github.com/OttoOps/model-lab.git
git switch -c fix/describe-the-change
```

**Install.** `uv sync --dev` installs the CPU toolchain the checks need. Then
build the codec into the same environment:

```sh
uv sync --dev
wheels=$(mktemp -d)
uvx maturin@1.16.0 build --release --locked \
  -m src/model_lab/weights_lab/kquant_rs/Cargo.toml -o "$wheels"
uv pip install --reinstall-package wl_kquant "$wheels"/wl_kquant-*.whl
```

Rebuild it after any change under `src/model_lab/weights_lab/kquant_rs/`.

**GPU work.** The trainers need an NVIDIA GPU and the training stack (torch,
transformers, trl, peft, bitsandbytes), which `uv sync` does not install. The
runbooks in `docs/guides/` record the versions they ran with.
`uv sync` removes every package `uv.lock` does not list, so keep a GPU
environment separate from the one the checks use, as
[docs/lint-baseline.md](../docs/lint-baseline.md) shows.

## Make and check your change

Keep a pull request focused on one change and match the surrounding style. For
a behavior change, add a regression test that runs on a CPU with small
synthetic inputs; the files in `tests/` show the pattern. A test that needs
`torch` or other GPU-stack packages skips through `pytest.importorskip` when
they are missing. For a change to a trainer, a merge or a kernel, include what
you ran on a GPU and the before and after numbers (loss, eval score, peak
VRAM, or step time).

Run the checks CI runs, from the repository root:

```sh
uv run ruff format --check
uv run ruff check
uv run mypy
uv run pytest
uv run python -m model_lab.rlm.main generate --help
actionlint                          # when you change a workflow
```

Code in `src/`, `tests/` and `experiments/` passes `mypy` under
`strict = true`, and no file there is exempt from the format, lint or type
checks. When one line can't meet a rule, exempt that line
with a reason, as [docs/lint-baseline.md](../docs/lint-baseline.md) describes.

For documentation-only changes, check the examples and links, and say that no
code tests were needed.

## Submit a pull request

1. Use a short, imperative Conventional Commit subject of 50 characters or
   less, such as `fix: drop over-length DPO pairs`. When a commit addresses an
   issue, add its trailer with `git commit -s --trailer "Github-Issue:#123"`.
2. Push your branch to your fork and open a PR against `OttoOps/model-lab`'s
   `main` branch. Draft PRs are useful for work that needs early feedback.
3. Explain the change, link the issue, and list the checks you ran. Use
   `Closes #123` only when the PR fully addresses that issue.
4. Keep your branch current with `main` and respond to review comments. Before
   merge, the `DCO` check and CI must pass and review conversations must be
   resolved.

Discuss the code and its behavior respectfully. Be specific when reporting a
problem or suggesting a change, and allow time for maintainer review.

## AI review

Merging into `main` needs the `ai-review` status to pass. The `ai-review gate`
workflow sets it on the head commit from the configured AI reviewer: pending
until that reviewer has accepted the head commit, success once it has, and
failure if it rejects it. A push resets it to pending.

When the reviewer is unavailable, a maintainer passes the check by hand in one
of two ways:

- The `ai-review-skip` label passes every commit of the pull request while it
  is on.
- A `/ai-review skip` comment passes the head commit the pull request had when
  the comment was posted, and no later push. The workflow records the skip on
  that commit's status, so a later review or event does not undo it. It counts
  only from someone with write, maintain or admin permission on the
  repository, whatever their organization membership shows, and it is ignored
  when the head changed after the comment was posted: comment again on the new
  head.

A commit status belongs to the commit, not the pull request. When two open
pull requests share a head commit, the status fails on both until all but one
are closed, so one pull request's review or skip never passes another. The
gate checks the one left again when another closes, or when another's branch
in this repository moves to a new commit. After a push from a fork, the next
event on the one left, such as a review or a label change, checks it again.
Runs that check the same commit go one at a time, and a newer one cancels an
older one, so the last check of a commit sees every pull request that moved to
or from it. Runs started by a comment do not wait for the others.

When the workflow cannot read pull requests, reviews, comments, check runs or
statuses from the GitHub API, or cannot set the status, the run fails, and
`ai-review` keeps the last status set. Re-run the workflow, or trigger it again
with any event on the pull request.

In a merge queue, the workflow sets `ai-review` on the queue's merge commit:
success when the queued pull request's head commit has a passing `ai-review`
status, failure otherwise.

The repository variable `AI_REVIEWER` picks the reviewer, `coderabbit` when it
is unset.

- `coderabbit`: [CodeRabbit](https://www.coderabbit.ai/) reviews pull requests
  that are ready for review, and again after each push until it has reviewed
  two commits, when it pauses; `@coderabbitai review` reviews the latest
  commit. The status passes when CodeRabbit approves the head commit. Only
  Major and Critical findings block: it requests changes for those and
  approves once its threads are resolved. Minor and Trivial findings are
  advisory. Its settings are in `.coderabbit.yaml`.
- `codex`: [Codex code review](https://learn.chatgpt.com/docs/third-party/github)
  comments with P0 and P1 findings and keeps a summary comment that records
  which commit it reviewed. The status passes once that review of the head
  commit has finished; comment `@codex review` to ask again.
- `heydeer`: [HeyDeer](https://heydeer.ai/) reports on its `HeyDeer Review`
  check run and posts its findings as a review of the pull request. The
  status passes when that check succeeds on the head commit and HeyDeer has
  posted its review of this pull request at that commit, which it does on a
  clean review too, and fails when the check fails; a skipped or cancelled
  review leaves it pending. The check run belongs to the commit, so the review
  ties the pass to the pull request it reviewed. Comment `@heydeer review` to
  ask again.

Switching reviewers also means turning automatic reviews on for the new one
and off for the old one. Every reviewer's inline comments are review
conversations, so resolve each one, with a fix or a reply, before merge.
Every reviewer is asked to follow the review guidelines in
[AGENTS.md](../AGENTS.md).

Changes to the CodeRabbit configuration, `AGENTS.md`, `models/`, `docs/adr/`
and `.github/`, which holds the CI workflows and `CODEOWNERS`, also need
approval from a code owner listed in `.github/CODEOWNERS`.

## Architecture decisions (ADRs)

Record settled, non-obvious architecture choices as ADRs under `docs/adr/`,
starting from [docs/adr/0000-template.md](../docs/adr/0000-template.md).
An accepted ADR is never edited. A new ADR supersedes it.
