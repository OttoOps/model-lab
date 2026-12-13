# Lint and type-check baseline

The baseline is empty. `ruff format --check`, `ruff check` and `mypy` hold
every Python file in `src/`, `tests/` and `experiments/` to the full rules,
with no per-file exemptions.

## What the baseline holds

| Gate | Baseline | Where it lived |
| --- | --- | --- |
| `ruff format --check` | 0 Python files | `[tool.ruff.format] exclude`, now deleted |
| `ruff check` | 0 files with per-file rule exemptions | `[tool.ruff.lint.per-file-ignores]`, now deleted |
| `mypy --strict` | 0 modules with `ignore_errors` | a `[[tool.mypy.overrides]]` block, now deleted |

Every module is type-checked under `strict = true`. The lint rules are `E`,
`F`, `I`, `UP`, `B` and `SIM` at 88 columns.

## What stays, and why

Two kinds of setting in `pyproject.toml` remain. The mypy import overrides
skip no rule, because the code they cover is still checked. The path excludes
keep ruff off files that record what was published or what ran, all of them
outside the three checked directories.

A mypy override sets `ignore_missing_imports` for the packages CI does not
install: the GPU and training stack (`torch`, `transformers`, `trl`, `peft`,
`bitsandbytes`, `safetensors` and the rest), the optional extras, and the two
helpers the `experiments/voxcpm-pacelab` scripts import from their own
directory, `lora_scale` and `steer_probe`, which this repository does not
carry. The code that imports those packages is still checked, and the imports
type as `Any`.

A second override does the same for `prehend`. CI installs it, but it ships no
`py.typed` marker, so mypy will not read its annotations and its imports type
as `Any` too.

`ruff format` also formats the Python blocks in Markdown files. A block that
holds a fragment, such as indented method bodies or keyword arguments cut from
a call, sits between `<!-- fmt: off -->` and `<!-- fmt: on -->` so the
formatter leaves it as written.

The model cards under `models/<model>/<version>/` sit in `[tool.ruff]
extend-exclude`. A published version directory is immutable, and its
`model-card.md` is the Hugging Face README at that tag, so no formatter may
change its bytes.

The `scripts/` and `snapshots/` directories under `docs/research/` sit in the
same `extend-exclude`, and in mypy's `exclude`. They hold the scripts and
fetched pages behind a research report's numbers, kept as they ran (see
[docs/research/weights-lab/README.md](research/weights-lab/README.md)).

`force-exclude = true` keeps ruff off every excluded path even when a command
or an editor names the file directly.

## Adding an exemption

Don't bring back a baseline list. Fix a new violation. When the fix would
change behavior, or the rule is wrong for that one line, exempt that line
alone and write down why:

- a lint rule: `# noqa: <code>  # <reason>` on the line, or the reason in a
  comment on the line above it;
- a type error: `# type: ignore[<code>]  # <reason>`.

The code names the one rule the line is exempt from. The reason says why
the line can't meet the rule, such as "a module-level import after
`pytest.importorskip`" or "the test passes a `str` on purpose". Some older
exemptions predate this rule and carry no reason; a new exemption without one
doesn't pass review.

## Tests on a CPU

`uv sync --dev` installs no GPU or training stack. Tests that need `torch`,
`bitsandbytes` or `prehend` skip through `pytest.importorskip`, and tests that
read run data that is not in the repo skip when it is missing. Point uv at a
separate environment when you keep a GPU venv in `.venv`, since `uv sync`
removes every package `uv.lock` does not list:

```bash
UV_PROJECT_ENVIRONMENT=/tmp/model-lab-ci uv sync --dev
UV_PROJECT_ENVIRONMENT=/tmp/model-lab-ci uv run pytest
```
