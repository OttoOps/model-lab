# Lint and type-check baseline

`ruff format --check`, `ruff check` and `mypy` pass because `pyproject.toml`
carries a baseline of the violations the code had when it was published. New
files get the full rules, and a file in the baseline is held only to the rules
it already passed.

## What the baseline holds

| Gate | Baseline | Where it lives |
| --- | --- | --- |
| `ruff format --check` | 42 Python files | `[tool.ruff.format] exclude` |
| `ruff check` | 35 files with per-file rule exemptions | `[tool.ruff.lint.per-file-ignores]` |
| `mypy --strict` | 47 modules with `ignore_errors` | one `[[tool.mypy.overrides]]` block |

Every other module is type-checked under `strict = true`. The lint rules are
`E`, `F`, `I`, `UP`, `B` and `SIM` at 88 columns.

A second mypy override sets `ignore_missing_imports` for the packages CI does
not install: the GPU and training stack (`torch`, `transformers`, `trl`,
`peft`, `bitsandbytes`, `safetensors` and the rest), the optional extras, and
the two helpers the `experiments/voxcpm-pacelab` scripts import from their own
directory, `lora_scale` and `steer_probe`, which this repository does not carry.
It is not part of the baseline, because the code that imports those packages is
still checked, and the imports type as `Any`.

A third override does the same for `prehend`. CI installs it, but it ships no
`py.typed` marker, so mypy will not read its annotations and its imports type
as `Any` too.

`ruff format` also formats the Python blocks in Markdown files. A block that
holds a fragment, such as indented method bodies or keyword arguments cut from
a call, sits between `<!-- fmt: off -->` and `<!-- fmt: on -->` so the
formatter leaves it as written.

The model cards under `models/<model>/<version>/` sit in `[tool.ruff]
extend-exclude` instead. A published version directory is immutable, and its
`model-card.md` is the Hugging Face README at that tag, so no formatter may
change its bytes. `force-exclude = true` keeps ruff off them, and off every
file in the baseline exclude list, even when a command or an editor names the
file directly.

## Shrinking it

Take a file out of the baseline in a change that already touches it:

1. Delete the file's entry from the format `exclude` list, its line from
   `per-file-ignores`, or its module from the mypy override.
2. Fix what the gate now reports, with `uv run ruff format <file>`,
   `uv run ruff check --fix <file>`, or by hand for mypy.
3. Run all four gates before you commit.

Don't add new code to the baseline. A new violation gets fixed, or gets a
`# noqa` or `# type: ignore[code]` on its line with the reason.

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
