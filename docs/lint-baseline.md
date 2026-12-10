# Lint and type-check baseline

`ruff format --check`, `ruff check` and `mypy` pass because `pyproject.toml`
carries a baseline of the violations the code had when it was published. New
files get the full rules, and a file in the baseline is held only to the rules
it already passed.

## What the baseline holds

| Gate | Baseline | Where it lives |
| --- | --- | --- |
| `ruff format --check` | 149 Python files and 8 Markdown files | `[tool.ruff.format] exclude` |
| `ruff check` | 147 files with per-file rule exemptions | `[tool.ruff.lint.per-file-ignores]` |
| `mypy --strict` | 156 modules with `ignore_errors` | one `[[tool.mypy.overrides]]` block |

Every other module is type-checked under `strict = true`. The lint rules are
`E`, `F`, `I`, `UP`, `B` and `SIM` at 88 columns.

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
