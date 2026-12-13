# model-lab

model-lab post-trains open-weights LLMs on a single GPU. I built it first to
train small models as Recursive Language Models (RLMs), following
[arXiv:2512.24601](https://arxiv.org/abs/2512.24601). An RLM holds the prompt
in a REPL variable and writes Python that splits the prompt, inspects the
pieces, and calls itself on them. A stronger teacher model generates those
trajectories, a grader keeps the correct ones, and the student learns from
them through SFT and DPO.

I built and ran all of it on one 32 GB GPU, which is why so much of the code
fits mixture-of-experts (MoE) models into that budget: 4-bit QLoRA over fused
expert weights, low-memory LoRA merges, and VRAM guards.

Status: pre-1.0 research code. Module layout, CLI flags and data formats may
still change. Every module in `src/`, `tests/` and `experiments/` passes the
format, lint and strict type checks; see
[docs/lint-baseline.md](docs/lint-baseline.md).

## What is in it

| Package | What it does |
|---|---|
| `model_lab.rlm` | Teacher trajectory generation, grading, SFT and DPO data conversion, evaluation and benchmarks (`python -m model_lab.rlm.main`). |
| `model_lab.tasks` | Synthetic long-context and reasoning task generators. |
| `model_lab.data` | Builders for SFT, DPO and KTO datasets, including confabulation-span DPO pairs. |
| `model_lab.gemma4_moe_fused`, `model_lab.qwen35_moe_fused`, `model_lab.gemma4_unified` | QLoRA SFT, DPO and KTO trainers for fused-MoE models on a single GPU. |
| `model_lab.merge` | Low-memory LoRA merge, SLERP merge, and W4A16 quantization. |
| `model_lab.eval` | Scoring, paired statistics, and drift and degradation checks. |
| `model_lab.weights_lab` | GGUF weight-editing lab and the `wl_kquant` Rust codec. |
| `model_lab.registry` | Model cards, SBOMs and Hugging Face publishing for the `models/` registry. |
| `model_lab.studio` | Trajectory Studio, a local web editor for trajectory JSONL files. |
| `model_lab.opsd`, `model_lab.scaffold_loop`, `model_lab.experiments` | Research probes. |
| `model_lab.ops` | VRAM probes. The GPU, disk and RAM guard scripts are in `scripts/ops/`. |

The documentation lives in `docs/`: runbooks in
[docs/guides/](docs/guides/), write-ups in [docs/blog/](docs/blog/), design
specs and plans in [docs/design/](docs/design/), research notes in
[docs/research/](docs/research/), and architecture decisions in
[docs/adr/](docs/adr/). The papers it builds on are linked from
[docs/references.md](docs/references.md).

## Requirements

- Linux and Python 3.12 or newer, with [uv](https://docs.astral.sh/uv/).
- A Rust toolchain, to build the `wl_kquant` codec that the weights lab and
  its tests import.
- For training: an NVIDIA GPU and the training stack (torch, transformers,
  trl, peft, bitsandbytes). The runbooks in `docs/guides/` record the
  versions they ran with. The default install leaves this stack out, so the
  tests and most data tools run on a CPU.

## Get started

```bash
git clone https://github.com/OttoOps/model-lab.git
cd model-lab
uv sync --dev
wheels=$(mktemp -d)
uvx maturin@1.16.0 build --release --locked \
  -m src/model_lab/weights_lab/kquant_rs/Cargo.toml -o "$wheels"
uv pip install --reinstall-package wl_kquant "$wheels"/wl_kquant-*.whl
uv run pytest
uv run python -m model_lab.rlm.main generate --help
```

Copy `.env.example` to `.env` and set the teacher and sub-call endpoints
before you generate trajectories. Generation runs the Python each model
writes, as you, on your machine. The REPL is not a sandbox, so run it in a
container or a VM when you point it at a model you do not trust.

## Contributing

Every commit carries a DCO signoff (`git commit -s`), and pull requests merge
with rebase. The [contribution guide](.github/CONTRIBUTING.md) has the rest.
Report vulnerabilities privately through the
[security policy](.github/SECURITY.md). Participation follows the
[Code of Conduct](.github/CODE_OF_CONDUCT.md).

## License

Copyright 2026 Paul Otto. The code is licensed under the Apache License 2.0,
see [LICENSE](LICENSE) and [NOTICE](NOTICE). The Markdown prose and figures
under `docs/` are licensed under
[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), see
[docs/LICENSE](docs/LICENSE). Code, scripts and data files under `docs/` stay
under Apache 2.0.
