# Security policy

## Supported code

model-lab is under active pre-1.0 development. Security fixes go to the latest
release and to the current `main` branch. We investigate suspected
vulnerabilities in those two. Include the commit or version you tested so we
can identify the affected code.

There is no maintained older release series or backport commitment. When
model-lab reaches 1.0, this section will name the series that receive fixes.

## Report a vulnerability privately

Use [GitHub private vulnerability reporting](https://github.com/OttoOps/model-lab/security/advisories/new).
Do not open a public issue or pull request with exploit details or live
credentials. The maintainer, `potto007`, reviews reports through the private
advisory and may invite the people needed to investigate or fix the problem.

Include what you know:

- The affected module and commit or release version.
- Your OS and Python version, and for GPU code the GPU, CUDA driver and
  training-stack versions.
- The security impact and the steps to reproduce.
- A minimal proof of concept that uses synthetic data and a small script or
  command sequence.
- Any mitigation you have found.

Remove tokens, API keys, machine-specific absolute paths, and personal data
from attachments and from any script or log you paste. Test only on systems
you control or have permission to assess.

If details have already been posted publicly, link that post in the private
report and avoid adding further exploit detail there.

## Scope

Reports about these components belong here:

- The `model_lab` package and the scripts in `scripts/` and `experiments/`.
- The `wl_kquant` Rust codec in `src/model_lab/weights_lab/kquant_rs/` and its
  Python bindings.
- Trajectory Studio (`python -m model_lab.studio`), the local web editor.
- The `models/` registry tooling that writes model cards and SBOMs and
  publishes them to Hugging Face.
- The GitHub workflows in `.github/workflows/`.

In scope, for example:

- Memory-safety bugs in `wl_kquant`, such as an out-of-bounds read or write on
  a crafted GGUF tensor.
- A file outside the requested output directory being written or deleted by
  an exporter, merge, or checkpoint writer.
- Trajectory Studio answering anyone but the local user, or letting a web page
  read or change files through it.
- The registry tooling publishing to a Hugging Face repository other than the
  one the manifest names, or uploading files it should not.
- A workflow that runs untrusted pull-request code with write permissions or
  secrets.
- A token or API key written to a log, a model card, or a run artifact.

Out of scope here:

- Python code a model writes during RLM generation or evaluation.
  model-lab runs that code as you, by design, and the REPL is not a sandbox.
  Run generation in a container or a VM when you do not trust the model.
- Loading a checkpoint, dataset or pickle from a source you do not trust.
  Several loaders use `torch.load` or pickle, which run code from the file.
- Vulnerabilities in upstream dependencies such as PyTorch, transformers or
  llama.cpp. Report those to their projects.
- Other local processes running as the same user, which share the user's
  trust boundary.

Ordinary bugs, usage questions, and feature requests belong in
[GitHub Issues](https://github.com/OttoOps/model-lab/issues).
Conduct concerns follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Triage and disclosure

The maintainer reviews reports, asks for missing details, and coordinates
fixes and disclosure with the reporter through the private advisory. Timing
depends on severity and maintainer availability. There is no guaranteed
acknowledgement or fix deadline, and no bug bounty.

For a confirmed issue, we aim to publish an advisory alongside a fix or a
useful mitigation, naming the affected commits or versions and the fix.
Reporters are credited when they want to be. Keep exploit details and
proposed fixes in the private advisory while we coordinate publication.
