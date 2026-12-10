# Gnosis Model Registry

**This directory is the single source of truth (SSOT) for every Gnosis model, version, card,
manifest, and SBOM.** HuggingFace repos are a *published projection* of what's here - never
hand-edit a model card on HF; edit it here and re-publish.

> Agents: start at [`registry.yaml`](registry.yaml) (machine-readable index of all models,
> current/served versions, HF repos, and eval numbers). Drill into
> `models/<model>/<version>/manifest.yaml` for full per-version detail.

## What lives here (and what doesn't)

| In git (here) | NOT in git |
|---|---|
| `registry.yaml` - the index | model **weights** (any format) |
| per-version `model-card.md` (== the HF README) | - they live in HF (distribution) |
| per-version `manifest.yaml` (lineage, producer, eval, artifact map) | - and `.models/` (local build cache, gitignored) |
| per-version `sbom.spdx.json` (SPDX AI-BOM) | |

Weights are large and binary - they belong in HF (git + Xet) and the local build cache, not in
the code repo. The manifest records *where* each artifact is and its identity.

**HF layout (convention, grounded against Qwen/meta-llama/bartowski/unsloth):** full-precision
weights in the MAIN repo (`Gnosis-<Specialty>-<Size>`); each quant format in its OWN repo
(`...-GGUF`, `...-W4A16`), never subfolders. The manifest's `hf.quant_repos` + per-artifact `repo`
key drive this; `publish_model.py` auto-generates a short README for each quant repo from the base
card.

## Layout

```
models/
  registry.yaml                      # index (READ THIS FIRST)
  REGISTRY.md                        # this file
  <model>/
    MODEL.md                         # specialty overview + cross-version lineage
    <version>/
      model-card.md                  # canonical card == HF README at this tag
      manifest.yaml                  # machine-readable: lineage, producer, eval, artifact map
      sbom.spdx.json                 # SPDX 3.0 AI-profile SBOM
```

Version dirs are **immutable once published** (supersede with a new version, like ADRs).

## Lifecycle

1. Train / build -> weights land in `.models/` (build cache).
2. Author the version's `model-card.md` + `manifest.yaml` here.
3. `src/model_lab/registry/gen_sbom.py <model> <version>` -> `sbom.spdx.json`.
4. `src/model_lab/registry/publish_model.py <model> <version>` -> creates/updates the HF repo: uploads
   `model-card.md` **as README.md**, the manifest + SBOM, and the weights named in the manifest's
   artifact map; tags the HF repo with the version; flips `registry.yaml` status.
5. To serve it: point `inference-server` `localai-vllm.service` at the W4A16 artifact (the on-wire
   id stays the version-less `gnosis-medpolicy`).

## Naming convention

Org `gnosis-lm`; one HF repo per specialty+size (`Gnosis-<Specialty>-<Size>`); version as a git
**tag** (`@v0.3`). `v13` = the SFT ancestor; the preference-tuned line is `v0.2`, `v0.3`, ...
See `reference_gnosis-model-name`.
