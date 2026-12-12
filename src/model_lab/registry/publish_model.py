#!/usr/bin/env python3
"""Publish a registered model version to HuggingFace - the ONE publish path.

HF convention (grounded 2026-06-30 against Qwen/meta-llama/mistralai/bartowski/unsloth):
full-precision weights in the MAIN repo; each quant format in its OWN repo named
<Model>-<FORMAT> (e.g. -GGUF, -W4A16), NOT subfolders. This script reads
models/<model>/<version>/manifest.yaml and ships:
  MAIN repo  : model-card.md -> README.md, manifest.yaml, sbom.spdx.json, bf16
               weights, tag
  quant repos: an auto-generated short README (derived from the base card), the quant
               files, and the version tag.
Resumable/idempotent (Xet dedups). HF is a projection of the registry SSOT.

Usage:
  # everything
  src/model_lab/registry/publish_model.py gnosis-medpolicy v0.3
  # cards/meta/tags only
  src/model_lab/registry/publish_model.py gnosis-medpolicy v0.3 --no-weights
  # only the named quant repo(s)
  src/model_lab/registry/publish_model.py gnosis-medpolicy v0.3 --repos gguf
"""

import argparse
import os
import re
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import HfApi

ROOT = Path.cwd()
MODELS = ROOT / "models"


def expand(p: str) -> Path:
    return Path(os.path.expanduser(p))


def front_matter(card_text: str) -> dict[str, Any]:
    m = re.match(r"^---\n(.*?)\n---\n", card_text, re.DOTALL)
    return yaml.safe_load(m.group(1)) if m else {}


def base_body(card_text: str) -> str:
    """The base card minus its YAML front matter and leading H1, so a quant card
    can mirror the full description/eval/lineage/license below its own header.
    Drops the '(here)' marker the base uses for its own (bf16) repo row."""
    body = re.sub(r"^---\n.*?\n---\n", "", card_text, count=1, flags=re.DOTALL)
    body = re.sub(r"^\s*# .*?\n", "", body, count=1)  # drop leading H1
    return body.replace(" (here)", "").strip()


def quant_intro(fmt_key: str, base_repo: str, tag: str, man: dict[str, Any]) -> str:
    """Format-specific 'what this build is for' section (QAT / Q4_0 framing,
    runtime targeting, run snippet) inserted above the mirrored base card."""
    name = base_repo.split("/")[-1]
    qrepo = (man["hf"].get("quant_repos", {}) or {}).get(
        fmt_key, f"{base_repo}-{fmt_key.upper()}"
    )

    if fmt_key == "w4a16":
        return (
            "## This build: W4A16 (compressed-tensors)\n\n"
            "**For inference stacks that consume `compressed-tensors` - vLLM and "
            "SGLang** (~8GB VRAM). "
            "This is the quant served on our inference server as "
            "`gnosis-medpolicy`.\n\n"
            "W4A16 here is **group_size 32, symmetric int4 weights** with Google-exact "
            "min/max scales. "
            "int4 is the **same numeric scheme gemma-4's quantization-aware training "
            "(QAT) was trained "
            "against**, so int4 inference stays close to the weights Google tuned "
            "for.\n\n"
            "**Lineage note:** this quant is built from the **SLERP'd deployment "
            "build** (the fine-tune "
            "SLERP-merged with `gemma-4-12B-it-qat-q4_0-unquantized` to recover "
            "instruct/tool-use behavior) "
            "and is the exact model we serve. It is **not** a re-quantization of this "
            "repo's `main` weights, "
            "which are the **pre-SLERP** fine-tune base - the served quant and the "
            "`main` fine-tune base are "
            "intentionally distinct lineages.\n\n"
            "gemma-4's heterogeneous head dims require the `TRITON_ATTN` backend; fp8 "
            "KV is recommended.\n\n"
            "```bash\n"
            f"vllm serve {qrepo} --revision {tag} \\\n"
            "  --quantization compressed-tensors --kv-cache-dtype fp8_e4m3 \\\n"
            '  --attention-config \'{"backend":"TRITON_ATTN"}\' --max-model-len 65536\n'
            "```\n"
        )

    if fmt_key == "gguf":
        # real on-repo filenames from the manifest (basename of each gguf artifact)
        ggufs = sorted(
            Path(a["local"]).name
            for a in (man.get("artifacts") or {}).values()
            if a.get("repo") == "gguf" and str(a.get("local", "")).endswith(".gguf")
        )
        q4 = next((f for f in ggufs if "Q4_0" in f), f"{name}-{tag}.Q4_0.gguf")
        rows = (
            "\n".join(
                f"| `{f}` | {('Q4_0 (~7GB)' if 'Q4_0' in f else 'Q8_0 (~13GB)')} | "
                f"{('recommended low-footprint build' if 'Q4_0' in f else 'near-lossless, larger')} |"  # noqa: E501
                for f in ggufs
            )
            or f"| `{q4}` | Q4_0 (~7GB) | recommended low-footprint build |"
        )
        return (
            "## This build: GGUF (Q4_0 + Q8_0)\n\n"
            "**For `llama.cpp`** and llama.cpp-based runtimes (LM Studio, Ollama).\n\n"
            "| File | Quant | Notes |\n|---|---|---|\n" + rows + "\n\n"
            "**Q4_0 is the exact GGUF format Google officially ships for their gemma-4 "
            "base model**, and "
            "it is functionally equivalent to the **W4A16 int4 scheme gemma-4's QAT "
            "was trained with** - "
            "so Q4_0 is the recommended build despite being 4-bit. Q8_0 is offered as "
            "a near-lossless "
            "option.\n\n"
            "```bash\n"
            f"llama-server --hf-repo {qrepo} \\\n"
            f"  --hf-file {q4}\n"
            "```\n"
        )

    return (
        f"## This build: {fmt_key.upper()}\n\nDerived quantization of the base model.\n"
    )


def quant_readme(
    fmt_key: str, man: dict[str, Any], base_fm: dict[str, Any], card_text: str
) -> str:
    base_repo = man["hf"]["repo"]
    tag = man["hf"]["tag"]
    label = {"gguf": "GGUF", "w4a16": "W4A16 (compressed-tensors)"}.get(
        fmt_key, fmt_key.upper()
    )
    base_url = f"https://huggingface.co/{base_repo}"
    # mirror the base content tags, swap the training-method tags for format tags
    fmt_tags = {
        "w4a16": ["quantized", "w4a16", "compressed-tensors", "vllm"],
        "gguf": ["quantized", "gguf", "llama.cpp"],
    }.get(fmt_key, ["quantized", fmt_key])
    keep = [
        t
        for t in (base_fm.get("tags") or [])
        if t not in ("dpo", "slerp", "kto", "sft")
    ]
    fm = {
        "license": base_fm.get("license", "apache-2.0"),
        "base_model": [base_repo],
        "base_model_relation": "quantized",
        "pipeline_tag": "text-generation",
        "tags": keep + fmt_tags,
    }
    banner = (
        f"# {base_repo.split('/')[-1]}-{label.split()[0]}\n\n"
        f"**{label}** quantization of [`{base_repo}`]({base_url}) at **`{tag}`** "
        f'(`revision="{tag}"`). '
        f"This card mirrors the [base model card]({base_url}/tree/{tag}) for the full "
        f"description, "
        f"evaluation, lineage, intended use, and license; the base repo is "
        f"canonical.\n\n"
    )
    body = (
        banner
        + quant_intro(fmt_key, base_repo, tag, man)
        + "\n---\n\n"
        + base_body(card_text)
        + "\n"
    )
    return "---\n" + yaml.safe_dump(fm, sort_keys=False).strip() + "\n---\n\n" + body


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("version")
    ap.add_argument("--no-weights", action="store_true")
    ap.add_argument("--private", action="store_true")
    ap.add_argument(
        "--repos",
        nargs="*",
        default=None,
        help="restrict to these repo keys (main/<quant keys>); default all",
    )
    a = ap.parse_args()

    vdir = MODELS / a.model / a.version
    man = yaml.safe_load((vdir / "manifest.yaml").read_text())
    main_repo: str = man["hf"]["repo"]
    tag = man["hf"]["tag"]
    quant_repos: dict[str, str] = man["hf"].get("quant_repos", {}) or {}
    card_text = (vdir / "model-card.md").read_text()
    base_fm = front_matter(card_text)
    api = HfApi()

    # resolve repo key -> repo id
    def repo_id(key: str) -> str:
        return main_repo if key == "main" else quant_repos[key]

    # which repo keys are in play
    keys = ["main"] + list(quant_repos.keys())
    if a.repos:
        keys = [k for k in keys if k in a.repos]

    # group artifacts by repo key
    arts_by_key: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for name, art in (man.get("artifacts") or {}).items():
        arts_by_key.setdefault(art.get("repo", "main"), []).append((name, art))

    for key in keys:
        rid = repo_id(key)
        print(f"\n=== repo[{key}] = {rid} ===", flush=True)
        api.create_repo(rid, repo_type="model", private=a.private, exist_ok=True)

        # README
        if key == "main":
            api.upload_file(
                path_or_fileobj=str(vdir / "model-card.md"),
                path_in_repo="README.md",
                repo_id=rid,
                commit_message=f"{tag} model card",
            )
            for meta in ("manifest.yaml", "sbom.spdx.json"):
                if (vdir / meta).exists():
                    api.upload_file(
                        path_or_fileobj=str(vdir / meta),
                        path_in_repo=meta,
                        repo_id=rid,
                        commit_message=f"{tag} {meta}",
                    )
        else:
            import tempfile

            rd = quant_readme(key, man, base_fm, card_text)
            with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as tf:
                tf.write(rd)
                tmp = tf.name
            api.upload_file(
                path_or_fileobj=tmp,
                path_in_repo="README.md",
                repo_id=rid,
                commit_message=f"{tag} {key} card",
            )
            os.unlink(tmp)

        # weights
        if not a.no_weights:
            for name, art in arts_by_key.get(key, []):
                loc = expand(art["local"])
                dst = art.get("hf_path", "")
                if not loc.exists():
                    print(f"  WARN {name}: {loc} missing, skip", flush=True)
                    continue
                if loc.is_dir():
                    print(f"  upload {name} (folder) -> {dst or '<root>'}", flush=True)
                    api.upload_folder(
                        folder_path=str(loc),
                        repo_id=rid,
                        path_in_repo=dst,
                        ignore_patterns=["README.md", "training_args.bin", ".cache*"],
                        commit_message=f"{tag} {name}",
                    )
                else:
                    pir = f"{dst}/{loc.name}" if dst else loc.name
                    print(f"  upload {name} (file) -> {pir}", flush=True)
                    api.upload_file(
                        path_or_fileobj=str(loc),
                        path_in_repo=pir,
                        repo_id=rid,
                        commit_message=f"{tag} {name}",
                    )

        # tag
        try:
            api.create_tag(rid, tag=tag, repo_type="model")
            print(f"  tagged {tag}", flush=True)
        except Exception as e:
            print(f"  tag note: {e}", flush=True)

    print(
        f"\nPUBLISH_DONE {a.model} {tag} (repos: "
        f"{', '.join(repo_id(k) for k in keys)})",
        flush=True,
    )


if __name__ == "__main__":
    main()
