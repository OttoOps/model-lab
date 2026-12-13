#!/usr/bin/env python
"""Repo-local port of a LoRA merge script with per-prefix scale support.

Upstreaming to model-lab is a follow-up task.

Merge a VoxCPM LoRA checkpoint into full base weights -> self-contained model dir.
W += (B.float() @ A.float()) * (alpha/r) * prefix_scale per adapted linear,
computed fp32, stored back in the base dtype. Copies everything else from the
base snapshot verbatim, so the output dir loads with VoxCPM.from_pretrained(<dir>).

Canonical usage (always a NEW out dir; never the production voxcpm2-narrator in place):
  /srv/src/voxcpm/.venv/bin/python scripts/lib/merge-voxcpm-lora.py \\
      --lora <ckpt> \\
      --scale-lm X \\
      --scale-dit Y \\
      --out /srv/models/voxcpm2-narrator-c7
"""

import argparse
import sys
from pathlib import Path

# ---- stdlib-only phase: argparse + scale validation before any heavy import ----


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Merge a VoxCPM LoRA checkpoint into base weights with optional scale "
            "control."
        )
    )
    ap.add_argument(
        "--lora",
        required=True,
        help="Checkpoint dir with lora_weights.safetensors + lora_config.json",
    )
    ap.add_argument(
        "--out", required=True, help="Output directory for the merged model"
    )
    ap.add_argument(
        "--scale",
        type=float,
        default=None,
        help="Global LoRA scale applied to all prefixes (default: 1.0)",
    )
    ap.add_argument(
        "--scale-lm",
        type=float,
        default=None,
        help="LM-prefix scale override (base_lm., residual_lm.); overrides --scale",
    )
    ap.add_argument(
        "--scale-dit",
        type=float,
        default=None,
        help="DiT-prefix scale override (feat_decoder.); overrides --scale",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing model.safetensors in --out",
    )
    return ap.parse_args()


def main() -> None:
    args = _parse_args()

    # Make lora_scale importable (stdlib-only, same package dir)
    from lora_scale import resolve_scales  # noqa: E402

    # Validate scales before any heavy import
    try:
        scales = resolve_scales(args.scale, args.scale_lm, args.scale_dit)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)

    out = Path(args.out).expanduser().resolve()

    # Overwrite guard - protect production model dir
    if (out / "model.safetensors").exists() and not args.force:
        print(
            f"Error: {out / 'model.safetensors'} already exists. "
            "Re-run with --force to overwrite.",
            file=sys.stderr,
        )
        sys.exit(1)

    # ---- heavy imports only after validation passes ----
    import json
    import shutil

    import torch  # noqa: F401 - needed for tensor math
    from safetensors.torch import load_file, save_file

    lora_dir = Path(args.lora).resolve()
    cfg = json.loads((lora_dir / "lora_config.json").read_text())
    base = Path(cfg["base_model"])
    alpha = float(cfg["lora_config"]["alpha"])
    r = int(cfg["lora_config"]["r"])
    base_scale = alpha / r

    out.mkdir(parents=True, exist_ok=True)

    # Copy all non-model files from base verbatim (preserve curated README.md)
    for f in base.iterdir():
        if f.name == "README.md" and (out / "README.md").exists():
            continue
        if f.name != "model.safetensors" and f.is_file():
            shutil.copy(f, out / f.name)

    weights = load_file(base / "model.safetensors")
    lora = load_file(lora_dir / "lora_weights.safetensors")
    pairs = sorted(k[: -len(".lora_A")] for k in lora if k.endswith(".lora_A"))

    per_prefix_modules: dict[str, int] = {prefix: 0 for prefix in scales}

    for mod in pairs:
        wk = f"{mod}.weight"

        # Resolve per-prefix scale; fail loudly on namespace drift
        matched_prefix = None
        prefix_scale = None
        for prefix, s in scales.items():
            if mod.startswith(prefix):
                matched_prefix = prefix
                prefix_scale = s
                break
        if matched_prefix is None:
            print(
                f"Error: module '{mod}' matched no known prefix in "
                f"{list(scales.keys())}. Namespace drift - update lora_scale.py.",
                file=sys.stderr,
            )
            sys.exit(1)

        per_prefix_modules[matched_prefix] += 1

        A = lora[f"{mod}.lora_A"].float()
        B = lora[f"{mod}.lora_B"].float()
        delta = (B @ A) * base_scale * prefix_scale
        assert weights[wk].shape == delta.shape, f"shape mismatch at {wk}"
        weights[wk] = (weights[wk].float() + delta).to(weights[wk].dtype)

    save_file(weights, out / "model.safetensors")

    prov = {
        "base_model": str(base),
        "lora_checkpoint": str(lora_dir),
        "merged_modules": len(pairs),
        "scale": base_scale,
        "lora_scale": scales,
        "per_prefix_modules": per_prefix_modules,
    }
    (out / "MERGE_PROVENANCE.json").write_text(json.dumps(prov, indent=2) + "\n")
    print(
        f"merged {len(pairs)} modules "
        f"(base_scale={base_scale}, lora_scale={scales}) -> {out}"
    )


if __name__ == "__main__":
    main()
