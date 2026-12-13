"""Steer-select: score adapter modules against a probe direction.

Pure numpy; importable without torch.  torch is needed only inside
lora_scale.apply_lora_scale_map.

Public API
----------
score_module(A, B, s, v)  -> (float, label)   single-module score
rank_modules(lora_weights, v, alpha, r) -> {name: (score, label)}
build_scale_map(scores, top_k, amp)     -> c9-scale-map/1 dict

CLI (venv)
----------
python steer_select.py \\
    --ckpt <dir> --vector <base> --top-k N --amp A --out map.json \\
    [--report report.json]
"""

from __future__ import annotations

import json
import os
from typing import Dict, Tuple, Any

import numpy as np


# ---------------------------------------------------------------------------
# Core math
# ---------------------------------------------------------------------------


def score_module(
    A: np.ndarray,
    B: np.ndarray,
    s: float,
    v: np.ndarray,
) -> Tuple[float, str]:
    """Score one LoRA module against a probe direction v.

    delta = B.float() @ A.float() * s   (mirrors merge-voxcpm-lora.py :95)

    Priority:
      'in':  A.shape[1] == len(v)  -> score = ||delta @ v||
      'out': B.shape[0] == len(v) and A.shape[1] != len(v) -> score = ||v @ delta||
      'none': neither matches -> score = 0.0

    Returns (score, label).
    """
    delta = B.astype(np.float32) @ A.astype(np.float32) * np.float32(s)
    H = len(v)
    if A.shape[1] == H:
        score = float(np.linalg.norm(delta @ v))
        return score, "in"
    if B.shape[0] == H:
        score = float(np.linalg.norm(v @ delta))
        return score, "out"
    return 0.0, "none"


def rank_modules(
    lora_weights: Dict[str, np.ndarray],
    v: np.ndarray,
    alpha: float,
    r: int,
) -> Dict[str, Tuple[float, str]]:
    """Rank all adapter modules by score against v.

    lora_weights keys are like 'base_lm.layers.0.self_attn.q_proj.lora_A'.
    Pairs matched by stripping '.lora_A' suffix (same sort as merge-voxcpm-lora.py :95).

    Returns {module_name: (score, label)}.
    """
    a_keys = sorted(k[: -len(".lora_A")] for k in lora_weights if k.endswith(".lora_A"))
    s = alpha / r if r > 0 else 0.0
    results: Dict[str, Tuple[float, str]] = {}
    for mod in a_keys:
        A = lora_weights[f"{mod}.lora_A"]
        B = lora_weights[f"{mod}.lora_B"]
        results[mod] = score_module(A, B, s, v)
    return results


def build_scale_map(
    scores: Dict[str, float],
    top_k: int,
    amp: float,
) -> Dict[str, Any]:
    """Build a c9-scale-map/1 dict from a scored module dict.

    feat_decoder.* modules are excluded (timbre; not rate-mediating).
    top_k applies to the remaining base_lm.* + residual_lm.* modules.
    amp must be in [1.0, 2.0].

    Raises ValueError for invalid amp or top_k > available modules.
    """
    if not (1.0 <= amp <= 2.0):
        raise ValueError(f"amp={amp!r} is outside the valid range [1.0, 2.0]")

    lm_scores = {m: s for m, s in scores.items() if not m.startswith("feat_decoder.")}

    if top_k > len(lm_scores):
        raise ValueError(
            f"top_k={top_k} exceeds {len(lm_scores)} available LM/residual modules"
        )

    ranked = sorted(lm_scores.items(), key=lambda x: x[1], reverse=True)
    top = ranked[:top_k]

    return {
        "schema": "c9-scale-map/1",
        "scales": {mod: amp for mod, _ in top},
        "provenance": {
            "top_k": top_k,
            "amp": amp,
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli_main() -> None:
    import argparse
    import sys

    ap = argparse.ArgumentParser(
        description="Score LoRA modules against a probe direction."
    )
    ap.add_argument("--ckpt", required=True, help="adapter checkpoint dir")
    ap.add_argument(
        "--vector", required=True, help="base path for probe files (.npz + .meta.json)"
    )
    ap.add_argument("--top-k", type=int, required=True, help="modules to amplify")
    ap.add_argument("--amp", type=float, required=True, help="scale factor [1.0, 2.0]")
    ap.add_argument("--out", required=True, help="output map.json path")
    ap.add_argument("--report", default=None, help="optional full ranked table JSON")
    args = ap.parse_args()

    # Load probe direction
    from steer_probe import load_direction as _load_dir  # type: ignore[import-untyped]

    probe = _load_dir(args.vector)
    v = probe["v"]
    H = len(v)

    # Load LoRA weights
    try:
        from safetensors.numpy import load_file as st_load
    except ImportError:
        import struct as _struct

        # Minimal fallback: not needed for tests, but keeps CLI functional.
        ap.error("safetensors not available; install it or run inside the venv")

    weights_path = os.path.join(args.ckpt, "lora_weights.safetensors")
    cfg_path = os.path.join(args.ckpt, "lora_config.json")
    with open(cfg_path) as f:
        lora_cfg = json.load(f)

    alpha = float(lora_cfg.get("lora_config", {}).get("alpha", 1.0))
    r = int(lora_cfg.get("lora_config", {}).get("r", 1))

    lora_weights = st_load(weights_path)

    # Score all modules
    ranked = rank_modules(lora_weights, v, alpha, r)

    # Report: all modules sorted by score
    report_rows = sorted(
        [{"module": m, "score": sc, "label": lb} for m, (sc, lb) in ranked.items()],
        key=lambda x: x["score"],
        reverse=True,
    )

    if args.report:
        with open(args.report, "w") as f:
            json.dump(report_rows, f, indent=2)
        print(f"report: {args.report} ({len(report_rows)} modules)", flush=True)

    # Build scores dict (float per module)
    score_dict = {m: sc for m, (sc, _lb) in ranked.items()}

    # Provenance
    meta_path = args.vector + ".meta.json"
    with open(meta_path) as f:
        meta = json.load(f)
    scale_map = build_scale_map(score_dict, top_k=args.top_k, amp=args.amp)
    scale_map["provenance"].update(
        {
            "vector": meta,
            "vector_sha": probe.get("sha", ""),
            "ckpt": args.ckpt,
        }
    )

    with open(args.out, "w") as f:
        json.dump(scale_map, f, indent=2)
    print(
        f"scale_map: {args.out} ({len(scale_map['scales'])} modules amplified)",
        flush=True,
    )


if __name__ == "__main__":
    _cli_main()
