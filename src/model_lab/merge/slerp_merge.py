"""SLERP merge for two HF models (same architecture).

Spherical linear interpolation between two sets of weights, with per-layer
t scheduling (Variant G from Lu et al.: different curves for attn vs MLP,
linear interpolation between control points across layers).

Memory-maps safetensors so peak RAM is ~one layer from each model, not 2x full.

Usage:
    python -m model_lab.merge.slerp_merge \
        --model-a google/gemma-4-12B-it-qat-q4_0-unquantized \
        --model-b .models/gemma-4-12B-sft-merged \
        --output .models/gemma-4-12B-sft-slerp \
        --schedule variant-g

    # Or uniform t:
    python -m model_lab.merge.slerp_merge \
        --model-a google/gemma-4-12B-it-qat-q4_0-unquantized \
        --model-b .models/gemma-4-12B-sft-merged \
        --output .models/gemma-4-12B-sft-slerp \
        --t 0.5
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

SCHEDULES = {
    # Variant G from Lu et al. - linear layer progression
    # Control points interpolated across layers 0..N-1
    # t=0 -> pure model A (instruct), t=1 -> pure model B (fine-tuned)
    "variant-g": {
        "self_attn": [0.0, 0.5, 0.3, 0.7, 1.0],
        "mlp": [0.0, 0.3, 0.5, 0.7, 1.0],
        "default": [0.0, 0.4, 0.4, 0.7, 1.0],
    },
    "uniform-03": {"self_attn": [0.3], "mlp": [0.3], "default": [0.3]},
    "uniform-05": {"self_attn": [0.5], "mlp": [0.5], "default": [0.5]},
    "uniform-07": {"self_attn": [0.7], "mlp": [0.7], "default": [0.7]},
}


def _interp_schedule(control_points: list[float], num_layers: int) -> list[float]:
    """Linearly interpolate control points across num_layers positions."""
    if len(control_points) == 1:
        return control_points * num_layers
    xs = np.linspace(0, 1, len(control_points))
    layer_xs = np.linspace(0, 1, num_layers)
    return list(np.interp(layer_xs, xs, control_points))


def slerp(v0: torch.Tensor, v1: torch.Tensor, t: float) -> torch.Tensor:
    """Spherical linear interpolation between two tensors.

    Operates on flattened vectors, reshapes back. Falls back to lerp when
    vectors are nearly parallel (cos > 0.9995) to avoid numerical issues.
    """
    orig_shape = v0.shape
    orig_dtype = v0.dtype

    a = v0.flatten().float()
    b = v1.flatten().float()

    # Normalize
    a_norm = torch.nn.functional.normalize(a, dim=0)
    b_norm = torch.nn.functional.normalize(b, dim=0)

    cos_omega = torch.clamp(torch.dot(a_norm, b_norm), -1.0, 1.0)

    if cos_omega.abs() > 0.9995:
        result = (1.0 - t) * a + t * b
    else:
        omega = torch.acos(cos_omega)
        sin_omega = torch.sin(omega)
        result = (torch.sin((1.0 - t) * omega) / sin_omega) * a + (
            torch.sin(t * omega) / sin_omega
        ) * b

    # Defensive guard: a non-finite slerp result (e.g. a degenerate vector that slips
    # the cos guard, or a zero-norm row) quantizes to a malformed Q4_0 block that
    # SEGFAULTS llama.cpp on load. Replace any non-finite element with the plain lerp
    # (finite whenever a,b are finite). slerp.nonfinite is summed by the caller.
    if not torch.isfinite(result).all():
        lerp = (1.0 - t) * a + t * b
        bad = ~torch.isfinite(result)
        slerp.nonfinite = getattr(slerp, "nonfinite", 0) + int(bad.sum())  # type: ignore[attr-defined]  # function-attribute counter read via getattr in main
        result = torch.where(torch.isfinite(result), result, lerp)

    return result.to(orig_dtype).reshape(orig_shape)


def _resolve_model(path: str) -> Path:
    p = Path(path)
    if p.is_dir():
        return p
    cache = Path.home() / ".cache/huggingface/hub"
    slug = f"models--{path.replace('/', '--')}"
    model_dir = cache / slug
    if not model_dir.exists():
        raise SystemExit(f"not found: {path} (looked in {model_dir})")
    snapshots = sorted((model_dir / "snapshots").iterdir())
    if not snapshots:
        raise SystemExit(f"no snapshots in {model_dir / 'snapshots'}")
    return snapshots[-1]


def _layer_num(key: str) -> int | None:
    parts = key.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


def _component_type(key: str) -> str:
    if "self_attn" in key:
        return "self_attn"
    if "mlp" in key:
        return "mlp"
    return "default"


def _layer_group(key: str) -> str:
    parts = key.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return f"layer_{int(parts[i + 1]):03d}"
    return "other"


def merge(
    model_a: str,
    model_b: str,
    out_dir: Path,
    schedule: dict[str, list[float]],
    num_layers: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    dir_a = _resolve_model(model_a)
    dir_b = _resolve_model(model_b)

    # Build per-layer t values for each component type
    t_schedules = {}
    for comp, points in schedule.items():
        t_schedules[comp] = _interp_schedule(points, num_layers)
        print(
            f"  {comp} t range: {t_schedules[comp][0]:.3f} "
            f"-> {t_schedules[comp][-1]:.3f}"
        )

    # Collect all keys from model A
    files_a = sorted(dir_a.glob("model-*.safetensors")) or sorted(
        dir_a.glob("model.safetensors")
    )
    files_b = sorted(dir_b.glob("model-*.safetensors")) or sorted(
        dir_b.glob("model.safetensors")
    )
    if not files_a or not files_b:
        raise SystemExit(f"no safetensors in {dir_a} or {dir_b}")

    keys_a = {}
    for sf in files_a:
        with safe_open(sf, framework="pt") as f:
            for k in f.keys():  # noqa: SIM118
                keys_a[k] = sf

    keys_b = {}
    for sf in files_b:
        with safe_open(sf, framework="pt") as f:
            for k in f.keys():  # noqa: SIM118
                keys_b[k] = sf

    only_a = set(keys_a) - set(keys_b)
    only_b = set(keys_b) - set(keys_a)
    common = set(keys_a) & set(keys_b)
    if only_a or only_b:
        print(f"  keys only in A: {sorted(only_a) or '(none)'}")
        print(f"  keys only in B: {sorted(only_b) or '(none)'}")
        print(
            f"  pass-through: {len(only_a) + len(only_b)} keys from their source model"
        )

    # Group by layer (common keys get SLERP'd; unique keys pass through)
    groups: dict[str, list[str]] = {}
    all_keys = sorted(common | only_a | only_b)
    for k in all_keys:
        g = _layer_group(k)
        groups.setdefault(g, []).append(k)

    weight_map = {}
    group_names = sorted(groups.keys())
    slerp_count = 0

    for gi, gname in enumerate(group_names):
        keys = groups[gname]
        shard_name = f"model-{gi + 1:05d}-of-{len(group_names):05d}.safetensors"
        tensors = {}

        for key in keys:
            if key in only_a:
                with safe_open(keys_a[key], framework="pt") as fa:
                    tensors[key] = fa.get_tensor(key)
                continue
            if key in only_b:
                with safe_open(keys_b[key], framework="pt") as fb:
                    tensors[key] = fb.get_tensor(key)
                continue

            with safe_open(keys_a[key], framework="pt") as fa:
                wa = fa.get_tensor(key)
            with safe_open(keys_b[key], framework="pt") as fb:
                wb = fb.get_tensor(key)

            layer = _layer_num(key)
            if layer is not None:
                comp = _component_type(key)
                t = t_schedules[comp][layer]
                tensors[key] = slerp(wa, wb, t)
                slerp_count += 1
            else:
                mid = t_schedules["default"][num_layers // 2]
                if wa.shape == wb.shape:
                    tensors[key] = slerp(wa, wb, mid)
                    slerp_count += 1
                else:
                    tensors[key] = wa

            del wa, wb

        save_file(tensors, out_dir / shard_name)
        del tensors
        print(f"  [{gi + 1}/{len(group_names)}] {shard_name} ({gname})")
        weight_map.update({k: shard_name for k in keys})

    # Write shard index
    index = {
        "metadata": {
            "total_size": sum(
                f.stat().st_size for f in out_dir.glob("model-*.safetensors")
            )
        },
        "weight_map": weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))

    # Copy config + tokenizer from model A (instruct = the base)
    for src_dir in (dir_a, dir_b):
        for f in src_dir.iterdir():
            if f.suffix == ".safetensors" or f.name == "model.safetensors.index.json":
                continue
            if f.name.startswith("adapter") or f.name.startswith("trainer"):
                continue
            if not f.is_file():
                continue
            dest = out_dir / f.name
            if f.name == "config.json":
                conf = json.loads(f.read_text())
                conf["architectures"] = ["Gemma4ForConditionalGeneration"]
                if only_b:
                    conf["tie_word_embeddings"] = False
                dest.write_text(json.dumps(conf, indent=2))
            elif not dest.exists():
                shutil.copy2(f, dest)

    nonfinite = getattr(slerp, "nonfinite", 0)
    print(f"SLERP merged {slerp_count} tensors -> {out_dir}")
    print(f"  non-finite elements repaired by lerp-fallback guard: {nonfinite}")


def main() -> None:
    ap = argparse.ArgumentParser(description="SLERP merge two HF models")
    ap.add_argument("--model-a", required=True, help="model A (instruct/base)")
    ap.add_argument("--model-b", required=True, help="model B (fine-tuned)")
    ap.add_argument("--output", required=True, help="output dir")
    ap.add_argument(
        "--schedule",
        choices=list(SCHEDULES.keys()),
        default="variant-g",
        help="t schedule preset",
    )
    ap.add_argument(
        "--t", type=float, default=None, help="uniform t value (overrides --schedule)"
    )
    ap.add_argument(
        "--num-layers", type=int, default=48, help="number of transformer layers"
    )
    args = ap.parse_args()

    if args.t is not None:
        schedule = {
            "self_attn": [args.t],
            "mlp": [args.t],
            "default": [args.t],
        }
        print(f"SLERP merge with uniform t={args.t}")
    else:
        schedule = SCHEDULES[args.schedule]
        print(f"SLERP merge with schedule '{args.schedule}'")

    merge(args.model_a, args.model_b, Path(args.output), schedule, args.num_layers)


if __name__ == "__main__":
    main()
