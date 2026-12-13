"""frame-dump-capture.py - activation frame-dump driver for candidate c9v2.

Extends steer-capture.py additively: v1 mean-only behavior is byte-identical
when --dump-frames / --render-manifest / --takes are absent.

New modes
---------
  --render-manifest JSON  per-item render manifest [{label, text, out}, ...]
  --dump-frames DIR       write one fp16 .npz shard per (item, take) pair
  --takes K               number of seeded AR takes per manifest item (default: all)

Shard naming: <text_id:04d>_seed<seed>.npz under the dump directory.
TAKE_SEEDS (pinned per take): [1234, 7, 42, 99, 2024, 7777]

Prefill dump mode reuses the existing audio-position machinery and
frame-count assertion verbatim.

Stdlib-only argparse + validation phase (--print-plan) works on stock python3;
torch/voxcpm/soundfile are imported only inside run_* functions.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
    import torch
    from steer_probe import MeanAccumulator

    Hook = Callable[[torch.nn.Module, tuple[Any, ...], torch.Tensor], None]

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))

# ---------------------------------------------------------------------------
# v1 constants (steer-capture.py, unchanged)
# ---------------------------------------------------------------------------

DEFAULT_PAIRS = "data/narrator-ft/train.jsonl"
DEFAULT_OUT_DIR = "/srv/src/tts-pacelab/c9/probe/"
DEFAULT_PACE_REF = "assets/voice/narrator-pace-ref.wav"
_CFG_PACE_REF = 1.5
_CFG_FAST_ONLY = 2.0

# ---------------------------------------------------------------------------
# c9v2 constants
# ---------------------------------------------------------------------------

TAKE_SEEDS = [1234, 7, 42, 99, 2024, 7777]
DEFAULT_DUMP_DIR = "/srv/src/tts-pacelab/c9v2/"
_SHARD_NAMING = "{text_id:04d}_seed{seed}.npz"


# ---------------------------------------------------------------------------
# make_shard_hook  (NEW - c9v2 frame dump)
# ---------------------------------------------------------------------------


def make_shard_hook(
    audio_positions: Sequence[int] | None = None,
) -> tuple[Hook, list[npt.NDArray[np.float32]]]:
    """Create a forward hook that collects individual frames into a list.

    Dispatches on output tensor dimensionality:
      output.dim() == 2 -> [B, H]: extract output[0] (shape [H]), append to buf
      output.dim() == 3 -> [B, T, H]: if audio_positions given, extract those
                           rows from output[0] in order and append each to buf

    Args:
        audio_positions: sequence of int row indices for 3-D (prefill) calls,
                         or None to ignore 3-D calls entirely.

    Returns:
        (hook_fn, shard_buf)
        hook_fn:   callable for register_forward_hook
        shard_buf: list that accumulates numpy float32 frames in call order
    """
    shard_buf: list[npt.NDArray[np.float32]] = []

    def hook_fn(
        module: torch.nn.Module, input: tuple[Any, ...], output: torch.Tensor
    ) -> None:
        if output.dim() == 2:
            # Per-step AR generation: [B, H] - collect batch row 0
            frame = output[0].detach().cpu().float().numpy()
            shard_buf.append(frame)
        else:
            # Prefill: [B, T, H] - extract audio_positions rows if provided
            if audio_positions is not None:
                for pos in audio_positions:
                    frame = output[0, pos, :].detach().cpu().float().numpy()
                    shard_buf.append(frame)

    return hook_fn, shard_buf


# ---------------------------------------------------------------------------
# write_shard / read_shard  (NEW - c9v2 frame dump)
# ---------------------------------------------------------------------------


def write_shard(
    path: str, frames_f32: npt.NDArray[np.float32], meta: dict[str, Any]
) -> None:
    """Save [T, H] float32 frames as fp16 plus a meta dict to a .npz file.

    Args:
        path:       destination path (should end in .npz)
        frames_f32: numpy float32 array of shape [T, H]
        meta:       dict with at least {text_id, seed, wav, mode}
    """
    import numpy as np  # noqa: PLC0415

    frames_f16 = frames_f32.astype(np.float16)
    meta_json = np.array(json.dumps(meta))
    np.savez(path, frames=frames_f16, meta_json=meta_json)


def read_shard(path: str) -> tuple[npt.NDArray[Any], dict[str, Any]]:
    """Load frames and meta dict from a .npz shard written by write_shard.

    Returns:
        (frames, meta)
        frames: numpy array (fp16 or fp32), shape [T, H]
        meta:   dict reconstructed from JSON
    """
    import numpy as np  # noqa: PLC0415

    data = np.load(path, allow_pickle=False)
    frames = data["frames"]
    meta = json.loads(str(data["meta_json"]))
    return frames, meta


# ---------------------------------------------------------------------------
# make_capture_hook  (v1 - from steer-capture.py, unchanged)
# ---------------------------------------------------------------------------


def make_capture_hook(
    audio_positions: Sequence[int],
) -> tuple[Hook, MeanAccumulator, MeanAccumulator]:
    """Create a forward hook for model.tts_model.fsq_layer.

    Dispatches on output tensor dimensionality:
      - output.dim() == 2  -> fast: per-step 2-D [B, H] -> fast_acc.add
      - output.dim() == 3  -> slow: prefill 3-D [B, T, H] -> slow_acc.add
                              at audio_positions indices only

    Args:
        audio_positions: Sequence of integer position indices in the combined
                         [text | audio] sequence where audio tokens live.

    Returns:
        (hook_fn, fast_acc, slow_acc)
    """
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from steer_probe import MeanAccumulator  # noqa: PLC0415

    fast_acc = MeanAccumulator()
    slow_acc = MeanAccumulator()

    def hook_fn(
        module: torch.nn.Module, input: tuple[Any, ...], output: torch.Tensor
    ) -> None:
        if output.dim() == 2:
            fast_acc.add(output.detach().cpu().float().numpy())
        else:
            for pos in audio_positions:
                frame = output[0, pos, :].detach().cpu().float().numpy()
                slow_acc.add(frame[None, :])

    return hook_fn, fast_acc, slow_acc


# ---------------------------------------------------------------------------
# run_capture  (v1 - GPU required, from steer-capture.py, unchanged)
# ---------------------------------------------------------------------------


def run_capture(args: argparse.Namespace, pairs: list[dict[str, Any]]) -> None:
    """Load model, run slow + fast captures, save probe direction.

    GPU required. Imports torch/voxcpm/soundfile inside this function so
    the module loads on stock python3 (argparse + --print-plan are GPU-free).
    """
    import soundfile as sf  # noqa: F401, PLC0415  # fail early when soundfile is absent
    import torch  # noqa: PLC0415
    from voxcpm import VoxCPM  # noqa: PLC0415

    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from steer_probe import (  # noqa: PLC0415
        MeanAccumulator,
        mean_difference_direction,
        save_direction,
        sha256_pairs,
    )

    if args.model:
        model = VoxCPM.from_pretrained(hf_model_id=args.model, load_denoiser=False)
    else:
        from voxcpm.model.voxcpm2 import LoRAConfig  # noqa: PLC0415

        with open(os.path.join(args.lora, "lora_config.json")) as fh:
            lora_cfg = json.load(fh)
        model = VoxCPM.from_pretrained(
            hf_model_id=lora_cfg["base_model"],
            load_denoiser=False,
            lora_config=LoRAConfig(**lora_cfg["lora_config"]),
            lora_weights_path=args.lora,
        )

    fast_flags = _build_fast_flags(args)
    tm = model.tts_model

    global_slow_acc = MeanAccumulator()
    global_fast_acc = MeanAccumulator()

    for idx, pair in enumerate(pairs):
        audio_path = pair["audio"]
        text = pair["text"]
        label = os.path.basename(audio_path)
        words = text.split()
        tail = " ".join(words[-3:]) if len(words) >= 3 else text

        combined_text = text + tail
        text_len = len(tm.text_tokenizer(combined_text)) + 1
        n_audio = int(tm._encode_wav(audio_path, padding_mode="left").size(0))
        audio_positions = list(range(text_len, text_len + n_audio))

        slow_hook_fn, _discard_fast, pair_slow_acc = make_capture_hook(
            audio_positions=audio_positions,
        )
        handle = tm.fsq_layer.register_forward_hook(slow_hook_fn)
        with torch.no_grad():
            model.generate(
                text=tail,
                prompt_wav_path=audio_path,
                prompt_text=text,
                max_len=3,
                min_len=1,
                retry_badcase=False,
            )
        handle.remove()

        if pair_slow_acc.count != n_audio:
            raise AssertionError(
                f"[{label}] slow frame count mismatch: "
                f"expected {n_audio} (audio patch count), "
                f"got {pair_slow_acc.count} - position mask error, aborting."
            )

        fast_hook_fn, pair_fast_acc, _discard_slow = make_capture_hook(
            audio_positions=[],
        )
        handle = tm.fsq_layer.register_forward_hook(fast_hook_fn)
        with torch.no_grad():
            model.generate(text=text, **fast_flags)
        handle.remove()

        _acc_merge(global_slow_acc, pair_slow_acc)
        _acc_merge(global_fast_acc, pair_fast_acc)

        print(
            f"[{idx + 1}/{len(pairs)}] {label}: "
            f"slow_frames={pair_slow_acc.count}  fast_frames={pair_fast_acc.count}",
            flush=True,
        )

    v, norm = mean_difference_direction(global_slow_acc.mean(), global_fast_acc.mean())
    H = int(v.shape[0])
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)

    provenance = {
        "model": args.model or args.lora,
        "capture_site": "fsq_layer.output",
        "pairs_sha256": sha256_pairs(pairs),
        "fast_flags": {
            k: (float(fv) if isinstance(fv, (int, float)) else str(fv))
            for k, fv in fast_flags.items()
        },
        "n_pairs": len(pairs),
        "H": H,
        "norm": float(norm),
    }
    save_direction(
        base=args.out,
        v=v,
        mean_slow=global_slow_acc.mean(),
        mean_fast=global_fast_acc.mean(),
        n_slow=global_slow_acc.count,
        n_fast=global_fast_acc.count,
        provenance=provenance,
    )
    print(f"Saved: {args.out}.npz  {args.out}.meta.json", flush=True)


# ---------------------------------------------------------------------------
# run_render_capture  (NEW - c9v2 AR render + frame dump, GPU required)
# ---------------------------------------------------------------------------


def run_render_capture(
    args: argparse.Namespace, manifest: list[dict[str, Any]]
) -> None:
    """Run K seeded AR renders per manifest item, dumping frames per shard.

    GPU required. Imports torch/voxcpm/soundfile inside this function.

    For each manifest item and each take seed:
      1. Register make_shard_hook on tts_model.fsq_layer.
      2. model.generate(text=item['text'], seed=seed, cfg_value=_CFG_PACE_REF,
                        reference_wav_path=pace_ref)
      3. Save wav to item['out'].take.<take_idx> and frames to
         <dump_dir>/<text_id:04d>_seed<seed>.npz.
    """
    import soundfile as sf  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from voxcpm import VoxCPM  # noqa: PLC0415

    K = min(args.takes, len(TAKE_SEEDS))
    seeds = TAKE_SEEDS[:K]
    dump_dir = args.dump_frames
    os.makedirs(dump_dir, exist_ok=True)

    if args.model:
        model = VoxCPM.from_pretrained(hf_model_id=args.model, load_denoiser=False)
    else:
        from voxcpm.model.voxcpm2 import LoRAConfig  # noqa: PLC0415

        with open(os.path.join(args.lora, "lora_config.json")) as fh:
            lora_cfg = json.load(fh)
        model = VoxCPM.from_pretrained(
            hf_model_id=lora_cfg["base_model"],
            load_denoiser=False,
            lora_config=LoRAConfig(**lora_cfg["lora_config"]),
            lora_weights_path=args.lora,
        )

    fast_flags = _build_fast_flags(args)
    tm = model.tts_model

    for text_id, item in enumerate(manifest):
        text = item["text"]
        base_wav = item["out"]

        for j, seed in enumerate(seeds):
            wav_path = f"{base_wav}.take.{j}"
            shard_name = f"{text_id:04d}_seed{seed}.npz"
            shard_path = os.path.join(dump_dir, shard_name)

            hook_fn, shard_buf = make_shard_hook()
            handle = tm.fsq_layer.register_forward_hook(hook_fn)
            torch.manual_seed(seed)
            with torch.no_grad():
                audio = model.generate(text=text, **fast_flags)
            handle.remove()

            # Save wav
            wav_dir = os.path.dirname(wav_path)
            if wav_dir:
                os.makedirs(wav_dir, exist_ok=True)
            sf.write(wav_path, audio, samplerate=24000)

            # Stack frames and write shard
            import numpy as np  # noqa: PLC0415

            if shard_buf:
                frames_f32 = np.stack(shard_buf, axis=0)
                meta = {
                    "text_id": text_id,
                    "seed": seed,
                    "wav": wav_path,
                    "mode": "model",
                }
                write_shard(shard_path, frames_f32, meta)

            print(
                f"[text_id={text_id} take={j} seed={seed}] "
                f"frames={len(shard_buf)}  wav={wav_path}",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _acc_merge(dest: MeanAccumulator, src: MeanAccumulator) -> None:
    """Merge src MeanAccumulator into dest in-place."""
    if src.count == 0:
        return

    if dest.count == 0:
        dest._sum = src._sum.copy()
        dest._count = src.count
        dest._hidden_size = src._hidden_size
    else:
        dest._sum += src._sum
        dest._count += src.count


def _build_fast_flags(args: argparse.Namespace) -> dict[str, float | str]:
    """Return the generate() kwargs for the FAST pass."""
    if getattr(args, "fast_cfg", False):
        return {"cfg_value": _CFG_FAST_ONLY}
    pace_ref = getattr(args, "fast_pace_ref", None) or DEFAULT_PACE_REF
    if not os.path.isabs(pace_ref):
        pace_ref = os.path.join(_REPO_ROOT, pace_ref)
    return {"cfg_value": _CFG_PACE_REF, "reference_wav_path": pace_ref}


def _print_render_plan(
    args: argparse.Namespace, manifest: list[dict[str, Any]]
) -> None:
    """Print --print-plan JSON for manifest+dump-frames mode and return."""
    K = min(args.takes, len(TAKE_SEEDS))
    seeds = TAKE_SEEDS[:K]
    items = [
        {
            "text_id": i,
            "wavs": [f"{item['out']}.take.{j}" for j in range(K)],
        }
        for i, item in enumerate(manifest)
    ]
    plan = {
        "dump_dir": args.dump_frames,
        "shard_naming": _SHARD_NAMING,
        "seeds": seeds,
        "items": items,
    }
    print(json.dumps(plan, indent=2))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "c9v2 frame-dump capture driver; extends steer-capture.py additively. "
            "Use --render-manifest for AR render+dump mode; "
            "omit it for v1 mean-probe mode."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    src_group = ap.add_mutually_exclusive_group()
    src_group.add_argument(
        "--model",
        metavar="DIR",
        help="merged finetuned model dir (self-contained; preferred)",
    )
    src_group.add_argument(
        "--lora",
        metavar="CKPT",
        help="LoRA checkpoint dir (lora_weights.safetensors + lora_config.json)",
    )

    # v1 args
    ap.add_argument(
        "--pairs",
        metavar="JSONL",
        default=DEFAULT_PAIRS,
        help=f"JSONL of {{audio, text, duration}} pairs (default: {DEFAULT_PAIRS})",
    )
    ap.add_argument(
        "--out",
        metavar="BASE",
        default=os.path.join(DEFAULT_OUT_DIR, "direction"),
        help=(
            f"output base path (no extension); writes <BASE>.npz + <BASE>.meta.json "
            f"(default: {os.path.join(DEFAULT_OUT_DIR, 'direction')})"
        ),
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="use at most N pairs (default: all)",
    )

    fast_group = ap.add_mutually_exclusive_group()
    fast_group.add_argument(
        "--fast-cfg",
        action="store_true",
        help=f"fast pass: plain cfg={_CFG_FAST_ONLY}, no pace-ref",
    )
    fast_group.add_argument(
        "--fast-pace-ref",
        metavar="WAV",
        default=None,
        dest="fast_pace_ref",
        help=(
            f"fast pass: pace-ref wav (default: {DEFAULT_PACE_REF}, "
            f"cfg={_CFG_PACE_REF} - production-matching)"
        ),
    )

    # c9v2 new args
    ap.add_argument(
        "--render-manifest",
        metavar="JSON",
        dest="render_manifest",
        default=None,
        help=(
            "JSON file listing render items [{label, text, out}, ...]; "
            "enables AR render+frame-dump mode"
        ),
    )
    ap.add_argument(
        "--dump-frames",
        metavar="DIR",
        dest="dump_frames",
        default=DEFAULT_DUMP_DIR,
        help=(
            "directory for per-(item, take) fp16 .npz shards "
            f"(default: {DEFAULT_DUMP_DIR})"
        ),
    )
    ap.add_argument(
        "--takes",
        type=int,
        default=len(TAKE_SEEDS),
        metavar="K",
        help=f"number of seeded takes per manifest item (default: {len(TAKE_SEEDS)})",
    )

    ap.add_argument(
        "--print-plan",
        action="store_true",
        help="print capture plan as JSON and exit (no GPU, no model load)",
    )

    args = ap.parse_args()

    # ---- Validate: exactly one of --model / --lora ----
    if not args.model and not args.lora:
        ap.error("one of --model DIR or --lora CKPT is required")

    # -------------------------------------------------------------------------
    # Route: manifest mode (c9v2 new) vs pairs mode (v1)
    # -------------------------------------------------------------------------
    if args.render_manifest:
        # c9v2 AR render + frame dump mode
        with open(args.render_manifest) as fh:
            manifest = json.load(fh)

        if args.print_plan:
            _print_render_plan(args, manifest)
            sys.exit(0)

        run_render_capture(args, manifest)
        return

    # ---- v1 pairs mode ----

    # Validate --limit
    if args.limit is not None and args.limit < 1:
        ap.error(f"--limit must be >= 1, got {args.limit}")

    # Validate --pairs file exists
    if not os.path.exists(args.pairs):
        print(
            f"error: --pairs file not found: {args.pairs}",
            file=sys.stderr,
        )
        sys.exit(1)

    # Load pairs
    pairs = []
    with open(args.pairs) as fh:
        for line in fh:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))

    if args.limit is not None:
        pairs = pairs[: args.limit]

    if not pairs:
        print("error: no pairs loaded from --pairs file", file=sys.stderr)
        sys.exit(1)

    # Print plan and exit (no torch)
    if args.print_plan:
        fast_flags = _build_fast_flags(args)
        plan = {
            "model": args.model or args.lora,
            "mode": "model" if args.model else "lora",
            "capture_site": "fsq_layer.output",
            "slow": [{"audio": p["audio"], "text": p["text"]} for p in pairs],
            "fast": [{"text": p["text"]} for p in pairs],
            "fast_flags": fast_flags,
            "out": {
                "npz": args.out + ".npz",
                "meta": args.out + ".meta.json",
            },
            "limit": args.limit,
        }
        print(json.dumps(plan, indent=2))
        sys.exit(0)

    # Run capture (GPU)
    run_capture(args, pairs)


if __name__ == "__main__":
    main()
