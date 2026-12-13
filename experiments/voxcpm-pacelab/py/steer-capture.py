"""steer-capture.py - activation capture driver for candidate c9 probe.

Stdlib-only argparse + validation phase (--print-plan) works on stock python3;
torch/voxcpm/soundfile are imported only inside run_capture.

Modes:
  --model <dir>   merged finetuned model (self-contained, preferred)
  --lora <ckpt>   finetuned adapter over base snapshot

Hook: ONE forward hook on model.tts_model.fsq_layer.
  fsq_layer is NOT torch.compiled (voxcpm2.py optimize():274-295 compiles only
  forward_step, feat_encoder, feat_decoder.estimator), so the hook is safe.

  Dispatch:
    output.dim() == 2 -> fast_acc (per-step 2-D lm_hidden, voxcpm2.py:1098)
    output.dim() == 3 -> slow_acc at audio_positions (prefill, voxcpm2.py:1047)

Direction: normalize(mean_slow - mean_fast), points slow-ward by convention.
Save to <out>.npz + <out>.meta.json via steer_probe.save_direction.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    from steer_probe import MeanAccumulator

    Hook = Callable[[torch.nn.Module, tuple[Any, ...], torch.Tensor], None]

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))

DEFAULT_PAIRS = "data/narrator-ft/train.jsonl"
DEFAULT_OUT_DIR = "/srv/src/tts-pacelab/c9/probe/"
DEFAULT_PACE_REF = "assets/voice/narrator-pace-ref.wav"
_CFG_PACE_REF = 1.5
_CFG_FAST_ONLY = 2.0


# ---------------------------------------------------------------------------
# make_capture_hook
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
                         Computed by the driver from the prompt layout;
                         passed as a keyword argument so callers are explicit.

    Returns:
        (hook_fn, fast_acc, slow_acc)
        hook_fn:   callable for register_forward_hook
        fast_acc:  MeanAccumulator collecting 2-D (fast) frames
        slow_acc:  MeanAccumulator collecting 3-D (slow) frames at audio positions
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
            # Per-step generation: [B, H] - accumulate all batch rows
            fast_acc.add(output.detach().cpu().float().numpy())
        else:
            # Prefill: [B, T, H] - extract only audio_positions from batch[0]
            for pos in audio_positions:
                frame = output[0, pos, :].detach().cpu().float().numpy()
                slow_acc.add(frame[None, :])

    return hook_fn, fast_acc, slow_acc


# ---------------------------------------------------------------------------
# run_capture  (GPU required - never called in tests)
# ---------------------------------------------------------------------------


def run_capture(args: argparse.Namespace, pairs: list[dict[str, Any]]) -> None:
    """Load model, run slow + fast captures, save probe direction.

    GPU required. Imports torch/voxcpm/soundfile inside this function so
    the module loads on stock python3 (argparse + --print-plan are GPU-free).

    Per pair:
      SLOW: generate(text=<3-word tail>, prompt_wav_path=audio, prompt_text=text,
                     max_len=3, min_len=1, retry_badcase=False)
            -> hook captures the ONE 3-D prefill call at audio positions only.
            Asserts captured frames == prompt_audio_patch_count; aborts on mismatch.

      FAST: generate(text=text, **fast_flags)
            -> hook captures every 2-D per-step call.

    Saves direction to args.out.npz + args.out.meta.json.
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

    # ---- Load model exactly as voxcpm-batch.py does for the mode ----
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

        # Compute audio positions for the SLOW pass (continuation-only layout):
        #   combined_text = prompt_text + target_text = text + tail
        #   text_mask  = ones(text_len)  | zeros(n_audio)
        #   audio_mask = zeros(text_len) | ones(n_audio)
        # So audio positions are range(text_len, text_len + n_audio).
        combined_text = text + tail
        text_len = len(tm.text_tokenizer(combined_text)) + 1  # +1 for audio_start_token
        n_audio = int(tm._encode_wav(audio_path, padding_mode="left").size(0))
        audio_positions = list(range(text_len, text_len + n_audio))

        # ---- SLOW pass ----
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

        # ---- FAST pass ----
        fast_hook_fn, pair_fast_acc, _discard_slow = make_capture_hook(
            audio_positions=[],  # 3-D calls discarded in FAST pass
        )
        handle = tm.fsq_layer.register_forward_hook(fast_hook_fn)
        with torch.no_grad():
            model.generate(text=text, **fast_flags)
        handle.remove()

        # Merge into global accumulators
        _acc_merge(global_slow_acc, pair_slow_acc)
        _acc_merge(global_fast_acc, pair_fast_acc)

        print(
            f"[{idx + 1}/{len(pairs)}] {label}: "
            f"slow_frames={pair_slow_acc.count}  fast_frames={pair_fast_acc.count}",
            flush=True,
        )

    # ---- Save direction ----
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
# Helpers
# ---------------------------------------------------------------------------


def _acc_merge(dest: MeanAccumulator, src: MeanAccumulator) -> None:
    """Merge src MeanAccumulator into dest in-place (accesses internals)."""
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
    # Default: production-matching (pace-ref + cfg 1.5)
    pace_ref = getattr(args, "fast_pace_ref", None) or DEFAULT_PACE_REF
    # Resolve relative to repo root when not absolute
    if not os.path.isabs(pace_ref):
        pace_ref = os.path.join(_REPO_ROOT, pace_ref)
    return {"cfg_value": _CFG_PACE_REF, "reference_wav_path": pace_ref}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Extract slow/fast mean-difference direction from fsq_layer activations."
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
        help=f"output base path (no extension); writes <BASE>.npz + <BASE>.meta.json "
        f"(default: {os.path.join(DEFAULT_OUT_DIR, 'direction')})",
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

    ap.add_argument(
        "--print-plan",
        action="store_true",
        help="print capture plan as JSON and exit (no GPU, no model load)",
    )

    args = ap.parse_args()

    # ---- Validate: exactly one of --model / --lora ----
    if not args.model and not args.lora:
        ap.error("one of --model DIR or --lora CKPT is required")

    # ---- Validate --limit ----
    if args.limit is not None and args.limit < 1:
        ap.error(f"--limit must be >= 1, got {args.limit}")

    # ---- Validate --pairs file exists ----
    if not os.path.exists(args.pairs):
        print(
            f"error: --pairs file not found: {args.pairs}",
            file=sys.stderr,
        )
        sys.exit(1)

    # ---- Load pairs ----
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

    # ---- Print plan and exit (no torch) ----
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

    # ---- Run capture (GPU) ----
    run_capture(args, pairs)


if __name__ == "__main__":
    main()
