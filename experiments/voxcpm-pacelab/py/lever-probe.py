"""lever-probe.py - WP3 pacing-lever causal gate harness.

Generates ONE seeded take with a named pacing lever at a given dose, runs
forced alignment inline, and writes per-take wpm/articulation-rate JSON to
the lab directory. Output is a measurement-only artifact; it never touches
training/, assets/, WAVs, OGGs, or sprite manifests.

No ffmpeg atempo or any post-hoc audio manipulation. Every reported number
comes from a file on disk produced by this harness.

Usage (all levers, from /srv/src/voxcpm):
  .venv/bin/python /path/to/lever-probe.py \
    --lever stop-bias --dose 3.0 --seed 1234 --text-id mtA \
    --text "Let's begin by looking closely at..." \
    --model /srv/models/voxcpm2-narrator \
    --pace-ref /path/to/assets/voice/narrator-pace-ref.wav

Available levers:
  stop-bias    Add dose to stop_head logit[0] (continue-class bias).
               dose > 0 -> hard to stop -> more patches -> slower.
               Injection: voxcpm2.py:1090 hook on stop_head output.

  min-len      Minimum AR steps before stop fires (pass as int).
               dose > 2 -> stop delayed -> audio longer -> slower.
               Injection: voxcpm2.py:1091 min_len kwarg (already exists).

  cfg          Classifier-free guidance scale for the DiT.
               Sweep values around baseline 1.5 (pace-ref mode).
               Injection: unified_cfm.py:128 cfg_value parameter.

  attn-window  Sliding-window KV mask on base_lm AR steps (dose = window size).
               Limits how far back each step attends in the KV cache.
               Injection: model.py:201 attn_mask inside forward_step.
               Requires --no-compile (torch.compile wraps forward_step).

Lab dir (auto-created):
  /srv/src/tts-pacelab/phase6/<lever>/d<dose>/s<seed>/

Output files per run:
  audio.wav    - generated audio at model native sr (48 kHz)
  result.json  - {lever, dose, seed, text_id, text, wavSec, nWords,
                  wpm, articWpm, pauseTot, pauseShare, alignOk, words}
"""

import argparse
import json
import os
import re
import sys
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypedDict

if TYPE_CHECKING:
    import torch
    from torch.utils.hooks import RemovableHandle

# ---------------------------------------------------------------------------
# Gate texts (pre-registered in WP3 pre-registration.md)
# ---------------------------------------------------------------------------

GATE_TEXTS = {
    "mtA": (
        "Let's begin by looking closely at the route in front. "
        "As we follow this route from start, we are going to reach five key "
        "checkpoints."
    ),
    "mtB": (
        "That is the big picture. "
        "Setup can often seem like a long stack of unrelated forms."
    ),
}

LAB_ROOT = "/srv/src/tts-pacelab/phase6"


class AlignedWord(TypedDict):
    word: str
    start: float
    end: float


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="WP3 pacing lever causal gate harness")
    ap.add_argument(
        "--lever",
        required=True,
        choices=["stop-bias", "min-len", "cfg", "attn-window"],
        help="Which pacing lever to probe",
    )
    ap.add_argument(
        "--dose",
        type=float,
        required=True,
        help="Lever dose value (interpretation is lever-specific)",
    )
    ap.add_argument(
        "--seed",
        type=int,
        required=True,
        help="Torch manual seed for reproducible generation",
    )
    ap.add_argument(
        "--text-id",
        default=None,
        choices=list(GATE_TEXTS.keys()),
        help="Gate text id (mtA or mtB). Sets --text automatically.",
    )
    ap.add_argument(
        "--text", default=None, help="Override text (ignored when --text-id is given)"
    )
    ap.add_argument(
        "--model", required=True, help="Merged finetuned model dir (voxcpm2-narrator)"
    )
    ap.add_argument(
        "--pace-ref",
        default=None,
        help="Reference WAV anchoring speaking pace (cfg 1.5 mode)",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        help="Override output directory (default: auto under LAB_ROOT)",
    )
    ap.add_argument(
        "--no-compile",
        action="store_true",
        help="Disable torch.compile (required for attn-window lever)",
    )
    ap.add_argument(
        "--print-plan",
        action="store_true",
        help="Print resolved config as JSON and exit (no model load)",
    )
    return ap.parse_args()


# ---------------------------------------------------------------------------
# Forced alignment (inline, reuses MMS_FA bundle)
# ---------------------------------------------------------------------------


def _normalize_text(text: str) -> list[str]:
    words = []
    for w in re.sub(r"-|/|&", " ", text.lower()).split():
        part = re.sub(r"[^a-z']", "", w)
        if part:
            words.append(part)
    return words


def forced_align(
    wav_path: str, text: str, device_str: str = "cuda"
) -> list[AlignedWord]:
    """Run MMS forced alignment. Returns list of {word, start, end} dicts."""
    import torch  # noqa: I001  # torch's ImportError first if several are missing
    import torchaudio
    import soundfile as sf
    from torchaudio.pipelines import MMS_FA as bundle

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    words = _normalize_text(text)
    if not words:
        return []

    data, sr = sf.read(wav_path, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    waveform = torch.from_numpy(data).unsqueeze(0).to(device)
    bundle_sr = bundle.sample_rate
    if sr != bundle_sr:
        waveform = torchaudio.functional.resample(waveform, sr, bundle_sr)

    try:
        model = bundle.get_model(with_star=False).to(device)
        tokenizer = bundle.get_tokenizer()
        aligner = bundle.get_aligner()
        with torch.inference_mode():
            emission, _ = model(waveform)
        token_spans = aligner(emission[0], tokenizer(words))
        ratio = waveform.size(1) / emission.size(1) / bundle_sr

        result: list[AlignedWord] = []
        for i, spans in enumerate(token_spans):
            start = spans[0].start * ratio
            end = spans[-1].end * ratio
            result.append(
                {"word": words[i], "start": round(start, 4), "end": round(end, 4)}
            )
        return result
    except Exception as e:
        print(f"[fa] FAILED: {e}", file=sys.stderr)
        return []


# ---------------------------------------------------------------------------
# Articulation rate decomposition (gap-threshold, 150 ms, matches c9-decomp)
# ---------------------------------------------------------------------------

PAUSE_THRESHOLD = 0.15  # 150 ms - frozen, matches c9-decomp.mts


def decompose(
    n_words: int, wav_sec: float, words: list[AlignedWord]
) -> dict[str, float]:
    """Compute wpm, articWpm, pauseTot, pauseShare."""
    if wav_sec <= 0 or n_words == 0:
        return {"wpm": 0.0, "articWpm": 0.0, "pauseTot": 0.0, "pauseShare": 0.0}

    pause_tot = 0.0
    for i in range(len(words) - 1):
        gap = words[i + 1]["start"] - words[i]["end"]
        if gap >= PAUSE_THRESHOLD:
            pause_tot += gap

    speech_time = wav_sec - pause_tot
    if speech_time <= 0:
        speech_time = wav_sec
    artic_wpm = n_words * 60.0 / speech_time
    wpm = n_words * 60.0 / wav_sec
    pause_share = pause_tot / wav_sec

    return {
        "wpm": round(wpm, 4),
        "articWpm": round(artic_wpm, 4),
        "pauseTot": round(pause_tot, 4),
        "pauseShare": round(pause_share, 4),
    }


# ---------------------------------------------------------------------------
# Lever application
# ---------------------------------------------------------------------------


def apply_stop_bias(tts_model: "torch.nn.Module", dose: float) -> "RemovableHandle":
    """Hook on stop_head output: add dose to logit[0] (continue-class bias).

    Injection point: voxcpm2.py:1090
      stop_flag = self.stop_head(self.stop_actn(self.stop_proj(lm_hidden)))
                                                .argmax(dim=-1)[0].cpu().item()
    dose > 0: bias toward class 0 (continue) -> more AR steps -> slower.
    dose < 0: bias toward class 1 (stop)     -> fewer AR steps -> faster.
    """

    def hook(
        module: "torch.nn.Module", inp: tuple["torch.Tensor", ...], out: "torch.Tensor"
    ) -> "torch.Tensor":
        # out: [B, 2] logits
        out = out.clone()
        out[:, 0] = out[:, 0] + dose
        return out

    handle = tts_model.stop_head.register_forward_hook(hook)
    print(f"  [lever] stop-bias hook attached (dose={dose:+.3f})", file=sys.stderr)
    return handle


def apply_attn_window(
    tts_model: "torch.nn.Module", window_size: int, lm_name: str = "base_lm"
) -> list[tuple[int, "torch.nn.Module", Callable[..., Any]]]:
    """Monkey-patch MiniCPMAttention.forward_step to use a sliding window mask.

    Injection point: model.py:201
      attn_mask = (torch.arange(...) <= position_id).view(...)
    -> replaced with: keep only the last window_size positions.

    Only patches lm_name ('base_lm', 'residual_lm', or 'both').
    Requires optimize=False (forward_step is torch.compiled by default).

    Returns a list of (layer_idx, attention_module, original_method) tuples
    for cleanup via restore_attn_window().
    """
    import torch

    def patched_forward_step(
        self: "torch.nn.Module",
        hidden_states: "torch.Tensor",
        position_emb: tuple["torch.Tensor", "torch.Tensor"] | None,
        position_id: "torch.Tensor | int",
        kv_cache: tuple["torch.Tensor", "torch.Tensor"],
    ) -> "torch.Tensor":
        from voxcpm.modules.minicpm4.model import apply_rotary_pos_emb

        bsz = hidden_states.size(0)
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        q = q.view(bsz, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, 1, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, 1, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if position_emb is not None:
            cos, sin = position_emb
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

        key_cache, value_cache = kv_cache
        key_cache[:, :, position_id, :] = k
        value_cache[:, :, position_id, :] = v

        indices = torch.arange(key_cache.size(2), device=key_cache.device)
        # Windowed causal mask: attend only to the last window_size positions
        attn_mask = (
            (indices <= position_id) & (indices > position_id - window_size)
        ).view(1, 1, 1, -1)

        q = q.contiguous()
        kc = key_cache.contiguous()
        vc = value_cache.contiguous()

        attn_out = torch.nn.functional.scaled_dot_product_attention(
            q,
            kc,
            vc,
            attn_mask=attn_mask,
            enable_gqa=True,
        )
        attn_out = attn_out.transpose(1, 2).contiguous()
        attn_out = attn_out.reshape(bsz, self.num_heads * self.head_dim)
        return self.o_proj(attn_out)

    saved: list[tuple[int, torch.nn.Module, Callable[..., Any]]] = []
    targets = []
    if lm_name in ("base_lm", "both"):
        targets.append(tts_model.base_lm)
    if lm_name in ("residual_lm", "both"):
        targets.append(tts_model.residual_lm)

    for lm in targets:
        for i, layer in enumerate(lm.layers):
            attn = layer.self_attn
            saved.append((i, attn, attn.forward_step))
            import types

            attn.forward_step = types.MethodType(patched_forward_step, attn)

    print(
        f"  [lever] attn-window patched {len(saved)} attention layers "
        f"(window={window_size}, lm={lm_name})",
        file=sys.stderr,
    )
    return saved


def restore_attn_window(
    saved: list[tuple[int, "torch.nn.Module", Callable[..., Any]]],
) -> None:
    for _i, attn, orig in saved:
        attn.forward_step = orig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()

    # Resolve text
    if args.text_id:
        text = GATE_TEXTS[args.text_id]
        text_id = args.text_id
    elif args.text:
        text = args.text
        text_id = "custom"
    else:
        sys.exit("lever-probe: provide --text-id (mtA/mtB) or --text")

    n_words = len(_normalize_text(text))

    # Resolve output directory
    dose_tag = f"d{args.dose:g}".replace("-", "m")
    out_dir = args.out_dir or os.path.join(
        LAB_ROOT, args.lever, dose_tag, f"s{args.seed}"
    )

    if args.print_plan:
        plan = {
            "lever": args.lever,
            "dose": args.dose,
            "seed": args.seed,
            "text_id": text_id,
            "text": text,
            "n_words": n_words,
            "model": args.model,
            "pace_ref": args.pace_ref,
            "out_dir": out_dir,
            "no_compile": args.no_compile,
        }
        print(json.dumps(plan, indent=2))
        return

    # Require no-compile for attn-window (forward_step is compiled by default)
    if args.lever == "attn-window" and not args.no_compile:
        sys.exit(
            "lever-probe: --attn-window requires --no-compile "
            "(forward_step is inside torch.compile graph by default)"
        )

    # Heavy imports deferred past argparse (same pattern as voxcpm-batch.py)
    import soundfile as sf
    import torch
    from voxcpm import VoxCPM

    os.makedirs(out_dir, exist_ok=True)
    wav_path = os.path.join(out_dir, "audio.wav")
    result_path = os.path.join(out_dir, "result.json")

    # ---------- load model ----------
    optimize = not args.no_compile
    model = VoxCPM.from_pretrained(
        hf_model_id=args.model, load_denoiser=False, optimize=optimize
    )
    tts_model = model.tts_model

    # ---------- build gen kwargs ----------
    gen = dict(cfg_value=1.5, inference_timesteps=32, min_len=2)
    if args.pace_ref:
        gen["reference_wav_path"] = args.pace_ref

    # ---------- apply lever ----------
    _hook_handle = None
    _attn_saved = None

    if args.lever == "stop-bias":
        _hook_handle = apply_stop_bias(tts_model, args.dose)

    elif args.lever == "min-len":
        gen["min_len"] = max(2, int(args.dose))
        print(f"  [lever] min-len = {gen['min_len']}", file=sys.stderr)

    elif args.lever == "cfg":
        gen["cfg_value"] = args.dose
        print(f"  [lever] cfg_value = {args.dose}", file=sys.stderr)

    elif args.lever == "attn-window":
        _attn_saved = apply_attn_window(tts_model, int(args.dose), lm_name="base_lm")

    # ---------- generate ----------
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    t0 = time.time()
    wav = model.generate(text=text, **gen)
    elapsed = time.time() - t0

    # Remove lever hooks/patches before any further model use
    if _hook_handle is not None:
        _hook_handle.remove()
    if _attn_saved is not None:
        restore_attn_window(_attn_saved)

    sr = tts_model.sample_rate
    wav_sec = len(wav) / sr
    rtf = elapsed / wav_sec
    print(
        f"  [gen] {wav_sec:.2f}s audio, RTF {rtf:.2f}x, sr={sr}",
        file=sys.stderr,
    )

    # Write audio (model native sr, typically 48000)
    sf.write(wav_path, wav, sr)

    # ---------- forced alignment ----------
    print("  [fa] aligning...", file=sys.stderr)
    words = forced_align(wav_path, text)
    align_ok = len(words) == n_words
    if not align_ok:
        print(
            f"  [fa] WARNING: aligned {len(words)}/{n_words} words",
            file=sys.stderr,
        )

    # ---------- decompose ----------
    rates = decompose(n_words, wav_sec, words)

    # ---------- write result ----------
    result = {
        "lever": args.lever,
        "dose": args.dose,
        "seed": args.seed,
        "text_id": text_id,
        "text": text,
        "n_words": n_words,
        "wavSec": round(wav_sec, 4),
        "alignOk": align_ok,
        "alignedWords": len(words),
        "words": words,
        **rates,
    }
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)

    print(
        f"  [result] wpm={rates['wpm']:.1f} articWpm={rates['articWpm']:.1f} "
        f"pauseShare={rates['pauseShare']:.3f}  -> {result_path}",
        file=sys.stderr,
    )
    print(result_path)  # stdout: caller can capture the path


if __name__ == "__main__":
    main()
