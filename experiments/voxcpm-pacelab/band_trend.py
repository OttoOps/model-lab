"""Spectral band trend meter.

Per wav: STFT, keep loudest 40% of frames per 10s window, compute energy
fractions in 0-1k / 1-4k / 4-8k bands per window, then per-render linear
trend (per minute) across windows. Only complete 10s windows count, and the
trend needs at least two. A file with no complete window reports a single
whole-file value instead, and a file shorter than one STFT frame (NFFT
samples) is skipped with a message on stderr.

Usage: band_trend.py <wav-or-dir> [more ...]
"""

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import soundfile as sf

if TYPE_CHECKING:
    import numpy.typing as npt

WIN_S = 10.0
NFFT = 2048
HOP = 512
LOUD_FRAC = 0.4
BANDS = {"b0_1k": (0, 1000), "b1_4k": (1000, 4000), "b4_8k": (4000, 8000)}


def stft_mag(
    x: "npt.NDArray[np.float64]", sr: int
) -> tuple["npt.NDArray[np.float64]", "npt.NDArray[np.float64]"] | None:
    n = (len(x) - NFFT) // HOP + 1
    if n < 1:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(x, NFFT)[::HOP][:n]
    w = np.hanning(NFFT)
    spec = np.abs(np.fft.rfft(frames * w, axis=1)) ** 2
    freqs = np.fft.rfftfreq(NFFT, 1 / sr)
    return spec, freqs


def band_fracs(
    spec: "npt.NDArray[np.float64]", freqs: "npt.NDArray[np.float64]"
) -> dict[str, float]:
    loud = spec.sum(axis=1)
    k = max(1, int(len(loud) * LOUD_FRAC))
    idx = np.argsort(loud)[-k:]
    s = spec[idx]
    tot = s[:, (freqs >= 0) & (freqs < 8000)].sum()
    out = {}
    for name, (lo, hi) in BANDS.items():
        out[name] = (
            float(s[:, (freqs >= lo) & (freqs < hi)].sum() / tot) if tot > 0 else 0.0
        )
    return out


def analyze(path: Path) -> dict[str, Any] | None:
    x, sr = sf.read(path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    win = int(WIN_S * sr)
    windows: list[dict[str, float]] = []
    for i, start in enumerate(range(0, len(x) - win + 1, win)):
        mag = stft_mag(x[start : start + win], sr)
        if mag is None:
            continue
        windows.append({"t0": i * WIN_S, **band_fracs(*mag)})
    if not windows:  # short file: whole-file value
        mag = stft_mag(x, sr)
        if mag is None:
            print(
                f"skipping {path}: {len(x)} samples, shorter than NFFT={NFFT}",
                file=sys.stderr,
            )
            return None
        windows = [{"t0": 0.0, **band_fracs(*mag)}]
    row = {"wav": str(path), "dur_s": round(len(x) / sr, 1), "windows": windows}
    if len(windows) >= 2:
        t = np.array([w["t0"] for w in windows]) / 60.0
        for name in BANDS:
            y = np.array([w[name] for w in windows])
            row[f"{name}_slope_per_min"] = float(np.polyfit(t, y, 1)[0])
    for name in BANDS:
        row[f"{name}_mean"] = float(np.mean([w[name] for w in windows]))
        row[f"{name}_first"] = windows[0][name]
        row[f"{name}_last"] = windows[-1][name]
    return row


paths = []
for a in sys.argv[1:]:
    p = Path(a)
    paths += sorted(p.glob("*.wav")) if p.is_dir() else [p]
rows = [r for r in (analyze(p) for p in paths) if r is not None]
for r in rows:
    slope = r.get("b0_1k_slope_per_min")
    s = f" slope={slope:+.4f}/min" if slope is not None else ""
    print(
        f"{Path(r['wav']).name:50s} dur={r['dur_s']:6.1f}s "
        f"b0_1k mean={r['b0_1k_mean']:.3f} first={r['b0_1k_first']:.3f} "
        f"last={r['b0_1k_last']:.3f}{s}"
    )
with open("band_trend_last.json", "w") as f:
    json.dump(rows, f, indent=2)
