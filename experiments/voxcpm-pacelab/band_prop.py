"""Proportional-position band trajectory: N equal bins per file regardless of
duration. Tests whether spectral decline scales with fraction-of-file rather
than absolute seconds.

Usage: band_prop.py <wav-or-dir> [...]
"""

import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf

if TYPE_CHECKING:
    import numpy.typing as npt

NBINS = 10
NFFT = 2048
HOP = 512
LOUD_FRAC = 0.4


def bin_frac(x: "npt.NDArray[np.float64]", sr: int) -> float | None:
    n = (len(x) - NFFT) // HOP + 1
    if n < 3:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(x, NFFT)[::HOP][:n]
    w = np.hanning(NFFT)
    spec = np.abs(np.fft.rfft(frames * w, axis=1)) ** 2
    freqs = np.fft.rfftfreq(NFFT, 1 / sr)
    loud = spec.sum(axis=1)
    k = max(1, int(len(loud) * LOUD_FRAC))
    s = spec[np.argsort(loud)[-k:]]
    tot = s[:, freqs < 8000].sum()
    return float(s[:, freqs < 1000].sum() / tot) if tot > 0 else 0.0


def analyze(path: Path) -> list[float]:
    x, sr = sf.read(path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    edges = np.linspace(0, len(x), NBINS + 1, dtype=int)
    vals = [bin_frac(x[a:b], sr) for a, b in zip(edges[:-1], edges[1:], strict=False)]
    return [v for v in vals if v is not None]


groups: dict[str, list[float]] = {}
for a in sys.argv[1:]:
    p = Path(a)
    for wav in sorted(p.glob("*.wav")) if p.is_dir() else [p]:
        groups[wav.name] = analyze(wav)

for name, vals in groups.items():
    t = np.linspace(0.05, 0.95, len(vals))
    slope = np.polyfit(t, vals, 1)[0]  # per full-file-fraction
    print(f"{name:50s} slope/file={slope:+.3f}  " + " ".join(f"{v:.2f}" for v in vals))
