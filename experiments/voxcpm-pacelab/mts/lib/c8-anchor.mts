/**
 * c8-anchor.mts - FFT cross-correlation anchor library.
 *
 * xcorrOffset: locates a clip inside a source buffer via FFT cross-correlation,
 * returns the sample offset and normalized peak (1.0 = exact match).
 *
 * qcOffsets: validates an array of XcorrResult for peak floor and monotone order.
 *
 * stitchTimeline: maps clip-local aligned.json word timestamps into a single
 * source-level timeline using the recovered sample offsets.
 *
 * No fs, no child_process, no side effects.
 */

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface XcorrResult {
  clipId: string;
  /** Sample offset of this clip's start within the long source buffer. */
  offset: number;
  /** Normalized cross-correlation peak in [0, 1]; 1.0 = exact match. */
  peak: number;
}

export interface AlignWord {
  word: string;
  /** Source-level start time in seconds. */
  start: number;
  /** Source-level end time in seconds. */
  end: number;
}

export interface ClipAlign {
  clipId: string;
  /** Clip-local word timestamps from forced alignment. */
  words: Array<{ word: string; start: number; end: number }>;
}

// ---------------------------------------------------------------------------
// Internal FFT (Cooley-Tukey DIT, radix-2)
// ---------------------------------------------------------------------------

function nextPow2(n: number): number {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

/**
 * In-place forward DFT on interleaved (re, im) arrays.
 * Both arrays must have the same power-of-2 length.
 */
function fft(re: Float64Array, im: Float64Array): void {
  const n = re.length;

  // Bit-reversal permutation
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i]; re[i] = re[j]; re[j] = tr;
      const ti = im[i]; im[i] = im[j]; im[j] = ti;
    }
  }

  // Butterfly stages
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wBaseRe = Math.cos(ang);
    const wBaseIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let curRe = 1.0;
      let curIm = 0.0;
      const half = len >> 1;
      for (let k = 0; k < half; k++) {
        const uRe = re[i + k];
        const uIm = im[i + k];
        const vRe = re[i + k + half] * curRe - im[i + k + half] * curIm;
        const vIm = re[i + k + half] * curIm + im[i + k + half] * curRe;
        re[i + k]        = uRe + vRe;
        im[i + k]        = uIm + vIm;
        re[i + k + half] = uRe - vRe;
        im[i + k + half] = uIm - vIm;
        const nr = curRe * wBaseRe - curIm * wBaseIm;
        curIm = curRe * wBaseIm + curIm * wBaseRe;
        curRe = nr;
      }
    }
  }
}

/**
 * In-place inverse DFT via conjugate trick; divides by n.
 */
function ifft(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  // conjugate
  for (let i = 0; i < n; i++) im[i] = -im[i];
  fft(re, im);
  // conjugate and scale
  for (let i = 0; i < n; i++) {
    re[i] /= n;
    im[i] = -im[i] / n;
  }
}

// ---------------------------------------------------------------------------
// xcorrOffset
// ---------------------------------------------------------------------------

/**
 * FFT cross-correlation: locate `clip` inside `source`.
 *
 * Returns the sample offset at which the normalized cross-correlation peaks,
 * and the normalized peak value (1.0 for an exact extraction).
 *
 * The search range is [0, source.length - clip.length] (linear correlation,
 * no circular wrap-around).
 */
export function xcorrOffset(
  source: Float32Array,
  clip: Float32Array,
): { offset: number; peak: number } {
  const Ls = source.length;
  const Lc = clip.length;
  const N = nextPow2(Ls + Lc - 1);

  // Zero-padded source
  const sRe = new Float64Array(N);
  const sIm = new Float64Array(N);
  for (let i = 0; i < Ls; i++) sRe[i] = source[i];

  // Zero-padded clip
  const cRe = new Float64Array(N);
  const cIm = new Float64Array(N);
  for (let i = 0; i < Lc; i++) cRe[i] = clip[i];

  fft(sRe, sIm);
  fft(cRe, cIm);

  // Pointwise: sRe+j*sIm *= conj(cRe+j*cIm)
  for (let k = 0; k < N; k++) {
    const re = sRe[k] * cRe[k] + sIm[k] * cIm[k];
    const im = sIm[k] * cRe[k] - sRe[k] * cIm[k];
    sRe[k] = re;
    sIm[k] = im;
  }

  ifft(sRe, sIm);

  // Find peak in the valid linear-correlation range [0, Ls-Lc]
  const maxD = Ls - Lc;
  let bestD = 0;
  let bestVal = -Infinity;
  for (let d = 0; d <= maxD; d++) {
    if (sRe[d] > bestVal) {
      bestVal = sRe[d];
      bestD = d;
    }
  }

  // Normalized peak: xcorr / (||source_window|| * ||clip||)
  let normClipSq = 0;
  for (let i = 0; i < Lc; i++) normClipSq += clip[i] * clip[i];
  const normClip = Math.sqrt(normClipSq);

  let normWinSq = 0;
  for (let i = 0; i < Lc; i++) {
    const s = source[bestD + i];
    normWinSq += s * s;
  }
  const normWin = Math.sqrt(normWinSq);

  const peak = bestVal / (normWin * normClip);

  return { offset: bestD, peak };
}

// ---------------------------------------------------------------------------
// qcOffsets
// ---------------------------------------------------------------------------

/**
 * Validate an array of XcorrResult for two QC gates:
 *   1. Every peak must be >= 0.99 (low peak indicates a bad alignment).
 *   2. Offsets must be strictly increasing (clips must appear in source order).
 *
 * Returns { ok: true, errors: [] } on success, or { ok: false, errors: [...] }
 * with a human-readable message per violation.
 */
export function qcOffsets(results: XcorrResult[]): { ok: boolean; errors: string[] } {
  const errors: string[] = [];

  for (const r of results) {
    if (r.peak < 0.99) {
      errors.push(
        `clip ${r.clipId}: peak ${r.peak.toFixed(4)} < 0.99 (alignment failure)`,
      );
    }
  }

  for (let i = 1; i < results.length; i++) {
    if (results[i].offset <= results[i - 1].offset) {
      errors.push(
        `offsets not strictly increasing at index ${i}: ` +
        `${results[i - 1].clipId} offset=${results[i - 1].offset} >= ` +
        `${results[i].clipId} offset=${results[i].offset}`,
      );
    }
  }

  return { ok: errors.length === 0, errors };
}

// ---------------------------------------------------------------------------
// stitchTimeline
// ---------------------------------------------------------------------------

/**
 * Map clip-local forced-alignment timestamps into a single source-level timeline.
 *
 * For each clip, the source-level start/end of each word is:
 *   source_start = clip_local_start + offset_samples / sampleRate
 *   source_end   = clip_local_end   + offset_samples / sampleRate
 *
 * The result is sorted by source-level start time.
 */
export function stitchTimeline(
  clips: ClipAlign[],
  offsets: XcorrResult[],
  sampleRate: number,
): AlignWord[] {
  // Build clipId -> offsetSec map
  const offsetMap = new Map<string, number>();
  for (const r of offsets) {
    offsetMap.set(r.clipId, r.offset / sampleRate);
  }

  const timeline: AlignWord[] = [];

  for (const clip of clips) {
    const offsetSec = offsetMap.get(clip.clipId) ?? 0;
    for (const w of clip.words) {
      timeline.push({
        word: w.word,
        start: w.start + offsetSec,
        end:   w.end   + offsetSec,
      });
    }
  }

  timeline.sort((a, b) => a.start - b.start);

  return timeline;
}
