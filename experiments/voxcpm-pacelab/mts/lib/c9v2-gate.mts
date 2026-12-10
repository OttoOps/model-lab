/**
 * c9v2-gate.mts - Pure functions for c9v2 gate scoring.
 * No fs, no child_process, no side effects.
 *
 * Implements the statistical criteria for the c9v2 validation gate:
 *   computeNoiseBand:      take-noise band from alpha=0 replicates
 *   computePairedDeltas:   per-take rate deltas (probe vs alpha=0)
 *   computeExpectedWords:  lower-median of aligned word counts
 */

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/**
 * Fixed seeds for micro-renders. TAKE_SEEDS[0..K-1] are the K primary seeds;
 * TAKE_SEEDS[K] is the backup seed when fewer than MIN_VALID_SEEDS takes pass
 * the coverage check.
 */
export const TAKE_SEEDS: readonly number[] = [1234, 7, 42, 99, 2024, 7777];

// ---------------------------------------------------------------------------
// computeNoiseBand
// ---------------------------------------------------------------------------

/**
 * Compute the take-noise band from alpha=0 replicate articWpm rates.
 *
 * Formula: max(3.0, 2 * sd0 / sqrt(K))
 * where sd0 = sample standard deviation (n-1 denominator).
 *
 * The 3.0 wpm floor ensures the band is never trivially tight.
 */
export function computeNoiseBand(rates: number[]): number {
  const K = rates.length;
  const mean = rates.reduce((a, b) => a + b, 0) / K;
  const sumSq = rates.reduce((acc, r) => acc + (r - mean) ** 2, 0);
  const sd0 = K > 1 ? Math.sqrt(sumSq / (K - 1)) : 0;
  return Math.max(3.0, 2 * sd0 / Math.sqrt(K));
}

// ---------------------------------------------------------------------------
// computePairedDeltas
// ---------------------------------------------------------------------------

/**
 * Compute per-take rate deltas: probeRates[i] - alpha0Rates[i].
 * Indices must be aligned (same take-index order).
 */
export function computePairedDeltas(alpha0Rates: number[], probeRates: number[]): number[] {
  return alpha0Rates.map((r, i) => probeRates[i] - r);
}

// ---------------------------------------------------------------------------
// computeExpectedWords
// ---------------------------------------------------------------------------

/**
 * Lower-median of aligned word counts from alpha=0 takes.
 * For K=5: sorted[2]; for K=4: sorted[1]  (floor((K-1)/2)).
 *
 * Using the lower median (not arithmetic mean) keeps the result an integer and
 * is robust against a minority of misaligned takes pulling the value away from
 * the true word count.
 */
export function computeExpectedWords(alignedCounts: number[]): number {
  const sorted = [...alignedCounts].sort((a, b) => a - b);
  return sorted[Math.floor((sorted.length - 1) / 2)];
}
