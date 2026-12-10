/**
 * c4-score.mts - Assembled-cell mechanism scorer for candidate c4.
 *
 * Reuses decomposeRender/judgeMechanism/floorCv from c9-decomp verbatim.
 * Adds three tables per cell:
 *   - assembled-scene decomposition + gate projection
 *   - per-segment dose-response (wpm, artic vs wordCount)
 *   - seam audit (FA gap per seam vs the narrator boundary-pause range)
 *
 * scoreAssembledCell: wraps judgeMechanism, adds segment-degenerate propagation
 *   and inBand flag on the assembled wpm.
 * doseResponseSlope: OLS linear regression for the dose-response curve.
 * projectGateRate: thin delegator to groupRate from check-pacing.mjs.
 * wordCoverage: re-export from c9-decomp.mjs unchanged.
 */

import { wordCoverage, judgeMechanism } from './c9-decomp.mjs';
import { groupRate, inBand, type Layout } from '../check-pacing.mjs';

export { wordCoverage };

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface C4Baseline {
  articWpm: number;
  pauseShare: number;
  coverage: { ok: boolean };
}

export interface C4AssembledCell {
  articWpm: number;
  pauseShare: number;
  coverage: { ok: boolean };
  wpm: number;
  segmentResults: Array<{ coverage: { ok: boolean } }>;
}

export interface C4ScoreResult {
  verdict: 'MECHANISM' | 'PAUSE_ONLY' | 'NO_EFFECT' | 'DEGENERATE';
  inBand: boolean;
  articulationMoved: boolean;
  pauseHeld: boolean;
  coverageOk: boolean;
  anySegmentDegenerate: boolean;
}

// Back-compat aliases
export type BaselineCell = C4Baseline;
export type AssembledCell = C4AssembledCell;
export type CellScoreResult = C4ScoreResult;

// ---------------------------------------------------------------------------
// scoreAssembledCell
// ---------------------------------------------------------------------------

/**
 * Score an assembled cell against a scene-scale baseline.
 *
 * anySegmentDegenerate: any per-segment coverage failure (FA word count mismatch).
 * inBand: assembled wpm in [127.6, 156.0].
 * Verdict: DEGENERATE when anySegmentDegenerate || !coverageOk; otherwise
 *   delegates to judgeMechanism (MECHANISM / PAUSE_ONLY / NO_EFFECT).
 */
export function scoreAssembledCell(
  baseline: C4Baseline,
  assembled: C4AssembledCell,
  opts: { minArticDrop?: number } = {},
): C4ScoreResult {
  const anySegmentDegenerate = assembled.segmentResults.some(s => !s.coverage.ok);
  const { articulationMoved, pauseHeld, coverageOk, verdict: baseVerdict } =
    judgeMechanism(baseline, assembled, opts);

  const verdict: C4ScoreResult['verdict'] =
    (anySegmentDegenerate || !coverageOk) ? 'DEGENERATE' : baseVerdict;

  return {
    verdict,
    inBand: inBand(assembled.wpm),
    articulationMoved,
    pauseHeld,
    coverageOk,
    anySegmentDegenerate,
  };
}

// ---------------------------------------------------------------------------
// doseResponseSlope
// ---------------------------------------------------------------------------

/**
 * OLS linear regression slope for dose-response data.
 *
 * Returns dy/dx (wpm per unit x, e.g. wpm per LoRA scale unit).
 * Negative slope => increasing x slows the model.
 */
export function doseResponseSlope(points: Array<{ x: number; wpm: number }>): number {
  const n = points.length;
  const sumX = points.reduce((a, p) => a + p.x, 0);
  const sumY = points.reduce((a, p) => a + p.wpm, 0);
  const sumXY = points.reduce((a, p) => a + p.x * p.wpm, 0);
  const sumX2 = points.reduce((a, p) => a + p.x * p.x, 0);
  return (n * sumXY - sumX * sumY) / (n * sumX2 - sumX * sumX);
}

// ---------------------------------------------------------------------------
// projectGateRate
// ---------------------------------------------------------------------------

/**
 * Thin delegator to groupRate from check-pacing.mjs.
 * No reimplementation of arithmetic - exact same computation.
 */
export function projectGateRate(
  cues: any[],
  layout: Layout,
): { words: number; sec: number; wpm: number } {
  return groupRate(cues, layout);
}
