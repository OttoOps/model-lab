/**
 * c9-decomp.mts - Pure decomposition library for candidate c9 mechanism scorer.
 * No fs, no child_process, no side effects.
 *
 * Decomposition uses the gap-threshold method:
 *   pauseTot = sum of inter-word gaps >= 150 ms
 *   articWpm = nWords * 60 / (wavSec - pauseTot)
 *
 * This makes numbers directly comparable to phase5/c7-stage1-scoring.md.
 * c7-metrics' summed-duration articWpm stays untouched for c7's own tests.
 */

import { sampleCv, perCueRates } from './c7-metrics.mjs';
import { inBand, MIN_WPM, MAX_WPM, ANCHOR_WPM } from '../check-pacing.mjs';

export { sampleCv, perCueRates, inBand, MIN_WPM, MAX_WPM, ANCHOR_WPM };

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const DEFAULT_PAUSE_THRESHOLD = 0.15; // 150 ms
const CV_FLOOR = 0.025;

const MIN_ARTIC_DROP_DEFAULT = 3;
const PAUSE_DELTA_MAX = 0.05;
const PAUSE_SHARE_MIN = 0.15;
const PAUSE_SHARE_MAX = 0.28;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export type AlignWord = { start: number; end: number };

export type PauseSegment = { start: number; end: number; dur: number };

export type DecomposeInput = {
  nWords: number;
  wavSec: number;
  words: AlignWord[];
};

export type DecomposeResult = {
  wpm: number;
  articWpm: number;
  pauseShare: number;
  pauseTot: number;
};

export type CoverageResult = {
  expected: number;
  aligned: number;
  ok: boolean;
};

export type JudgeInput = {
  articWpm: number;
  pauseShare: number;
  coverage: { ok: boolean };
};

export type JudgeOpts = {
  minArticDrop?: number;
};

export type JudgeResult = {
  articulationMoved: boolean;
  pauseHeld: boolean;
  coverageOk: boolean;
  verdict: 'MECHANISM' | 'PAUSE_ONLY' | 'NO_EFFECT' | 'DEGENERATE';
};

export type FloorCvResult = {
  cv: number;
  pass: boolean;
};

// ---------------------------------------------------------------------------
// pauseSegments
// ---------------------------------------------------------------------------

/**
 * Return inter-word gaps >= threshold as {start, end, dur}.
 * Only gaps between consecutive words are considered; leading and trailing
 * silence are NOT counted.
 */
export function pauseSegments(
  words: AlignWord[],
  threshold: number = DEFAULT_PAUSE_THRESHOLD,
): PauseSegment[] {
  const segs: PauseSegment[] = [];
  for (let i = 0; i < words.length - 1; i++) {
    const gapStart = words[i].end;
    const gapEnd = words[i + 1].start;
    const dur = gapEnd - gapStart;
    if (dur >= threshold) {
      segs.push({ start: gapStart, end: gapEnd, dur });
    }
  }
  return segs;
}

// ---------------------------------------------------------------------------
// decomposeRender
// ---------------------------------------------------------------------------

/**
 * Decompose a render into WPM, articulation rate, pause share, and pause total.
 *
 * Arithmetic (gap-threshold method):
 *   wpm        = nWords * 60 / wavSec
 *   pauseTot   = sum of inter-word gaps >= 0.15 s
 *   articWpm   = nWords * 60 / (wavSec - pauseTot)
 *   pauseShare = pauseTot / wavSec
 */
export function decomposeRender(input: DecomposeInput): DecomposeResult {
  const { nWords, wavSec, words } = input;
  const segs = pauseSegments(words);
  const pauseTot = segs.reduce((acc, s) => acc + s.dur, 0);
  const wpm = nWords * 60 / wavSec;
  const articWpm = nWords * 60 / (wavSec - pauseTot);
  const pauseShare = pauseTot / wavSec;
  return { wpm, articWpm, pauseShare, pauseTot };
}

// ---------------------------------------------------------------------------
// wordCoverage
// ---------------------------------------------------------------------------

/**
 * Check whether the forced alignment produced the expected word count.
 * ok iff aligned === expected (FA word-count WER proxy).
 */
export function wordCoverage(expectedCount: number, words: AlignWord[]): CoverageResult {
  const aligned = words.length;
  return { expected: expectedCount, aligned, ok: aligned === expectedCount };
}

// ---------------------------------------------------------------------------
// judgeMechanism
// ---------------------------------------------------------------------------

/**
 * Classify the mechanism by which a steered render differs from baseline.
 *
 * articulationMoved: steered.articWpm < baseline.articWpm - minArticDrop (default 3)
 * pauseHeld: |steered.pauseShare - baseline.pauseShare| <= 0.05
 *            AND steered.pauseShare in [0.15, 0.28]
 * coverageOk: baseline.coverage.ok AND steered.coverage.ok
 *
 * Verdict:
 *   DEGENERATE  - !coverageOk
 *   MECHANISM   - articulationMoved && pauseHeld && coverageOk
 *   PAUSE_ONLY  - !articulationMoved && !pauseHeld && coverageOk
 *   NO_EFFECT   - !articulationMoved && pauseHeld && coverageOk
 */
export function judgeMechanism(
  baseline: JudgeInput,
  steered: JudgeInput,
  opts: JudgeOpts,
): JudgeResult {
  const minArticDrop = opts.minArticDrop ?? MIN_ARTIC_DROP_DEFAULT;
  const articulationMoved = steered.articWpm < baseline.articWpm - minArticDrop;
  const pauseHeld =
    Math.abs(steered.pauseShare - baseline.pauseShare) <= PAUSE_DELTA_MAX &&
    steered.pauseShare >= PAUSE_SHARE_MIN &&
    steered.pauseShare <= PAUSE_SHARE_MAX;
  const coverageOk = baseline.coverage.ok && steered.coverage.ok;

  let verdict: JudgeResult['verdict'];
  if (!coverageOk) {
    verdict = 'DEGENERATE';
  } else if (articulationMoved && pauseHeld) {
    verdict = 'MECHANISM';
  } else if (!articulationMoved && !pauseHeld) {
    verdict = 'PAUSE_ONLY';
  } else if (!articulationMoved && pauseHeld) {
    verdict = 'NO_EFFECT';
  } else {
    // articulationMoved && !pauseHeld: artic moved but pause shifted too
    verdict = 'MECHANISM';
  }

  return { articulationMoved, pauseHeld, coverageOk, verdict };
}

// ---------------------------------------------------------------------------
// floorCv
// ---------------------------------------------------------------------------

/**
 * Check whether scene-WPM variability meets the floor (CV >= 0.025).
 * Uses sampleCv from c7-metrics.mjs (n-1 denominator).
 */
export function floorCv(sceneWpms: number[]): FloorCvResult {
  const cv = sampleCv(sceneWpms);
  return { cv, pass: cv >= CV_FLOOR };
}
