/**
 * c7-metrics.mts - Pure metrics library for the LoRA-scale/checkpoint sweep (candidate c7).
 * No fs, no child_process, no side effects - importable in CI and by sweep/score scripts.
 */

import { computeCutPoints, AlignWord as VvAlignWord } from './vibevoice-split.mjs';
import { ANCHOR_WPM, MIN_WPM, MAX_WPM, inBand } from '../check-pacing.mjs';

export { ANCHOR_WPM, MIN_WPM, MAX_WPM, inBand };

// ---------------------------------------------------------------------------
// Phase-1 the narrator reference facts (frozen)
// ---------------------------------------------------------------------------

/** the narrator's articulation rate from Phase-1 MMS_FA analysis. */
export const NARRATOR_ARTIC_WPM = 193.8;

/** the narrator's pause share from Phase-1 MMS_FA analysis. */
export const NARRATOR_PAUSE_SHARE = 0.188;

/** the narrator's per-cue CV from Phase-1 analysis (56 finetune clips). */
export const NARRATOR_PER_CUE_CV = 0.156;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export type AlignWord = { word?: string; start: number; end: number };

export type CueRate = { words: number; sec: number; wpm: number };

export interface CellMetrics {
  id: string;
  meanWpm: number;
  sceneWpms: number[];
  articWpm: number;
  pauseShare: number;
  perCueCv: number;
  takesAligned: number;
}

export interface RankedCell extends CellMetrics {
  eligible: boolean;
  unreliable: boolean;
  score: number;
}

// ---------------------------------------------------------------------------
// stripSayText - mirrors stripSay in generate-tts.mts lines 112-116
// ---------------------------------------------------------------------------

/**
 * Strip the [voice: X] tag and expand [pronounced ...] hints from a say string.
 * Mirrors generate-tts.mts stripSay exactly.
 */
export function stripSayText(raw: string): string {
  const stripped = raw.replace(/^\[voice:\s*(\w+)\]\s*/i, '');
  return stripped.replace(/\S+\s*\[pronounced\s+([^\]]+)\]/gi, '$1');
}

// ---------------------------------------------------------------------------
// speechSeconds - sum of (end - start) across all words
// ---------------------------------------------------------------------------

/** Total phonated duration: sum of each word's (end - start). */
export function speechSeconds(words: AlignWord[]): number {
  return words.reduce((acc, w) => acc + (w.end - w.start), 0);
}

// ---------------------------------------------------------------------------
// overallWpm - module-level speech rate
// ---------------------------------------------------------------------------

/** Overall WPM = (nWords / totalSec) * 60. */
export function overallWpm(nWords: number, totalSec: number): number {
  return (nWords / totalSec) * 60;
}

// ---------------------------------------------------------------------------
// articWpm - articulation rate (excluding pauses)
// ---------------------------------------------------------------------------

/** Articulation WPM = (nWords / speechSeconds(words)) * 60. */
export function articWpm(nWords: number, words: AlignWord[]): number {
  const speech = speechSeconds(words);
  return (nWords / speech) * 60;
}

// ---------------------------------------------------------------------------
// pauseShare - fraction of time spent in silence
// ---------------------------------------------------------------------------

/** Pause share = 1 - (speechSeconds / totalSec). */
export function pauseShare(words: AlignWord[], totalSec: number): number {
  const speech = speechSeconds(words);
  return 1 - speech / totalSec;
}

// ---------------------------------------------------------------------------
// perCueRates - per-cue WPM using computeCutPoints boundaries
// ---------------------------------------------------------------------------

/**
 * Compute per-cue rates from a flat aligned word list and cue word counts.
 *
 * Validates that words.length === sum(cueWordCounts), throws otherwise.
 * Uses computeCutPoints for boundaries: cut k = midpoint between last word of
 * cue k and first word of cue k+1.
 */
export function perCueRates(words: AlignWord[], cueWordCounts: number[]): CueRate[] {
  const expectedTotal = cueWordCounts.reduce((a, b) => a + b, 0);
  if (words.length !== expectedTotal) {
    throw new Error(
      `perCueRates: word count mismatch - words.length=${words.length} but sum(cueWordCounts)=${expectedTotal}`
    );
  }

  const cuts = computeCutPoints(words as VvAlignWord[], cueWordCounts);
  const last = cueWordCounts.length - 1;
  const rates: CueRate[] = [];

  let wordOffset = 0;
  for (let k = 0; k <= last; k++) {
    const count = cueWordCounts[k];
    const spanStart = k === 0 ? words[0].start : cuts[k - 1];
    const spanEnd = k === last ? words[words.length - 1].end : cuts[k];
    const sec = spanEnd - spanStart;
    const wpm = (count / sec) * 60;
    rates.push({ words: count, sec, wpm });
    wordOffset += count;
  }

  return rates;
}

// ---------------------------------------------------------------------------
// sampleCv - coefficient of variation with n-1 denominator
// ---------------------------------------------------------------------------

/** Sample CV = sampleSD / mean, with n-1 denominator. */
export function sampleCv(values: number[]): number {
  const n = values.length;
  const mean = values.reduce((a, b) => a + b, 0) / n;
  const variance = values.reduce((acc, v) => acc + (v - mean) ** 2, 0) / (n - 1);
  return Math.sqrt(variance) / mean;
}

// ---------------------------------------------------------------------------
// rankCells - eligibility + scoring + ordering
// ---------------------------------------------------------------------------

/**
 * Rank sweep cells by eligibility and score.
 *
 * Eligibility: inBand(meanWpm) AND all sceneWpms inBand AND !unreliable
 * Unreliable: takesAligned < 3
 *
 * Score (lower = better):
 *   |meanWpm - ANCHOR_WPM| / ANCHOR_WPM
 *   + 0.5 * |articWpm - 193.8| / 193.8
 *   + 0.5 * |pauseShare - 0.188|
 *   + max(0, 0.10 - perCueCv)
 *
 * Ordering: eligible first (by score, then id), then ineligible-reliable
 * (by score, then id), then unreliable (by score, then id).
 */
export function rankCells(cells: CellMetrics[]): RankedCell[] {
  const ranked: RankedCell[] = cells.map(cell => {
    const unreliable = cell.takesAligned < 3;
    const eligible =
      !unreliable &&
      inBand(cell.meanWpm) &&
      cell.sceneWpms.every(w => inBand(w));

    const score =
      Math.abs(cell.meanWpm - ANCHOR_WPM) / ANCHOR_WPM +
      0.5 * Math.abs(cell.articWpm - NARRATOR_ARTIC_WPM) / NARRATOR_ARTIC_WPM +
      0.5 * Math.abs(cell.pauseShare - NARRATOR_PAUSE_SHARE) +
      Math.max(0, 0.10 - cell.perCueCv);

    return { ...cell, eligible, unreliable, score };
  });

  // Sort: eligible first, then ineligible-reliable, then unreliable.
  // Within each tier: by score asc, then id asc.
  ranked.sort((a, b) => {
    // Tier assignment: 0 = eligible, 1 = ineligible-reliable, 2 = unreliable
    const tierA = a.unreliable ? 2 : a.eligible ? 0 : 1;
    const tierB = b.unreliable ? 2 : b.eligible ? 0 : 1;
    if (tierA !== tierB) return tierA - tierB;
    if (a.score !== b.score) return a.score - b.score;
    return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
  });

  return ranked;
}
