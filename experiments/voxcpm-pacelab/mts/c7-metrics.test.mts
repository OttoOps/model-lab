/**
 * TDD RED step - candidate c7, angle c7-a2: LoRA-scale/checkpoint sweep metrics library.
 *
 * Tests: scripts/lib/c7-metrics.mts (absent - all tests must FAIL with TS2307 /
 * MODULE_NOT_FOUND until the library is written).
 *
 * Run: npx tsc && node --test scripts/c7-metrics.test.mjs
 */
import test from 'node:test';
import assert from 'node:assert/strict';

// Gate coupling: import the frozen gate constants - proves these tests share the
// same arithmetic as check-pacing without copying literals.
import { ANCHOR_WPM, MIN_WPM, MAX_WPM, inBand } from './check-pacing.mjs';

// These imports drive MODULE_NOT_FOUND / TS2307 until c7-metrics.mts exists.
import {
  stripSayText,
  speechSeconds,
  overallWpm,
  articWpm,
  pauseShare,
  perCueRates,
  sampleCv,
  NARRATOR_ARTIC_WPM,
  NARRATOR_PAUSE_SHARE,
  NARRATOR_PER_CUE_CV,
  rankCells,
} from './lib/c7-metrics.mjs';

// ---------------------------------------------------------------------------
// Local type aliases for test setup (avoids importing missing types from lib).
// ---------------------------------------------------------------------------

type AW = { word?: string; start: number; end: number };

type Cell = {
  id: string;
  meanWpm: number;
  sceneWpms: number[];
  articWpm: number;
  pauseShare: number;
  perCueCv: number;
  takesAligned: number;
};

// ---------------------------------------------------------------------------
// Shared timeline fixture:
//   10 words, each 0.5 s speech, with a deliberate wider gap between word 3
//   and word 4 so the cut-point midpoint lands exactly at 4.0 s.
//
//   word i in [0..3]:  start = i * 1.0,       end = i * 1.0 + 0.5
//   word i in [4..9]:  start = i * 1.0 + 0.5, end = i * 1.0 + 1.0
//                      (shifted +0.5 to create the gap)
//
//   word 3: start=3.0, end=3.5
//   word 4: start=4.5, end=5.0  -> midpoint = (3.5+4.5)/2 = 4.0
//   word 9: end=10.0
//
//   speechSeconds = 10 * 0.5 = 5.0
// ---------------------------------------------------------------------------

const TEN_WORDS: AW[] = [
  { word: 'w0', start: 0.0, end: 0.5 },
  { word: 'w1', start: 1.0, end: 1.5 },
  { word: 'w2', start: 2.0, end: 2.5 },
  { word: 'w3', start: 3.0, end: 3.5 },
  { word: 'w4', start: 4.5, end: 5.0 },
  { word: 'w5', start: 5.5, end: 6.0 },
  { word: 'w6', start: 6.5, end: 7.0 },
  { word: 'w7', start: 7.5, end: 8.0 },
  { word: 'w8', start: 8.5, end: 9.0 },
  { word: 'w9', start: 9.5, end: 10.0 },
];

// ---------------------------------------------------------------------------
// T1 - stripSayText
// ---------------------------------------------------------------------------

test('T1a: stripSayText removes voice tag and replaces pronunciation hint', () => {
  // '[voice: narrator] NPI [pronounced en-pee-eye] check'
  // - voice tag '[voice: narrator] ' stripped first
  // - remaining: 'NPI [pronounced en-pee-eye] check'
  // - pattern \S+\s*\[pronounced\s+([^\]]+)\] replaces 'NPI [pronounced en-pee-eye]' -> 'en-pee-eye'
  // - result: 'en-pee-eye check'
  const result = stripSayText('[voice: narrator] NPI [pronounced en-pee-eye] check');
  assert.equal(result, 'en-pee-eye check');
});

test('T1b: stripSayText on hint-free string returns the string unchanged (voice tag only)', () => {
  const result = stripSayText('[voice: narrator] hello world');
  assert.equal(result, 'hello world');
});

test('T1c: stripSayText on string with no voice tag and no hint passes through unchanged', () => {
  const result = stripSayText('plain text here');
  assert.equal(result, 'plain text here');
});

// ---------------------------------------------------------------------------
// T2 - speechSeconds
// Hand: sum(end-start) = 10 * 0.5 = 5.0
// ---------------------------------------------------------------------------

test('T2: speechSeconds sums (end-start) across all words', () => {
  const s = speechSeconds(TEN_WORDS as any);
  assert.ok(
    Math.abs(s - 5.0) < 1e-9,
    `expected 5.0, got ${s}`,
  );
});

// ---------------------------------------------------------------------------
// T3 - overallWpm
// Hand: nWords=10, totalSec=10.0 -> (10/10)*60 = 60.0
// ---------------------------------------------------------------------------

test('T3: overallWpm = (nWords / totalSec) * 60', () => {
  const w = overallWpm(10, 10.0);
  assert.ok(
    Math.abs(w - 60.0) < 1e-9,
    `expected 60.0, got ${w}`,
  );
});

// ---------------------------------------------------------------------------
// T4 - articWpm
// Hand: nWords=10, speechSec=5.0 -> (10/5)*60 = 120.0
// ---------------------------------------------------------------------------

test('T4: articWpm = (nWords / speechSeconds(words)) * 60', () => {
  const w = articWpm(10, TEN_WORDS as any);
  assert.ok(
    Math.abs(w - 120.0) < 1e-9,
    `expected 120.0, got ${w}`,
  );
});

// ---------------------------------------------------------------------------
// T5 - pauseShare
// Hand: speechSec=5.0, totalSec=10.0 -> 1 - 5/10 = 0.5
// ---------------------------------------------------------------------------

test('T5: pauseShare = 1 - speechSeconds/totalSec', () => {
  const ps = pauseShare(TEN_WORDS as any, 10.0);
  assert.ok(
    Math.abs(ps - 0.5) < 1e-9,
    `expected 0.5, got ${ps}`,
  );
});

// ---------------------------------------------------------------------------
// T6 - perCueRates with cueWordCounts [4, 6]
//
// computeCutPoints([4,6]):
//   pos after cue0 = 4; lastWord=TEN_WORDS[3]{end:3.5}, firstWord=TEN_WORDS[4]{start:4.5}
//   cut = (3.5 + 4.5) / 2 = 4.0
//
// cue0: start=TEN_WORDS[0].start=0.0, end=cut=4.0, sec=4.0, words=4, wpm=(4/4)*60=60.0
// cue1: start=cut=4.0, end=TEN_WORDS[9].end=10.0, sec=6.0, words=6, wpm=(6/6)*60=60.0
// ---------------------------------------------------------------------------

test('T6a: perCueRates with [4, 6] returns two cues with correct boundaries', () => {
  const rates = perCueRates(TEN_WORDS as any, [4, 6]);
  assert.equal(rates.length, 2);

  // cue 0
  assert.equal(rates[0].words, 4);
  assert.ok(Math.abs(rates[0].sec - 4.0) < 1e-9, `cue0.sec expected 4.0, got ${rates[0].sec}`);
  assert.ok(Math.abs(rates[0].wpm - 60.0) < 1e-9, `cue0.wpm expected 60.0, got ${rates[0].wpm}`);

  // cue 1
  assert.equal(rates[1].words, 6);
  assert.ok(Math.abs(rates[1].sec - 6.0) < 1e-9, `cue1.sec expected 6.0, got ${rates[1].sec}`);
  assert.ok(Math.abs(rates[1].wpm - 60.0) < 1e-9, `cue1.wpm expected 60.0, got ${rates[1].wpm}`);
});

test('T6b: perCueRates throws when words.length !== sum(cueWordCounts)', () => {
  // TEN_WORDS has 10 words; [4, 7] sums to 11 -> mismatch
  assert.throws(
    () => perCueRates(TEN_WORDS as any, [4, 7]),
    /\b(mismatch|count|length|align|expected)\b/i,
  );
});

// ---------------------------------------------------------------------------
// T7 - sampleCv
// Hand: values=[100,120], mean=110, sample_SD=sqrt(200)=14.142135..., cv=sqrt(200)/110
//   = 0.128564869...
// ---------------------------------------------------------------------------

test('T7: sampleCv([100, 120]) equals sqrt(200)/110 (n-1 denominator)', () => {
  const expected = Math.sqrt(200) / 110; // 0.12856486930664498
  const actual = sampleCv([100, 120]);
  assert.ok(
    Math.abs(actual - expected) < 1e-10,
    `expected ${expected}, got ${actual}`,
  );
});

// ---------------------------------------------------------------------------
// T8 - anchor sanity (gate coupling, not a copy)
// Proves that ANCHOR_WPM exported from check-pacing.mjs matches the expected
// value - so these tests bind to the same frozen gate constant.
// ---------------------------------------------------------------------------

test('T8: ANCHOR_WPM from check-pacing.mjs matches the frozen 141.81 value', () => {
  assert.ok(
    Math.abs(ANCHOR_WPM - 141.81) < 0.005,
    `ANCHOR_WPM=${ANCHOR_WPM} is not close to 141.81`,
  );
});

test('T8b: NARRATOR_ARTIC_WPM/NARRATOR_PAUSE_SHARE/NARRATOR_PER_CUE_CV are frozen Phase-1 facts', () => {
  assert.ok(Math.abs(NARRATOR_ARTIC_WPM - 193.8) < 1e-9, `NARRATOR_ARTIC_WPM: ${NARRATOR_ARTIC_WPM}`);
  assert.ok(Math.abs(NARRATOR_PAUSE_SHARE - 0.188) < 1e-9, `NARRATOR_PAUSE_SHARE: ${NARRATOR_PAUSE_SHARE}`);
  assert.ok(Math.abs(NARRATOR_PER_CUE_CV - 0.156) < 1e-9, `NARRATOR_PER_CUE_CV: ${NARRATOR_PER_CUE_CV}`);
});

// ---------------------------------------------------------------------------
// T9 - rankCells
//
// Fixture of 5 cells:
//
//   "alpha" - eligible (meanWpm=142.0 in band, sceneWpms=[142.0] in band,
//              takesAligned=3), perCueCv=0.20 (>0.10, no penalty).
//              score = |142.0-ANCHOR|/ANCHOR + 0 + 0 + max(0,0.10-0.20)
//                    = ~0.00136 + 0 = ~0.00136
//
//   "beta"  - eligible, same as alpha but perCueCv=0.05 (<0.10, penalty=0.05).
//              score = ~0.00136 + 0.05 = ~0.0514  (lower than alpha ranking)
//
//   "delta" - ineligible: sceneWpms=[142.0, 180.0] (180.0 > MAX_WPM ~156.0),
//              takesAligned=5 (reliable).
//              score = ~0.00136  (same as gamma, but "delta"<"gamma" lex)
//
//   "gamma" - ineligible: same as delta, score=~0.00136, comes after "delta".
//
//   "zeta"  - unreliable: takesAligned=2 (<3); always last regardless of score.
//
// Expected order: alpha, beta, delta, gamma, zeta
// ---------------------------------------------------------------------------

const RANK_CELLS: Cell[] = [
  { id: 'alpha', meanWpm: 142.0, sceneWpms: [142.0],         articWpm: 193.8, pauseShare: 0.188, perCueCv: 0.20, takesAligned: 3 },
  { id: 'beta',  meanWpm: 142.0, sceneWpms: [142.0],         articWpm: 193.8, pauseShare: 0.188, perCueCv: 0.05, takesAligned: 3 },
  { id: 'gamma', meanWpm: 142.0, sceneWpms: [142.0, 180.0],  articWpm: 193.8, pauseShare: 0.188, perCueCv: 0.20, takesAligned: 5 },
  { id: 'delta', meanWpm: 142.0, sceneWpms: [142.0, 180.0],  articWpm: 193.8, pauseShare: 0.188, perCueCv: 0.20, takesAligned: 5 },
  { id: 'zeta',  meanWpm: 142.0, sceneWpms: [142.0],         articWpm: 193.8, pauseShare: 0.188, perCueCv: 0.20, takesAligned: 2 },
];

test('T9a: rankCells returns all 5 cells with eligible/unreliable/score fields', () => {
  const ranked = rankCells(RANK_CELLS as any);
  assert.equal(ranked.length, 5);
  for (const r of ranked) {
    assert.ok('eligible' in r,   `cell ${r.id} missing eligible`);
    assert.ok('unreliable' in r, `cell ${r.id} missing unreliable`);
    assert.ok('score' in r,      `cell ${r.id} missing score`);
    assert.equal(typeof r.score, 'number');
  }
});

test('T9b: rankCells winner is "alpha" - eligible, near-anchor, no CV penalty', () => {
  const ranked = rankCells(RANK_CELLS as any);
  assert.equal(ranked[0].id, 'alpha');
  assert.equal(ranked[0].eligible, true);
  assert.equal(ranked[0].unreliable, false);
  // score ~0.00136 (just the WPM deviation term)
  assert.ok(ranked[0].score < 0.01, `alpha score should be <0.01, got ${ranked[0].score}`);
});

test('T9c: rankCells "beta" is second - eligible but low perCueCv adds 0.05 penalty', () => {
  const ranked = rankCells(RANK_CELLS as any);
  assert.equal(ranked[1].id, 'beta');
  assert.equal(ranked[1].eligible, true);
  // score ~0.0514
  assert.ok(ranked[1].score > 0.04, `beta score should be >0.04, got ${ranked[1].score}`);
  assert.ok(ranked[1].score < 0.10, `beta score should be <0.10, got ${ranked[1].score}`);
});

test('T9d: rankCells "delta" before "gamma" - both ineligible reliable, tied score, lexicographic tiebreak', () => {
  const ranked = rankCells(RANK_CELLS as any);
  assert.equal(ranked[2].id, 'delta');
  assert.equal(ranked[2].eligible, false);
  assert.equal(ranked[2].unreliable, false);
  assert.equal(ranked[3].id, 'gamma');
  assert.equal(ranked[3].eligible, false);
  assert.equal(ranked[3].unreliable, false);
  // Scores are equal (same WPM, same artic, same pauseShare, same perCueCv).
  assert.ok(
    Math.abs(ranked[2].score - ranked[3].score) < 1e-9,
    `delta and gamma should have equal scores; got ${ranked[2].score} vs ${ranked[3].score}`,
  );
});

test('T9e: rankCells "zeta" is last - unreliable (takesAligned=2)', () => {
  const ranked = rankCells(RANK_CELLS as any);
  assert.equal(ranked[4].id, 'zeta');
  assert.equal(ranked[4].unreliable, true);
  assert.equal(ranked[4].eligible, false);
});

test('T9f: rankCells eligible requires inBand(meanWpm) AND all sceneWpms inBand AND !unreliable', () => {
  const ranked = rankCells(RANK_CELLS as any);
  // Verify using the imported inBand gate function.
  // gamma/delta have 180.0 wpm scene which is > MAX_WPM.
  assert.ok(!inBand(180.0), '180 wpm must be out of band (sanity check)');
  assert.ok(inBand(142.0),  '142 wpm must be in band (sanity check)');
  // Both gamma and delta are flagged ineligible despite in-band meanWpm.
  const gamma = ranked.find((r: { id: string }) => r.id === 'gamma')!;
  const delta = ranked.find((r: { id: string }) => r.id === 'delta')!;
  assert.equal(gamma.eligible, false);
  assert.equal(delta.eligible, false);
  // alpha and beta are in-band everywhere.
  const alpha = ranked.find((r: { id: string }) => r.id === 'alpha')!;
  const beta  = ranked.find((r: { id: string }) => r.id === 'beta')!;
  assert.equal(alpha.eligible, true);
  assert.equal(beta.eligible, true);
});
