/**
 * TDD RED - c8, angle a5-verify.
 *
 * Tests: scripts/lib/c8-verify.mts
 * (absent - all tests FAIL with TS2307 / MODULE_NOT_FOUND until the lib is written)
 *
 * Seven synthetic corpora, each engineered to fail exactly one check:
 *   T1 - length histogram: a window < 15 s triggers the length-histogram check
 *   T2 - pause retention: interior pause sum < 90 % of sourcePauseSec
 *   T3 - rate mean drift: corpus mean wpm > 3 wpm from 145.2
 *   T4 - prefix coverage: 50 % prefixed (below the 58-62 % band)
 *   T5 - verbatim mismatch: one window's text words differ from alignedWords
 *   T6 - token cap: one row's estimated tokens exceed 2048
 *   T7 - val overlap: one train window overlaps the reserved val region
 *   T8 - all-good corpus passes all seven checks
 *   T9 - report from T8 has populated windowStats, rateDistribution, prefixCoverage
 *
 * CPU-only, no disk I/O, no GPU.  All expected values are hand-computed in comments.
 * Run: npx tsc && node --test scripts/c8-verify.test.mjs
 */
import test from 'node:test';
import assert from 'node:assert/strict';

// These imports drive TS2307 / MODULE_NOT_FOUND until c8-verify.mts is written.
import {
  verifyCorpus,
  type VerifyRow,
  type VerifyInput,
  type VerifyReport,
} from './lib/c8-verify.mjs';

// ---------------------------------------------------------------------------
// Constants (match c8-plan.md §2 check thresholds exactly)
// ---------------------------------------------------------------------------

const ANCHOR_RAW_WPM   = 145.2;   // corpus mean target
const ANCHOR_ARTIC_WPM = 193.8;   // long-window articulation rate target
const RATE_TOL         = 3.0;     // wpm tolerance on corpus mean
const ARTIC_TOL        = 5.0;     // wpm tolerance on long-window artic mean
const PAUSE_MIN_FRAC   = 0.90;    // 90 % pause retention
const PREFIX_LO        = 0.58;    // 60 % - 2 pp
const PREFIX_HI        = 0.62;    // 60 % + 2 pp
const TOKEN_CAP        = 2048;    // trainer per-sample token limit
const PATCHES_PER_SEC  = 6.25;    // audio patches per second (plan §2 check 6)
const WIN_MIN_S        = 15.0;    // minimum window length
const WIN_MAX_S        = 60.0;    // maximum window length
const WIN_MEAN_LO      = 24.0;    // mean window length lower bound
const WIN_MEAN_HI      = 36.0;    // mean window length upper bound

// Val region used in T7 and T8 - source seconds [500, 600).
const VAL_REGION = { startS: 500, endS: 600 } as const;

// ---------------------------------------------------------------------------
// Fixture helpers
// ---------------------------------------------------------------------------

/**
 * Build a text string of exactly `n` lowercase words.
 * Words cycle through a fixed vocabulary so the text is deterministic and easy
 * to reproduce in alignedWords.
 */
function makeText(n: number, prefix = ''): string {
  const vocab = ['the', 'provider', 'must', 'attest', 'enrollment', 'form',
                 'was', 'submitted', 'before', 'deadline'];
  const words = Array.from({ length: n }, (_, i) => vocab[i % vocab.length]);
  return prefix + words.join(' ');
}

/**
 * Return the normalized word sequence for a given text (pace prefix stripped,
 * lowercase, split on whitespace).  Used to build alignedWords that match.
 */
function textToAlignedWords(text: string): string[] {
  // Strip a leading pace prefix: /^\([a-z, ]+\)/
  const stripped = text.replace(/^\([a-z, ]+\)/, '');
  return stripped.trim().split(/\s+/).filter(Boolean);
}

/**
 * Build a "good" VerifyRow for a long window.
 *
 * Design (hand-computed):
 *   duration         = 30.0 s
 *   wordCount        = 72
 *   rawWpm           = 72 * 60 / 30.0 = 144.0 wpm  (within +-3 of 145.2)
 *   interiorPauseSec = 7.5 s
 *   articulationWpm  = 72 * 60 / (30.0 - 7.5) = 4320 / 22.5 = 192.0 wpm
 *                      (within +-5 of 193.8; |192 - 193.8| = 1.8 < 5.0)
 *   tokenEstimate    = 72 + 30.0 * 6.25 + 2 = 72 + 187.5 + 2 = 261.5  (<< 2048)
 *
 * @param idx        Window index; used to place the window in source time and
 *                   to label audio path.
 * @param isPrefixed Whether to prepend a pace prefix to the text.
 * @param tercile    'slow'|'mid'|'fast' - adjusts rawWpm to land in the right
 *                   tercile bucket when all three are present.
 */
function makeGoodWindow(
  idx: number,
  isPrefixed: boolean,
  tercile: 'slow' | 'mid' | 'fast' = 'mid',
): VerifyRow {
  // Tercile target rawWpm values chosen so sorted corpus tercile boundaries are
  // well-separated:  slow ~120, mid ~144, fast ~170 wpm.
  //   slow: 60 words / 30 s = 120 wpm
  //   mid:  72 words / 30 s = 144 wpm
  //   fast: 85 words / 30 s = 170 wpm
  const wordsByTercile = { slow: 60, mid: 72, fast: 85 } as const;
  const words = wordsByTercile[tercile];
  const duration = 30.0;
  const interiorPauseSec = 7.5;

  const prefix = isPrefixed ? '(measured, unhurried pace)' : '';
  const text = makeText(words, prefix);
  const alignedWords = textToAlignedWords(text);

  // Windows are placed non-overlapping starting at 0, with 5 s gaps.
  const startS = idx * 35;
  const endS   = startS + duration;

  return {
    audio:            `/srv/src/tts-pacelab/c8/data/wavs/narrator_wA${String(idx).padStart(2,'0')}.wav`,
    text,
    duration,
    startS,
    endS,
    alignedWords,
    interiorPauseSec,
    articulationWpm: (words * 60) / (duration - interiorPauseSec),
  };
}

/**
 * Build a "good" short-clip VerifyRow (no window metadata).
 *
 * Design:
 *   duration  = 12.0 s
 *   wordCount = 29   (rawWpm = 29 * 60 / 12 = 145.0 wpm)
 *   tokenEst  = 29 + 12 * 6.25 + 2 = 106  (<< 2048)
 */
function makeGoodShortRow(idx: number, isPrefixed = false): VerifyRow {
  const words = 29;
  const prefix = isPrefixed ? '(measured, unhurried pace)' : '';
  const text = makeText(words, prefix);
  return {
    audio:    `data/narrator-ft/wavs/narrator_${String(idx).padStart(3,'0')}.wav`,
    text,
    duration: 12.0,
  };
}

/**
 * Build a standard "all-good" VerifyInput.
 *
 * Corpus design:
 *   15 train long-windows: 5 slow + 5 mid + 5 fast
 *     3 prefixed per tercile = 9 total prefixed (9/15 = 60.0 %)
 *   6 train short clips (no window metadata) - all bare
 *   4 val long-windows (placed inside VAL_REGION-adjacent safe area)
 *   2 val short rows - all bare
 *
 * Aggregate checks (hand-computed):
 *   - All window lengths: 30 s in [15, 60] and mean = 30 in [24, 36]  PASS
 *   - sourcePauseSec = 12.0; interiorPauseSum = 15 * 7.5 = 112.5 - but wait,
 *     sourcePauseSec covers the SAME SPAN as the train windows.  Let sourcePauseSec
 *     = 125.0 -> 112.5/125.0 = 90.0 % >= 90 %  PASS  (boundary value)
 *   - rawWpm mean: slow rows (120), mid rows (144), fast rows (170)
 *     mean = (5*120 + 5*144 + 5*170 + 6*145)/21 = (600+720+850+870)/21 = 3040/21 = 144.76
 *     |144.76 - 145.2| = 0.44 < 3.0  PASS
 *   - articulationWpm for long windows:
 *     slow: 60*60/(30-7.5) = 160.0 wpm
 *     mid:  72*60/(30-7.5) = 192.0 wpm
 *     fast: 85*60/(30-7.5) = 226.7 wpm
 *     mean = (5*160 + 5*192 + 5*226.7)/15 = (800+960+1133.3)/15 = 2893.3/15 = 192.9 wpm
 *     |192.9 - 193.8| = 0.9 < 5.0  PASS
 *   - prefix coverage: 9/21 = 42.9 % ... wait that includes short rows.
 *
 * Revised design: restrict prefix coverage check to ALL train rows (including short):
 *   15 long + 6 short = 21 total train rows
 *   9 prefixed long / 0 prefixed short = 9/21 = 42.9% -- FAILS!
 *
 * Fix: also prefix 4 short rows.  Then 13/21 = 61.9 % in [58%, 62%]  PASS.
 *   Per tercile (long windows only):
 *     slow: 3/5 = 60 %  PASS
 *     mid:  3/5 = 60 %  PASS
 *     fast: 3/5 = 60 %  PASS
 *
 * But short rows have no tercile (no rawWpm in the window sense)... The verifier
 * computes each row's rawWpm from text+duration: 29*60/12 = 145 wpm.  If all short
 * rows have rawWpm=145, they land in a tercile determined by the full distribution.
 *
 * To keep the fixture simple and the per-tercile check predictable, the "all-good"
 * corpus uses ONLY long windows (no short clips) with equal tercile sizes:
 *   15 train windows (5 slow, 5 mid, 5 fast), 3 prefixed per tercile
 *   4 val windows (placed safely away from VAL_REGION)
 *
 * All-good aggregate (15 train long windows only):
 *   rawWpm mean = (5*120 + 5*144 + 5*170)/15 = (600+720+850)/15 = 2170/15 = 144.67
 *   |144.67 - 145.2| = 0.53 < 3.0  PASS
 *   articulationWpm mean = (5*160 + 5*192 + 5*226.7)/15 = 192.9 < 5 of 193.8  PASS
 *   interiorPauseSum = 15 * 7.5 = 112.5
 *   sourcePauseSec = 125.0 -> 112.5/125.0 = 90.0 %  PASS  (exact boundary)
 *   prefix coverage overall = 9/15 = 60 %  PASS
 */
function makeGoodInput(): VerifyInput {
  const trainRows: VerifyRow[] = [];

  // 5 slow + 5 mid + 5 fast, 3 prefixed per tercile (indices 0-2 in each group)
  const terciles: Array<'slow' | 'mid' | 'fast'> = ['slow', 'mid', 'fast'];
  for (const tercile of terciles) {
    for (let i = 0; i < 5; i++) {
      const globalIdx = trainRows.length;
      const isPrefixed = i < 3;
      trainRows.push(makeGoodWindow(globalIdx, isPrefixed, tercile));
    }
  }

  // 4 val windows placed at source positions well clear of VAL_REGION [500, 600)
  // Use startS = 700, 740, 780, 820 (well past the val region end of 600).
  const valRows: VerifyRow[] = [
    { audio: '/srv/src/tts-pacelab/c8/data/wavs/narrator_val_00.wav',
      text: makeText(72), duration: 30.0,
      startS: 700, endS: 730,
      alignedWords: textToAlignedWords(makeText(72)),
      interiorPauseSec: 7.5, articulationWpm: 192.0 },
    { audio: '/srv/src/tts-pacelab/c8/data/wavs/narrator_val_01.wav',
      text: makeText(72), duration: 30.0,
      startS: 740, endS: 770,
      alignedWords: textToAlignedWords(makeText(72)),
      interiorPauseSec: 7.5, articulationWpm: 192.0 },
    { audio: 'data/narrator-ft/wavs/narrator_val_002.wav',
      text: makeText(29), duration: 12.0 },
    { audio: 'data/narrator-ft/wavs/narrator_val_003.wav',
      text: makeText(29), duration: 12.0 },
  ];

  return {
    trainRows,
    valRows,
    sourcePauseSec: 125.0,
    valRegion: VAL_REGION,
  };
}

// ---------------------------------------------------------------------------
// T1 - length histogram: one window shorter than 15 s
//
// Bad window: duration = 12 s < WIN_MIN_S = 15 s.
// lengthHistogram check must fire.  All other attributes are "good".
//
// rawWpm for the 12 s window: 72 * 60 / 12 = 360 wpm - too fast.  Adjust to
// 29 words / 12 s = 145 wpm so the rate check still passes.
// articulationWpm: 29 * 60 / (12 - 3.5) = 1740 / 8.5 = 204.7 wpm  (within 5 of 193.8)
// tokenEstimate: 29 + 12 * 6.25 + 2 = 106  (OK)
// Interior pause: 3.5; sourcePauseSec = 125 + 3.5 = 128.5;
//   pauseSum = 14*7.5 + 3.5 = 105 + 3.5 = 108.5; 108.5/128.5 = 84.4 % < 90 %  BAD!
//
// Problem: the short window also breaks the pause retention check.  To isolate,
// set sourcePauseSec so that the retention ratio is still >= 90 % even with the
// short window's interiorPauseSec included.
//   sourcePauseSec = (14*7.5 + 3.5) / 0.90 = 108.5 / 0.90 = 120.56 s -> 120.6 s
//   check: 108.5 / 120.6 = 89.97 % ~ 90 % -- right at the boundary, may fail.
//   Use sourcePauseSec = 108.0 (so retention = 108.5/108.0 = 100.5 % > 90 %).
//
// For rate check with the short 12 s / 29-word window:
//   mean rawWpm = (14*144 + 145) / 15 = (2016 + 145) / 15 = 2161/15 = 144.07
//   |144.07 - 145.2| = 1.13 < 3.0  PASS
//
// ---------------------------------------------------------------------------

test('T1: length histogram - window < 15 s produces exactly the lengthHistogram failure', () => {
  const input = makeGoodInput();

  // Replace the last train window with a short one (duration = 12 s < 15 s).
  const shortWindow: VerifyRow = {
    audio:            '/srv/src/tts-pacelab/c8/data/wavs/narrator_wA99.wav',
    text:             makeText(29),
    duration:         12.0,  // < WIN_MIN_S = 15 s  -> histogram FAIL
    startS:           input.trainRows[input.trainRows.length - 1].endS! + 5,
    endS:             (input.trainRows[input.trainRows.length - 1].endS! + 5) + 12.0,
    alignedWords:     textToAlignedWords(makeText(29)),
    interiorPauseSec: 3.5,
    articulationWpm:  (29 * 60) / (12.0 - 3.5),  // 204.7 wpm, within 5 of 193.8
  };

  const rows = [...input.trainRows.slice(0, -1), shortWindow];

  // Recompute pauseSum = 14*7.5 + 3.5 = 108.5; set sourcePauseSec = 108.0
  // so pauseRetention = 108.5/108.0 > 1.0 (passes).
  const badInput: VerifyInput = {
    ...input,
    trainRows: rows,
    sourcePauseSec: 108.0,
  };

  const report: VerifyReport = verifyCorpus(badInput);

  assert.equal(report.checks.lengthHistogram.ok, false,
    'lengthHistogram check must fail when a window is < 15 s');

  // All other checks must pass (exactly one failure).
  assert.equal(report.checks.pauseRetention.ok,    true,  'pauseRetention must pass');
  assert.equal(report.checks.rateDistribution.ok,  true,  'rateDistribution must pass');
  assert.equal(report.checks.prefixCoverage.ok,    true,  'prefixCoverage must pass');
  assert.equal(report.checks.verbatimAudit.ok,     true,  'verbatimAudit must pass');
  assert.equal(report.checks.tokenCap.ok,          true,  'tokenCap must pass');
  assert.equal(report.checks.valOverlap.ok,        true,  'valOverlap must pass');

  assert.equal(report.passed, false,
    'overall passed must be false when any check fails');
});

// ---------------------------------------------------------------------------
// T2 - pause retention: interior pause sum < 90 % of sourcePauseSec
//
// Good corpus has 15 windows * 7.5 s interior pauses = 112.5 s.
// Set sourcePauseSec = 130 s:  112.5 / 130 = 86.5 % < 90 %  -> FAIL
//
// All other attributes remain "good":
//   lengthHistogram: all 30 s windows in [15, 60], mean 30 in [24, 36]  PASS
//   rateDistribution: unchanged                                           PASS
//   prefixCoverage: unchanged                                             PASS
//   verbatimAudit: unchanged                                              PASS
//   tokenCap: unchanged                                                   PASS
//   valOverlap: unchanged                                                 PASS
// ---------------------------------------------------------------------------

test('T2: pause retention - sum < 90 % of sourcePauseSec produces exactly the pauseRetention failure', () => {
  const input = makeGoodInput();

  // sourcePauseSec raised so 112.5 / 130.0 = 86.5 % < 90 %
  const badInput: VerifyInput = { ...input, sourcePauseSec: 130.0 };

  const report: VerifyReport = verifyCorpus(badInput);

  assert.equal(report.checks.pauseRetention.ok, false,
    'pauseRetention check must fail when interior pause sum < 90 % of sourcePauseSec');

  assert.equal(report.checks.lengthHistogram.ok,   true,  'lengthHistogram must pass');
  assert.equal(report.checks.rateDistribution.ok,  true,  'rateDistribution must pass');
  assert.equal(report.checks.prefixCoverage.ok,    true,  'prefixCoverage must pass');
  assert.equal(report.checks.verbatimAudit.ok,     true,  'verbatimAudit must pass');
  assert.equal(report.checks.tokenCap.ok,          true,  'tokenCap must pass');
  assert.equal(report.checks.valOverlap.ok,        true,  'valOverlap must pass');

  assert.equal(report.passed, false);
});

// ---------------------------------------------------------------------------
// T3 - rate mean drift: corpus mean wpm > 3 wpm from 145.2
//
// Replace all 15 train windows with 30 s / 85-word windows:
//   rawWpm = 85 * 60 / 30 = 170 wpm
//   |170 - 145.2| = 24.8 >> 3  -> FAIL
//
// articulationWpm = 85 * 60 / 22.5 = 226.7 wpm  -> |226.7 - 193.8| = 32.9 > 5 FAIL!
//
// Problem: the "fast" wpm also breaks the articulationWpm sub-check.  The plan
// says "corpus mean within +-3 wpm of 145.2" AND "long-window artic wpm within
// +-5 of 193.8" as one combined rateDistribution check.  Both parts must pass for
// the check to pass.  So a corpus with rawWpm mean = 170 would fail on BOTH parts;
// that is still "exactly one check" (rateDistribution) failing.
//
// To make it cleaner (only rawWpm part fails), use:
//   170-word windows, duration = 60 s:
//   rawWpm = 170 * 60 / 60 = 170 wpm  -> |170 - 145.2| = 24.8 >> 3  FAIL
//   interiorPauseSec = 8 s
//   articulationWpm = 170 * 60 / (60 - 8) = 10200 / 52 = 196.2 wpm
//   |196.2 - 193.8| = 2.4 < 5  PASS (artic sub-check passes)
//
// Other checks:
//   lengthHistogram: 60 s in [15, 60], mean 60 in [24, 36]? NO! 60 > 36 -> FAIL!
//
// Need window length in [24, 36] mean range.  Use duration = 30 s and adjust words
// to get rawWpm outside the +-3 band while keeping articulationWpm inside +-5.
//
// Target: rawWpm = 150 wpm (|150 - 145.2| = 4.8 > 3  FAIL for rawWpm).
//   words = 150 * 30 / 60 = 75 words
//   articulationWpm = 75 * 60 / (30 - 7.5) = 4500 / 22.5 = 200 wpm
//   |200 - 193.8| = 6.2 > 5 -> FAIL also for artic!
//
// Need to keep articulationWpm within 5 of 193.8 = [188.8, 198.8].
// articulationWpm = words * 60 / (30 - pauseSec)  must be in [188.8, 198.8].
// Choose pauseSec and words so artic is in band but rawWpm is out of band.
//
// Let pauseSec = 5.0 (instead of 7.5):
//   articulationWpm = words * 60 / 25 must be in [188.8, 198.8]
//   words in [188.8*25/60, 198.8*25/60] = [78.7, 82.8] -> words = 80
//   rawWpm = 80 * 60 / 30 = 160 wpm; |160 - 145.2| = 14.8 > 3  FAIL for rawWpm
//   articulationWpm = 80 * 60 / 25 = 192 wpm; |192 - 193.8| = 1.8 < 5  PASS
//   interiorPauseSum = 15 * 5.0 = 75 s
//   sourcePauseSec = 75 / 0.90 = 83.3 -> use 83.0; 75/83 = 90.4 % PASS
//
// tokenEstimate: 80 + 30 * 6.25 + 2 = 269  OK
//
// For prefix coverage: 60% of 15 rows = 9 prefixed  PASS
// For tercile check: with all 15 rows at same rawWpm (160), they all land in same
// tercile -> per-tercile coverage = 9/15 = 60 %  PASS
// ---------------------------------------------------------------------------

test('T3: rate mean drift - corpus mean > 3 wpm from 145.2 produces exactly the rateDistribution failure', () => {
  // Build 15 uniform windows with rawWpm = 160 (14.8 above anchor).
  const words     = 80;
  const duration  = 30.0;
  const pauseSec  = 5.0;
  const artic     = (words * 60) / (duration - pauseSec); // = 192.0

  const trainRows: VerifyRow[] = Array.from({ length: 15 }, (_, i) => {
    const isPrefixed = i < 9;  // 9/15 = 60 %
    const prefix = isPrefixed ? '(measured, unhurried pace)' : '';
    const text = makeText(words, prefix);
    return {
      audio:            `/srv/src/tts-pacelab/c8/data/wavs/narrator_wA${String(i).padStart(2,'0')}.wav`,
      text,
      duration,
      startS:           i * 35,
      endS:             i * 35 + duration,
      alignedWords:     textToAlignedWords(text),
      interiorPauseSec: pauseSec,
      articulationWpm:  artic,
    };
  });

  const badInput: VerifyInput = {
    trainRows,
    valRows: makeGoodInput().valRows,
    sourcePauseSec: 83.0,  // 75/83 = 90.4 %  PASS for pause retention
    valRegion: VAL_REGION,
  };

  const report: VerifyReport = verifyCorpus(badInput);

  assert.equal(report.checks.rateDistribution.ok, false,
    'rateDistribution check must fail when corpus mean wpm > 3 from 145.2');

  assert.equal(report.checks.lengthHistogram.ok,  true,  'lengthHistogram must pass');
  assert.equal(report.checks.pauseRetention.ok,   true,  'pauseRetention must pass');
  assert.equal(report.checks.prefixCoverage.ok,   true,  'prefixCoverage must pass');
  assert.equal(report.checks.verbatimAudit.ok,    true,  'verbatimAudit must pass');
  assert.equal(report.checks.tokenCap.ok,         true,  'tokenCap must pass');
  assert.equal(report.checks.valOverlap.ok,       true,  'valOverlap must pass');

  assert.equal(report.passed, false);
});

// ---------------------------------------------------------------------------
// T4 - prefix coverage: 50 % prefixed (below 58 %)
//
// Good corpus: 9/15 = 60 %.  Replace with 7/15 = 46.7 %.
// Only the first 7 rows are prefixed; the remaining 8 are bare.
//
// Other attributes are unchanged ("good" window design).
// Rate mean: same good windows (different tercile composition but mean stable).
// Pause retention: same 15 * 7.5 = 112.5 s; sourcePauseSec = 125 -> 90.0 % PASS.
// ---------------------------------------------------------------------------

test('T4: prefix coverage - 50 % prefixed (below 58 %) produces exactly the prefixCoverage failure', () => {
  const input = makeGoodInput();

  // Re-label rows: first 7 prefixed, rest bare.  Keep window geometry intact.
  const trainRows = input.trainRows.map((row: VerifyRow, i: number) => {
    const isPrefixed = i < 7;   // 7/15 = 46.7 %  < PREFIX_LO = 58 %
    const baseText = textToAlignedWords(row.text).join(' ');
    const text = isPrefixed ? '(measured, unhurried pace)' + baseText : baseText;
    return { ...row, text, alignedWords: textToAlignedWords(text) };
  });

  const badInput: VerifyInput = { ...input, trainRows };
  const report: VerifyReport = verifyCorpus(badInput);

  assert.equal(report.checks.prefixCoverage.ok, false,
    'prefixCoverage check must fail when coverage is 50 %');

  assert.equal(report.checks.lengthHistogram.ok,  true,  'lengthHistogram must pass');
  assert.equal(report.checks.pauseRetention.ok,   true,  'pauseRetention must pass');
  assert.equal(report.checks.rateDistribution.ok, true,  'rateDistribution must pass');
  assert.equal(report.checks.verbatimAudit.ok,    true,  'verbatimAudit must pass');
  assert.equal(report.checks.tokenCap.ok,         true,  'tokenCap must pass');
  assert.equal(report.checks.valOverlap.ok,       true,  'valOverlap must pass');

  assert.equal(report.passed, false);
});

// ---------------------------------------------------------------------------
// T5 - verbatim mismatch: one window's normalized text words differ from alignedWords
//
// Take the good corpus; mutate one row so its alignedWords contains a word not
// present in the stripped text.
//
// Row 0 text (72 mid words) -> alignedWords is 72 words.  Replace alignedWords[5]
// with 'MISMATCH' (uppercase, cannot appear in makeText output which is lowercase).
//
// Other checks pass because the row's other attributes (duration, wpm, prefix,
// token count, window position) are unchanged.
// ---------------------------------------------------------------------------

test('T5: verbatim mismatch - one window has wrong alignedWords produces exactly the verbatimAudit failure', () => {
  const input = makeGoodInput();

  const trainRows = input.trainRows.map((row: VerifyRow, i: number) => {
    if (i !== 0) return row;
    const badAligned = [...(row.alignedWords ?? [])];
    badAligned[5] = 'MISMATCH';  // uppercase -> cannot match any lowercase text word
    return { ...row, alignedWords: badAligned };
  });

  const badInput: VerifyInput = { ...input, trainRows };
  const report: VerifyReport = verifyCorpus(badInput);

  assert.equal(report.checks.verbatimAudit.ok, false,
    'verbatimAudit check must fail when alignedWords differs from text words');

  assert.equal(report.checks.lengthHistogram.ok,  true,  'lengthHistogram must pass');
  assert.equal(report.checks.pauseRetention.ok,   true,  'pauseRetention must pass');
  assert.equal(report.checks.rateDistribution.ok, true,  'rateDistribution must pass');
  assert.equal(report.checks.prefixCoverage.ok,   true,  'prefixCoverage must pass');
  assert.equal(report.checks.tokenCap.ok,         true,  'tokenCap must pass');
  assert.equal(report.checks.valOverlap.ok,       true,  'valOverlap must pass');

  assert.equal(report.passed, false);
});

// ---------------------------------------------------------------------------
// T6 - token cap: one row exceeds 2048 estimated tokens
//
// Token formula: textWords + duration * PATCHES_PER_SEC + 2 [+ 2 if ref_audio]
//                = textWords + duration * 6.25 + 2
//
// For the bad row, set duration = 330 s:
//   tokens = 72 + 330 * 6.25 + 2 = 72 + 2062.5 + 2 = 2136.5 -> ceil = 2137 > 2048 FAIL
//
// Keep length within [15, 60] s to avoid triggering lengthHistogram failure?
// A 330 s duration IS outside [15, 60] -> lengthHistogram would also fail!
//
// Alternative: keep duration in [15, 60] but bloat the text:
//   Rows: duration = 30 s -> audioTokens = 30 * 6.25 = 187.5
//   Need textWords > 2048 - 187.5 - 2 = 1858.5 -> textWords >= 1859 words
//   But that is far outside realistic speech (30 s at 6 wpm would be 3 words).
//   The "textWords" here is an estimate of text TOKENS; at ~1.2 tokens/word for
//   English, 1859 text tokens = ~1549 words.  Still unrealistic.
//
// The plan check is "estimated tokens (text_len + duration * 6.25 + 2)".  Re-reading
// the formula: text_len = len(text) (CHARACTER count), not word count.  That makes
// the token estimate = charCount + audioPatchCount + overhead.  With charCount for
// a 72-word text ~= 72 * 5 chars/word = 360 chars, and audioPatchCount = 187.5,
// total ~= 549 << 2048.  To exceed 2048 with a 30 s window: charCount > 1858.5
// -> text must be > 1859 characters while duration = 30 s.
//
// A 1860-character text with duration = 30 s has rawWpm = (1860/5words/char)*60/30
// ~= 744 wpm -> far outside rate band.  So the rate check would also fail.
//
// Conclusion: using character-based text_len makes it impossible to fail only the
// token cap without also failing either length-histogram (via long duration) or
// rate-distribution (via bloated text).  The verifier MUST use word-count as the
// text token estimate (reasonable approximation of LLM tokenizer output for short
// English text).
//
// With word-count text_len:
//   normal row: 72 words + 187.5 patches + 2 = 261.5 tokens OK
//   To exceed 2048 with duration = 30 s: wordCount > 2048 - 187.5 - 2 = 1858.5
//   -> still unrealistic.
//
// The only realistic way to exceed 2048 is through audio duration.  And that
// ALSO triggers the length-histogram check (duration > 60 s).
//
// Resolution: the verifier applies checks INDEPENDENTLY.  A row with duration=330 s
// fails BOTH lengthHistogram and tokenCap.  To produce "exactly the tokenCap failure",
// the bad row must have duration just above the token cap threshold but within window
// length bounds - which is mathematically impossible given WIN_MAX_S = 60 s yields
// only 375 audio patches.
//
// Re-read the plan: "6. Token cap: estimated tokens (text_len + duration * 6.25 + 2,
// +2 if ref) <= 2048 for every row - nothing silently filtered by the trainer
// (:150-156 prints filtered counts; the check makes it zero by construction)."
//
// The check guards against the TRAINER silently dropping rows.  With 60 s windows
// at 6.25 patches/s = 375 audio patches + ~100 text tokens + 2 = 477 tokens, the
// check is not naturally triggerable for valid windows.  But a SHORT clip with a
// very long ref_audio duration is also not an issue.
//
// For the test to be useful, the fixture must use an artificially constructed row
// whose token ESTIMATE exceeds 2048.  The simplest way: duration = 325 s (large
// but fits if windowSpec is relaxed for this row, and lengthHistogram checks only
// the WINDOW rows, not rows that lack startS/endS window metadata).
//
// Design: the bad row has NO startS/endS (short-clip row, not a window row).
// The lengthHistogram check applies only to rows that have window metadata.
// The tokenCap check applies to ALL rows.
// A short-clip row with duration = 325 s:
//   tokens = textWords + 325 * 6.25 + 2 = 72 + 2031.25 + 2 = 2105.25 -> 2106 > 2048 FAIL
//
// Rate check: rawWpm = 72 * 60 / 325 = 13.3 wpm -> well outside +-3 of 145.2!
//
// Need to find a duration and word-count such that:
//   (a) token estimate > 2048
//   (b) rawWpm close to 145.2 (within +-3)
//
// From (b): words = 145.2 * duration / 60
// From (a): words + duration * 6.25 + 2 > 2048
//   145.2 * duration / 60 + 6.25 * duration > 2046
//   duration * (145.2/60 + 6.25) > 2046
//   duration * (2.42 + 6.25) > 2046
//   duration * 8.67 > 2046
//   duration > 236.0 s
//
// Use duration = 240 s, words = round(145.2 * 240 / 60) = round(580.8) = 581:
//   rawWpm = 581 * 60 / 240 = 145.25 wpm; |145.25 - 145.2| = 0.05 < 3  PASS
//   tokens = 581 + 240 * 6.25 + 2 = 581 + 1500 + 2 = 2083 > 2048  FAIL (token cap)
//
// Length histogram: 240 s row has no window metadata (startS/endS absent),
// so the length histogram check is not applied to it.  PASS.
//
// Pause retention: this row has no interiorPauseSec (short-clip row), so it does
// not contribute to the pause sum.  The 14 good windows still provide 14*7.5=105 s
// interior pause; sourcePauseSec = 125 s -> 105/125 = 84 % < 90 % FAIL!
//
// Fix: adjust sourcePauseSec so the 14 good windows still pass:
//   pauseSum = 14 * 7.5 = 105 s; sourcePauseSec = 105 / 0.90 = 116.7 -> use 116.0
//   105/116 = 90.5 % PASS
// ---------------------------------------------------------------------------

test('T6: token cap - one row exceeds 2048 estimated tokens produces exactly the tokenCap failure', () => {
  const goodInput = makeGoodInput();

  // Build the corpus with 14 good windows + one no-window row with huge duration.
  const OVER_DURATION = 240.0;  // seconds
  const overWords     = Math.round(ANCHOR_RAW_WPM * OVER_DURATION / 60);  // 581
  // tokens = overWords + OVER_DURATION * PATCHES_PER_SEC + 2
  //        = 581 + 1500 + 2 = 2083 > TOKEN_CAP  FAIL

  const bigRow: VerifyRow = {
    audio:    'data/narrator-ft/wavs/narrator_big.wav',
    text:     makeText(overWords),
    duration: OVER_DURATION,
    // No startS/endS -> not a window row -> length-histogram does not apply.
  };

  const trainRows = [...goodInput.trainRows.slice(0, 14), bigRow];

  // pauseSum from 14 good windows = 14 * 7.5 = 105 s
  // sourcePauseSec = 116 -> 105/116 = 90.5 %  PASS
  const badInput: VerifyInput = {
    ...goodInput,
    trainRows,
    sourcePauseSec: 116.0,
  };

  const report: VerifyReport = verifyCorpus(badInput);

  assert.equal(report.checks.tokenCap.ok, false,
    'tokenCap check must fail when a row exceeds 2048 estimated tokens');

  assert.equal(report.checks.lengthHistogram.ok,  true,  'lengthHistogram must pass');
  assert.equal(report.checks.pauseRetention.ok,   true,  'pauseRetention must pass');
  assert.equal(report.checks.rateDistribution.ok, true,  'rateDistribution must pass');
  assert.equal(report.checks.prefixCoverage.ok,   true,  'prefixCoverage must pass');
  assert.equal(report.checks.verbatimAudit.ok,    true,  'verbatimAudit must pass');
  assert.equal(report.checks.valOverlap.ok,       true,  'valOverlap must pass');

  assert.equal(report.passed, false);
});

// ---------------------------------------------------------------------------
// T7 - val overlap: one train window overlaps the reserved val region [500, 600)
//
// Take the good corpus; add one train window that spans [550, 580) - entirely
// inside the val region.
//
// The new window has good attributes (rate, length, pauses, text, tokens).
// pauseSum = 15*7.5 + 7.5 = 120 s; sourcePauseSec = 120 / 0.90 = 133.3 -> use 133.0
//   120/133 = 90.2 %  PASS
// rate: 16th window at 144 wpm -> mean still ~144  PASS
// length: 30 s in [15, 60]  PASS
// prefixCoverage: 9/16 = 56.25 % < 58 %  FAIL!  Need to prefix 10 rows.
//   Reset: keep 9 prefixed from good windows + 1 prefixed new window = 10/16 = 62.5 % > 62 %
//   Use 9 prefixed from old + 1 bare new = 9/16 = 56.25 % -> FAIL!
//
// Adding the window changes coverage because prefix-count stays 9 but total
// increases from 15 to 16.  9/16 = 56.25 % < 58 % -> coverage ALSO fails.
//
// Fix: when adding the extra window, also add one more prefixed row (10/16 = 62.5 %?
// no: 62.5 > 62.0 -> FAIL).  11/16 = 68.75 % > 62 % -> FAIL.
//
// The val-overlap corpus cannot have a round coverage fraction close to 60 % when
// adding one window.  Resolution: fix coverage by pre-adjusting the good corpus
// to 14 windows (not 15) with 9 prefixed = 9/14 = 64.3 % > 62 % -> FAIL.
//
// Alternative: use a corpus where the val-overlap window is in addition to the
// 15-window good corpus AND also adjust one existing row to be prefixed so total
// = 10/16 = 62.5 %? Still fails.
//
// Cleanest approach: use a separate 15-row corpus where coverage = 9/15 = 60 %,
// then place one of those 15 train windows to overlap the val region.
// This is exactly the good corpus with one window moved into [500, 600).
//
// Effect on other checks:
//   - The moved window is still 30 s, good attributes -> other checks unaffected.
//   - sourcePauseSec = 125 (unchanged from good corpus) -> pauseSum = 15*7.5 = 112.5
//     -> 112.5/125 = 90 % PASS.
// ---------------------------------------------------------------------------

test('T7: val overlap - one train window overlaps val region produces exactly the valOverlap failure', () => {
  const input = makeGoodInput();

  // Move train row 14 (last row) to overlap VAL_REGION [500, 600).
  // Window [550, 580) overlaps [500, 600) because 550 < 600 AND 580 > 500.
  const trainRows = input.trainRows.map((row: VerifyRow, i: number) => {
    if (i !== 14) return row;
    return { ...row, startS: 550, endS: 580 };  // inside VAL_REGION
  });

  const badInput: VerifyInput = { ...input, trainRows };
  const report: VerifyReport = verifyCorpus(badInput);

  assert.equal(report.checks.valOverlap.ok, false,
    'valOverlap check must fail when a train window overlaps the val region');

  assert.equal(report.checks.lengthHistogram.ok,  true,  'lengthHistogram must pass');
  assert.equal(report.checks.pauseRetention.ok,   true,  'pauseRetention must pass');
  assert.equal(report.checks.rateDistribution.ok, true,  'rateDistribution must pass');
  assert.equal(report.checks.prefixCoverage.ok,   true,  'prefixCoverage must pass');
  assert.equal(report.checks.verbatimAudit.ok,    true,  'verbatimAudit must pass');
  assert.equal(report.checks.tokenCap.ok,         true,  'tokenCap must pass');

  assert.equal(report.passed, false);
});

// ---------------------------------------------------------------------------
// T8 - all-good corpus passes all seven checks
// ---------------------------------------------------------------------------

test('T8: all-good corpus passes all seven checks and report.passed is true', () => {
  const input = makeGoodInput();
  const report: VerifyReport = verifyCorpus(input);

  assert.equal(report.checks.lengthHistogram.ok,  true, 'lengthHistogram must pass');
  assert.equal(report.checks.pauseRetention.ok,   true, 'pauseRetention must pass');
  assert.equal(report.checks.rateDistribution.ok, true, 'rateDistribution must pass');
  assert.equal(report.checks.prefixCoverage.ok,   true, 'prefixCoverage must pass');
  assert.equal(report.checks.verbatimAudit.ok,    true, 'verbatimAudit must pass');
  assert.equal(report.checks.tokenCap.ok,         true, 'tokenCap must pass');
  assert.equal(report.checks.valOverlap.ok,       true, 'valOverlap must pass');

  assert.equal(report.passed, true, 'report.passed must be true for an all-good corpus');
});

// ---------------------------------------------------------------------------
// T9 - report sections are populated on pass
//
// The all-good corpus must emit a VerifyReport whose three sections contain
// meaningful (non-null, non-empty) computed statistics.
//
// windowStats:
//   count    = 15 (all train long windows have startS/endS)
//   minLenS  = 30.0
//   maxLenS  = 30.0
//   meanLenS = 30.0 (in [24, 36])
//
// rateDistribution:
//   corpusMeanWpm != 0 and close to 144.67
//   deltaFromAnchor >= 0 (absolute delta) and < 3.0
//   longWindowMeanArticWpm != 0 and close to 192.9
//
// prefixCoverage:
//   totalRows    = 15
//   prefixedRows = 9
//   fraction     in [0.58, 0.62]
//   byTercile has entries for 'slow', 'mid', 'fast' with fraction ~0.60
// ---------------------------------------------------------------------------

test('T9: report sections windowStats, rateDistribution, prefixCoverage are populated on pass', () => {
  const input  = makeGoodInput();
  const report: VerifyReport = verifyCorpus(input);

  // windowStats
  const ws = report.windowStats;
  assert.ok(ws !== null && ws !== undefined, 'windowStats must be present');
  assert.strictEqual(ws.count, 15, 'windowStats.count must be 15 (15 train windows)');
  assert.ok(
    Math.abs(ws.minLenS - 30.0) < 0.01,
    `windowStats.minLenS must be ~30.0; got ${ws.minLenS}`,
  );
  assert.ok(
    Math.abs(ws.maxLenS - 30.0) < 0.01,
    `windowStats.maxLenS must be ~30.0; got ${ws.maxLenS}`,
  );
  assert.ok(
    ws.meanLenS >= WIN_MEAN_LO && ws.meanLenS <= WIN_MEAN_HI,
    `windowStats.meanLenS ${ws.meanLenS} must be in [${WIN_MEAN_LO}, ${WIN_MEAN_HI}]`,
  );

  // rateDistribution
  const rd = report.rateDistribution;
  assert.ok(rd !== null && rd !== undefined, 'rateDistribution must be present');
  assert.ok(
    rd.corpusMeanWpm > 0,
    `rateDistribution.corpusMeanWpm must be > 0; got ${rd.corpusMeanWpm}`,
  );
  assert.ok(
    Math.abs(rd.corpusMeanWpm - ANCHOR_RAW_WPM) < RATE_TOL,
    `rateDistribution.corpusMeanWpm ${rd.corpusMeanWpm} must be within ` +
    `${RATE_TOL} wpm of anchor ${ANCHOR_RAW_WPM}`,
  );
  assert.ok(
    rd.deltaFromAnchor >= 0,
    `rateDistribution.deltaFromAnchor must be non-negative; got ${rd.deltaFromAnchor}`,
  );
  assert.ok(
    rd.longWindowMeanArticWpm > 0,
    `rateDistribution.longWindowMeanArticWpm must be > 0`,
  );
  assert.ok(
    Math.abs(rd.longWindowMeanArticWpm - ANCHOR_ARTIC_WPM) < ARTIC_TOL,
    `rateDistribution.longWindowMeanArticWpm ${rd.longWindowMeanArticWpm} must be ` +
    `within ${ARTIC_TOL} wpm of ${ANCHOR_ARTIC_WPM}`,
  );

  // prefixCoverage
  const pc = report.prefixCoverage;
  assert.ok(pc !== null && pc !== undefined, 'prefixCoverage must be present');
  assert.strictEqual(pc.totalRows,    15, 'prefixCoverage.totalRows must be 15');
  assert.strictEqual(pc.prefixedRows,  9, 'prefixCoverage.prefixedRows must be 9');
  assert.ok(
    pc.fraction >= PREFIX_LO && pc.fraction <= PREFIX_HI,
    `prefixCoverage.fraction ${pc.fraction} must be in [${PREFIX_LO}, ${PREFIX_HI}]`,
  );

  // byTercile must have entries for each populated tercile
  const bt = pc.byTercile;
  assert.ok(bt !== null && bt !== undefined, 'prefixCoverage.byTercile must be present');

  for (const key of ['slow', 'mid', 'fast'] as const) {
    const entry = bt[key];
    assert.ok(entry !== undefined, `byTercile must have entry for tercile '${key}'`);
    assert.strictEqual(entry.total, 5, `byTercile.${key}.total must be 5`);
    assert.strictEqual(entry.prefixed, 3, `byTercile.${key}.prefixed must be 3`);
    const frac = entry.prefixed / entry.total;
    assert.ok(
      frac >= PREFIX_LO && frac <= PREFIX_HI,
      `byTercile.${key} fraction ${frac} must be in [${PREFIX_LO}, ${PREFIX_HI}]`,
    );
  }
});
