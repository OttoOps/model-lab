/**
 * TDD RED - c8, angle a2-cutter.
 *
 * Tests: scripts/lib/c8-cutter.mts
 * (absent - all tests FAIL with TS2307 / MODULE_NOT_FOUND until the lib is written).
 *
 * Coverage:
 *   T1 - every internal window boundary lies inside a gap >= gapThreshS
 *   T2 - all window lengths within [minLenS, maxLenS]
 *   T3 - edge pad 0.35-0.55s per side at every internal boundary
 *   T4 - adjacent windows are contiguous (no source sample lost; slice-index arithmetic)
 *   T5 - pass-B offset produces overlapping, distinct windows
 *   T6 - >60s gap-free stretch throws with a descriptive error
 *   T7 - reserved val region never intersected by any returned window
 *
 * Fixture: a fabricated 130.0 s timeline with 7 speech clusters separated by
 * 6 gaps of exactly 0.90 s each (SR = 16 000).  All expected values are
 * hand-computed in the comments.  No audio I/O, no disk reads, no GPU.
 *
 * Run: npx tsc && node --test scripts/c8-cutter.test.mjs
 */
import test from 'node:test';
import assert from 'node:assert/strict';

// These imports fail (TS2307 / MODULE_NOT_FOUND) until c8-cutter.mts is written.
import {
  cutWindows,
  type WordStamp,
  type CutWindow,
  type CutterOpts,
} from './lib/c8-cutter.mjs';

// ---------------------------------------------------------------------------
// Fixture constants
// ---------------------------------------------------------------------------

const FIXTURE_DURATION_S = 130.0;
const FIXTURE_SR = 16_000;

//  Cluster boundaries (speech occupies [startS, endS]).
//  Gaps between adjacent clusters are all 0.90 s.
//
//  Index  startS   endS     gap to next  gap midpoint
//    0     0.50   19.00     0.90 s       19.45 s  = sample 311 200
//    1    19.90   37.20     0.90 s       37.65 s  = sample 602 400
//    2    38.10   55.80     0.90 s       56.25 s  = sample 900 000
//    3    56.70   74.50     0.90 s       74.95 s  = sample 1 199 200
//    4    75.40   93.20     0.90 s       93.65 s  = sample 1 498 400
//    5    94.10  111.90     0.90 s      112.35 s  = sample 1 797 600
//    6   112.80  128.00       -               -
const FIXTURE_CLUSTERS: ReadonlyArray<readonly [number, number]> = [
  [0.50,   19.00],
  [19.90,  37.20],
  [38.10,  55.80],
  [56.70,  74.50],
  [75.40,  93.20],
  [94.10,  111.90],
  [112.80, 128.00],
];

// Cut points = midpoints of each gap; used in T1/T3 assertions.
// Hand-computed: cut[i] = (FIXTURE_CLUSTERS[i][1] + FIXTURE_CLUSTERS[i+1][0]) / 2
//   cut[0] = (19.00 + 19.90) / 2 = 19.45
//   cut[1] = (37.20 + 38.10) / 2 = 37.65
//   cut[2] = (55.80 + 56.70) / 2 = 56.25
//   cut[3] = (74.50 + 75.40) / 2 = 74.95
//   cut[4] = (93.20 + 94.10) / 2 = 93.65
//   cut[5] = (111.90 + 112.80) / 2 = 112.35
const FIXTURE_CUTS_S: ReadonlyArray<number> = FIXTURE_CLUSTERS.slice(0, -1).map(
  (_, i) => (FIXTURE_CLUSTERS[i][1] + FIXTURE_CLUSTERS[i + 1][0]) / 2,
);

// Default options used for all pass-A tests.
const FIXTURE_OPTS: CutterOpts = {
  minLenS:    15.0,
  maxLenS:    60.0,
  edgePadS:   0.45,  // midpoint of [0.35, 0.55]
  gapThreshS: 0.60,  // gaps are 0.90 s > 0.60 s; all 6 are valid cut locations
  sr:         FIXTURE_SR,
};

// Pass-B offset: 9.5 s places B_W0 = [9.5, 37.65) overlap with A_W0/A_W1.
const PASS_B_OFFSET_S = 9.5;

// Val region used in T7 - spans the interior of C2 through C3 speech.
// Expected exclusions: A_W2=[37.65,56.25) and A_W3=[56.25,74.95) both overlap.
const VAL_REGION = { startS: 45.0, endS: 65.0 } as const;

// ---------------------------------------------------------------------------
// Fixture builder
// ---------------------------------------------------------------------------

/**
 * Returns a sorted WordStamp array with two words per cluster:
 *   - one at the cluster start (word lasts WORD_DUR seconds)
 *   - one ending at the cluster end  (word lasts WORD_DUR seconds)
 * Word duration (0.20 s) is well below the 0.90 s gaps, so all gap boundaries
 * are visible to the cutter.
 */
function makeFixtureTimeline(): WordStamp[] {
  const WORD_DUR = 0.20;
  const words: WordStamp[] = [];
  for (let ci = 0; ci < FIXTURE_CLUSTERS.length; ci++) {
    const [s, e] = FIXTURE_CLUSTERS[ci];
    words.push({ word: `c${ci}a`, start: s,           end: s + WORD_DUR });
    words.push({ word: `c${ci}b`, start: e - WORD_DUR, end: e           });
  }
  return words.sort((a, b) => a.start - b.start);
}

/**
 * Returns a timeline where every inter-word gap is 0.30 s (< gapThreshS=0.60),
 * creating a >60 s contiguous stretch with no valid cut point.
 * Words run from 0.50 to 72.0 s at 2.0 s spacing, each 1.70 s long.
 */
function makeGapFreeTimeline(): WordStamp[] {
  const STEP     = 2.0;
  const WORD_DUR = 1.70;   // gap = STEP - WORD_DUR = 0.30 s < 0.60
  const words: WordStamp[] = [];
  let wi = 0;
  for (let t = 0.50; t < 72.0; t += STEP) {
    words.push({ word: `gf${wi++}`, start: t, end: Math.min(t + WORD_DUR, 72.0) });
  }
  return words;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/** Last word-end before (or at) cutS. */
function prevWordEnd(timeline: WordStamp[], cutS: number): number {
  const ends = timeline.filter(w => w.end <= cutS + 1e-9).map(w => w.end);
  return Math.max(...ends);
}

/** First word-start at or after cutS. */
function nextWordStart(timeline: WordStamp[], cutS: number): number {
  const starts = timeline.filter(w => w.start >= cutS - 1e-9).map(w => w.start);
  return Math.min(...starts);
}

// ---------------------------------------------------------------------------
// T1 - every internal window boundary lies inside a gap >= gapThreshS
// ---------------------------------------------------------------------------
//
// Hand-verification:
//   Internal boundaries are the 6 FIXTURE_CUTS_S midpoints (19.45 .. 112.35).
//   For each cut C, the gap = (nextWordStart - prevWordEnd) = 0.90 s >= gapThreshS=0.60. ✓
//
test('T1: every internal boundary lies inside a gap >= gapThreshS', () => {
  const timeline = makeFixtureTimeline();
  const windows: CutWindow[] = cutWindows(timeline, FIXTURE_DURATION_S, FIXTURE_OPTS);

  // Sort so that adjacent entries share a boundary.
  const sorted = [...windows].sort((a, b) => a.startS - b.startS);

  assert.ok(sorted.length >= 2, 'fixture should produce at least 2 windows');

  for (let i = 0; i < sorted.length - 1; i++) {
    const cutS = sorted[i].endS;

    const pw = prevWordEnd(timeline, cutS);
    const nw = nextWordStart(timeline, cutS);

    assert.ok(
      isFinite(pw),
      `cut at ${cutS.toFixed(4)}: no word found before the boundary`,
    );
    assert.ok(
      isFinite(nw),
      `cut at ${cutS.toFixed(4)}: no word found after the boundary`,
    );

    const gapLen = nw - pw;
    assert.ok(
      gapLen >= (FIXTURE_OPTS.gapThreshS ?? 0),
      `boundary at ${cutS.toFixed(4)}s: gap=${gapLen.toFixed(4)}s < ` +
      `gapThreshS=${FIXTURE_OPTS.gapThreshS} (prevWordEnd=${pw}, nextWordStart=${nw})`,
    );
  }
});

// ---------------------------------------------------------------------------
// T2 - all window lengths within [minLenS, maxLenS]
// ---------------------------------------------------------------------------
//
// Hand-verification (pass-A windows, FIXTURE_CLUSTERS + midpoint cuts):
//   W0: 19.45 s   W1: 18.20 s   W2: 18.60 s   W3: 18.70 s
//   W4: 18.70 s   W5: 18.70 s   W6: 17.65 s
//   All in [15.0, 60.0]. ✓
//
test('T2: all window lengths are within [minLenS, maxLenS]', () => {
  const timeline = makeFixtureTimeline();
  const windows: CutWindow[] = cutWindows(timeline, FIXTURE_DURATION_S, FIXTURE_OPTS);

  assert.ok(windows.length > 0, 'expected at least one window from the fixture');

  const { minLenS = 15.0, maxLenS = 60.0 } = FIXTURE_OPTS;

  for (const w of windows) {
    const lenS = w.endS - w.startS;
    assert.ok(
      lenS >= minLenS,
      `window [${w.startS.toFixed(3)}, ${w.endS.toFixed(3)}): ` +
      `len=${lenS.toFixed(3)}s < minLenS=${minLenS}`,
    );
    assert.ok(
      lenS <= maxLenS,
      `window [${w.startS.toFixed(3)}, ${w.endS.toFixed(3)}): ` +
      `len=${lenS.toFixed(3)}s > maxLenS=${maxLenS}`,
    );
  }
});

// ---------------------------------------------------------------------------
// T3 - edge pad 0.35-0.55 s per side at every internal boundary
// ---------------------------------------------------------------------------
//
// For cut C = midpoint of a 0.90 s gap:
//   leftPad  = C - prevWordEnd  = C - (C - 0.45) = 0.45 s in [0.35, 0.55] ✓
//   rightPad = nextWordStart - C = (C + 0.45) - C = 0.45 s in [0.35, 0.55] ✓
//
// This test only checks internal boundaries (between adjacent windows), NOT the
// recording-start edge of W0 or the recording-end edge of W_last.
//
test('T3: edge pad is 0.35-0.55 s per side at every internal boundary', () => {
  const timeline = makeFixtureTimeline();
  const windows: CutWindow[] = cutWindows(timeline, FIXTURE_DURATION_S, FIXTURE_OPTS);
  const sorted = [...windows].sort((a, b) => a.startS - b.startS);

  for (let i = 0; i < sorted.length - 1; i++) {
    const cutS = sorted[i].endS;  // = sorted[i+1].startS

    const pw = prevWordEnd(timeline, cutS);
    const nw = nextWordStart(timeline, cutS);

    const leftPad  = cutS - pw;
    const rightPad = nw - cutS;

    assert.ok(
      leftPad >= 0.35,
      `boundary ${i} at ${cutS.toFixed(4)}s: leftPad=${leftPad.toFixed(4)}s < 0.35`,
    );
    assert.ok(
      leftPad <= 0.55,
      `boundary ${i} at ${cutS.toFixed(4)}s: leftPad=${leftPad.toFixed(4)}s > 0.55`,
    );
    assert.ok(
      rightPad >= 0.35,
      `boundary ${i} at ${cutS.toFixed(4)}s: rightPad=${rightPad.toFixed(4)}s < 0.35`,
    );
    assert.ok(
      rightPad <= 0.55,
      `boundary ${i} at ${cutS.toFixed(4)}s: rightPad=${rightPad.toFixed(4)}s > 0.55`,
    );
  }
});

// ---------------------------------------------------------------------------
// T4 - no source sample lost between adjacent windows (slice-index arithmetic)
// ---------------------------------------------------------------------------
//
// For pass-A windows (no val region), windows tile the recording as
// source[startSample:endSample] slices.  For each consecutive pair:
//   W[i].endSample == W[i+1].startSample  (no gap, no overlap).
//
// Hand-verification of sample boundaries for the fixture (cut = midpoint * SR):
//   W0 [0, 311200)     W1 [311200, 602400)   W2 [602400, 900000)
//   W3 [900000, 1199200)  W4 [1199200, 1498400)  W5 [1498400, 1797600)
//   W6 [1797600, 2080000)
//
test('T4: adjacent windows are contiguous - no source sample is lost', () => {
  const timeline = makeFixtureTimeline();
  const windows: CutWindow[] = cutWindows(timeline, FIXTURE_DURATION_S, FIXTURE_OPTS);

  const sorted = [...windows].sort((a, b) => a.startSample - b.startSample);

  assert.ok(sorted.length >= 2, 'need >= 2 windows to verify adjacency');

  for (let i = 0; i < sorted.length - 1; i++) {
    assert.strictEqual(
      sorted[i + 1].startSample,
      sorted[i].endSample,
      `window ${i} endSample=${sorted[i].endSample} != ` +
      `window ${i + 1} startSample=${sorted[i + 1].startSample} ` +
      `(gap of ${sorted[i + 1].startSample - sorted[i].endSample} samples)`,
    );
  }

  // Coverage: windows must collectively span all speech.
  // First window starts no later than first-word boundary.
  const firstWordStartSample = Math.round(FIXTURE_CLUSTERS[0][0] * FIXTURE_SR);
  assert.ok(
    sorted[0].startSample <= firstWordStartSample,
    `first window starts at sample ${sorted[0].startSample} > ` +
    `first word at ${firstWordStartSample}`,
  );

  // Last window ends no earlier than last-word boundary.
  const lastCluster = FIXTURE_CLUSTERS[FIXTURE_CLUSTERS.length - 1];
  const lastWordEndSample = Math.round(lastCluster[1] * FIXTURE_SR);
  assert.ok(
    sorted[sorted.length - 1].endSample >= lastWordEndSample,
    `last window ends at sample ${sorted[sorted.length - 1].endSample} < ` +
    `last word at ${lastWordEndSample}`,
  );
});

// ---------------------------------------------------------------------------
// T5 - pass-B offset produces overlapping, distinct windows
// ---------------------------------------------------------------------------
//
// passBOffsetS=9.5 s makes B_W0 start at 9.5 s, in the middle of cluster C0
// (speech 0.5-19.0 s).  The first valid cut for B_W0 falls in [9.5+15, 9.5+60]
// = [24.5, 69.5] s; the first gap midpoint in that range is 37.65 s.
//
// B_W0 = [9.5, 37.65) s, len = 28.15 s  - within [15, 60] ✓
// Overlap with A_W0 = [0, ~19.45): share [9.5, ~19.45) ✓
// Overlap with A_W1 = [~19.45, 37.65): share [~19.45, 37.65) ✓
// Distinct from A_W0 (endS differs: ~37.65 vs ~19.45) ✓
// Distinct from A_W1 (startS differs: 9.5 vs ~19.45) ✓
//
test('T5: pass-B offset yields overlapping distinct windows', () => {
  const timeline = makeFixtureTimeline();

  const passA: CutWindow[] = cutWindows(
    timeline, FIXTURE_DURATION_S, { ...FIXTURE_OPTS, passBOffsetS: 0 },
  );
  const passB: CutWindow[] = cutWindows(
    timeline, FIXTURE_DURATION_S, { ...FIXTURE_OPTS, passBOffsetS: PASS_B_OFFSET_S },
  );

  const sortedA = [...passA].sort((a, b) => a.startS - b.startS);
  const sortedB = [...passB].sort((a, b) => a.startS - b.startS);

  assert.ok(sortedB.length >= 1, 'pass-B must produce at least one window');

  // B's first window must start at (or within one sample of) the offset.
  const b0 = sortedB[0];
  assert.ok(
    Math.abs(b0.startS - PASS_B_OFFSET_S) <= 1 / FIXTURE_SR + 1e-9,
    `pass-B first window startS=${b0.startS.toFixed(6)} != ` +
    `passBOffsetS=${PASS_B_OFFSET_S} (delta > 1 sample)`,
  );

  // B[0] must overlap with at least one pass-A window.
  const overlapsA = sortedA.some(a => b0.startS < a.endS && b0.endS > a.startS);
  assert.ok(
    overlapsA,
    `pass-B W0 [${b0.startS.toFixed(3)}, ${b0.endS.toFixed(3)}) ` +
    `does not overlap any pass-A window`,
  );

  // B[0] must be distinct from every pass-A window.
  const identicalToA = sortedA.some(
    a => Math.abs(a.startS - b0.startS) < 1e-9 && Math.abs(a.endS - b0.endS) < 1e-9,
  );
  assert.ok(
    !identicalToA,
    `pass-B W0 [${b0.startS.toFixed(3)}, ${b0.endS.toFixed(3)}) ` +
    `is identical to a pass-A window`,
  );
});

// ---------------------------------------------------------------------------
// T6 - >60 s gap-free stretch throws with a descriptive error
// ---------------------------------------------------------------------------
//
// Timeline: words every 2.0 s from 0.50 to 72.0 s, each 1.70 s long.
//   Inter-word gap = 0.30 s < gapThreshS=0.60.
//   No valid cut point exists in the first 60 s -> the algorithm cannot
//   close a window within maxLenS=60 s and must throw.
//
test('T6: >60 s gap-free stretch throws with a descriptive error', () => {
  const timeline = makeGapFreeTimeline();

  assert.throws(
    () => cutWindows(timeline, 75.0, { ...FIXTURE_OPTS, gapThreshS: 0.60 }),
    (err: unknown) => {
      assert.ok(err instanceof Error, `expected Error, got ${typeof err}`);
      assert.match(
        err.message,
        /gap|60|window|maxLen/i,
        `error message should mention gap, 60, window, or maxLen; got: "${err.message}"`,
      );
      return true;
    },
  );
});

// ---------------------------------------------------------------------------
// T7 - reserved val region never intersected by any returned window
// ---------------------------------------------------------------------------
//
// valRegion = [45.0, 65.0) s.  Using the main fixture:
//   A_W2 = [~37.65, ~56.25)  overlaps val [45.0, 65.0) -> must be excluded
//   A_W3 = [~56.25, ~74.95)  overlaps val [45.0, 65.0) -> must be excluded
//   All other windows: no overlap -> returned.
//
// Overlap predicate: window overlaps val iff startS < val.endS AND endS > val.startS.
//
test('T7: reserved val region never intersected by any returned window', () => {
  const timeline = makeFixtureTimeline();
  const windows: CutWindow[] = cutWindows(
    timeline,
    FIXTURE_DURATION_S,
    { ...FIXTURE_OPTS, valRegion: VAL_REGION },
  );

  for (const w of windows) {
    const overlaps = w.startS < VAL_REGION.endS && w.endS > VAL_REGION.startS;
    assert.ok(
      !overlaps,
      `window [${w.startS.toFixed(3)}, ${w.endS.toFixed(3)})s overlaps ` +
      `val region [${VAL_REGION.startS}, ${VAL_REGION.endS})`,
    );
  }

  // Sanity: with val region excluded some windows should still be returned.
  assert.ok(
    windows.length >= 1,
    'expected at least one window outside the val region',
  );
});
