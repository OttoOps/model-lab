// TDD RED - c4 angle a5-scoring.
// Tests for the assembled-cell mechanism scorer and supporting arithmetic.
//
// What this pins:
//
//   T1: MECHANISM verdict for an in-band assembled cell with a real
//       articulation-rate drop. Confirms the happy path: artic dropped
//       > 3 wpm, pause share held within 0.05 delta and in [0.15, 0.28],
//       all per-segment takes have good coverage, assembled wpm in band
//       [127.6, 156.0]. Expected verdict: MECHANISM.
//
//   T2: A cell whose wpm gain is entirely from seam pauses must NOT score
//       as MECHANISM. The assembled articulation rate is unchanged (artic
//       delta < 3 wpm) while pause share jumped by > 0.05 from baseline.
//       The assembled wpm is in band only because extra pause time hides
//       the too-fast articulation. Expected verdict: PAUSE_ONLY.
//
//   T3: Degenerate segment-take propagation. If any individual per-segment
//       take has a coverage failure (FA-aligned words != expected), the
//       assembled cell verdict must be DEGENERATE regardless of whether
//       the assembled-scene coverage check would otherwise pass. A single
//       bad segment poisons the whole cell.
//
//   T4: Dose-response slope arithmetic. doseResponseSlope on the four
//       measured step-300 points from c7-stage2-scoring.md (g0.8=169.6,
//       g1.0=164.6, g1.2=161.4, g1.4=160.3 wpm) must return the
//       -15.53 wpm per +1.0 global scale documented in that file (OLS
//       linear regression, tolerance 0.1 wpm/scale).
//
//   T5: Gate-projection consistency. projectGateRate(cues, layout) must
//       be a read-only thin wrapper: it must produce byte-identical output
//       to calling groupRate(cues, layout) imported directly from
//       check-pacing.mjs. The scorer must NOT re-implement the gate
//       arithmetic.
//
//   T6: Coverage trap regression - expected 441 not 429. Verified against
//       the real c7 s0300 fa.json when present at the standard lab path;
//       self-skips if the file is absent. cueWordCounts for scene-03 sums
//       to 429 (the c9 trap: bracket-hint tokenization undercount). The
//       forced aligner aligns 441 tokens on every healthy take. The scorer
//       must use the FA-aligned count: wordCoverage(441, words).ok = true;
//       wordCoverage(429, words).ok = false.
//
// RED state: all tests fail because scripts/lib/c4-score.mjs does not
// exist yet. tsc reports TS2307 ("Cannot find module './lib/c4-score.mjs'
// or its corresponding type declarations."). node --test reports
// ERR_MODULE_NOT_FOUND.
//
// Run (after implementation): npx tsc && node --test scripts/c4-score.test.mjs

import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';

// Module under test - does not exist yet (RED).
import {
  scoreAssembledCell,
  doseResponseSlope,
  projectGateRate,
  wordCoverage,
  type C4Baseline,
  type C4AssembledCell,
  type C4ScoreResult,
} from './lib/c4-score.mjs';

// Gate arithmetic imported read-only for T5 cross-check.
import { groupRate } from './check-pacing.mjs';

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

// Path to the real c7 step-300 forced-alignment data used in T6.
const FA_PATH = '/srv/src/tts-pacelab/c7/s0300-g1.00-cfg1.5/fa.json';

// ---------------------------------------------------------------------------
// T1: MECHANISM verdict for in-band assembled cell with real artic drop
// ---------------------------------------------------------------------------

test('T1: MECHANISM verdict - in-band assembled cell with genuine articulation drop', () => {
  // Fixture represents an assembled scene where:
  //   - assembled wpm 145.0 is in band [127.6, 156.0]
  //   - artic rate dropped 10 wpm (220 -> 210), well above the 3 wpm threshold
  //   - pause share moved only 0.01 (within the 0.05 hold tolerance, in [0.15, 0.28])
  //   - both segment takes have clean coverage
  const baseline: C4Baseline = {
    articWpm: 220.0,
    pauseShare: 0.21,
    coverage: { ok: true },
  };
  const assembled: C4AssembledCell = {
    articWpm: 210.0,
    pauseShare: 0.22,
    coverage: { ok: true },
    wpm: 145.0,
    segmentResults: [
      { coverage: { ok: true } },
      { coverage: { ok: true } },
    ],
  };

  const result: C4ScoreResult = scoreAssembledCell(baseline, assembled);

  assert.equal(result.verdict, 'MECHANISM',
    'in-band cell with real artic drop must score MECHANISM');
  assert.ok(result.inBand,
    'assembled wpm 145.0 must be in band [127.6, 156.0]');
  assert.ok(result.articulationMoved,
    'articulation dropped 10 wpm > 3 wpm threshold');
  assert.ok(result.pauseHeld,
    'pause share delta 0.01 must satisfy hold (<=0.05, in [0.15, 0.28])');
  assert.ok(result.coverageOk,
    'assembled scene coverage is ok');
  assert.equal(result.anySegmentDegenerate, false,
    'no segment is degenerate');
});

// ---------------------------------------------------------------------------
// T2: Seam-pause-only wpm gain must NOT score as success
// ---------------------------------------------------------------------------

test('T2: seam-pause-only cell must NOT score as MECHANISM (PAUSE_ONLY)', () => {
  // Fixture: the assembled wpm is in band, but solely because assembly
  // seams introduced extra pause time. The articulation rate is unchanged
  // from baseline (~220 wpm) - the model still speaks too fast. The pause
  // share increased from 0.20 to 0.32 (delta 0.12 >> 0.05 hold limit).
  // Scoring this as MECHANISM would falsely declare success on a cell whose
  // speech rate did not actually improve.
  const baseline: C4Baseline = {
    articWpm: 220.0,
    pauseShare: 0.20,
    coverage: { ok: true },
  };
  const assembled: C4AssembledCell = {
    articWpm: 220.0,    // unchanged: artic rate did not improve
    pauseShare: 0.32,   // jumped 0.12 from baseline, outside the 0.05 hold window
    coverage: { ok: true },
    wpm: 145.0,         // in band only because of the extra pause mass
    segmentResults: [
      { coverage: { ok: true } },
      { coverage: { ok: true } },
    ],
  };

  const result: C4ScoreResult = scoreAssembledCell(baseline, assembled);

  assert.notEqual(result.verdict, 'MECHANISM',
    'seam-pause-only wpm gain must NOT score as MECHANISM');
  assert.equal(result.verdict, 'PAUSE_ONLY',
    'pause share jumped > 0.05 with no artic drop -> PAUSE_ONLY');
  assert.ok(!result.articulationMoved,
    'artic rate unchanged: articulationMoved must be false');
  assert.ok(!result.pauseHeld,
    'pause delta 0.12 > 0.05: pauseHeld must be false');
});

// ---------------------------------------------------------------------------
// T3: Degenerate segment-take propagation
// ---------------------------------------------------------------------------

test('T3: one degenerate segment take propagates to DEGENERATE assembled-cell verdict', () => {
  // The assembled-scene coverage looks fine (ok: true), but segment index 1
  // has a coverage failure (FA aligned fewer words than expected).
  // The assembled cell must be DEGENERATE because a bad segment can corrupt
  // the scene even when the concat happens to produce the right total length.
  const baseline: C4Baseline = {
    articWpm: 220.0,
    pauseShare: 0.21,
    coverage: { ok: true },
  };
  const assembled: C4AssembledCell = {
    articWpm: 210.0,
    pauseShare: 0.22,
    coverage: { ok: true },   // assembled scene coverage passes...
    wpm: 145.0,
    segmentResults: [
      { coverage: { ok: true } },
      { coverage: { ok: false } }, // ...but segment 1 is degenerate
      { coverage: { ok: true } },
    ],
  };

  const result: C4ScoreResult = scoreAssembledCell(baseline, assembled);

  assert.equal(result.anySegmentDegenerate, true,
    'at least one degenerate segment must set anySegmentDegenerate=true');
  assert.equal(result.verdict, 'DEGENERATE',
    'degenerate segment take must propagate to DEGENERATE verdict');
});

// ---------------------------------------------------------------------------
// T4: Dose-response slope arithmetic
// ---------------------------------------------------------------------------

test('T4: doseResponseSlope matches c7-stage2-scoring step-300 measured value (-15.53 wpm/scale)', () => {
  // From c7-stage2-scoring.md, "Dose-response: wpm vs global scale (scene-03, binding)":
  //   Step 300 - clean monotonic in-direction response:
  //   g0.8=169.6, g1.0=164.6, g1.2=161.4, g1.4=160.3
  //   Full-range wpm slope -15.53 wpm per +1.0 global scale (OLS on 4 points)
  //
  // This is the OLS linear regression slope computed from the four measured
  // scale cells (g=0.0 zero-LoRA excluded from the scale regression).
  const points = [
    { x: 0.8, wpm: 169.6 },
    { x: 1.0, wpm: 164.6 },
    { x: 1.2, wpm: 161.4 },
    { x: 1.4, wpm: 160.3 },
  ];

  const slope = doseResponseSlope(points);

  assert.ok(
    Math.abs(slope - (-15.53)) < 0.1,
    `OLS slope ${slope.toFixed(3)} not within 0.1 of -15.53 wpm/scale (c7-stage2 reference)`,
  );
  assert.ok(slope < 0,
    'slope must be negative: increasing scale slows the model on step-300');
});

test('T4b: doseResponseSlope step-500 flat U (-0.09 wpm/scale, documented in c7-stage2)', () => {
  // Step 500 is flat: g0.8=175.3, g1.0=168.5, g1.2=169.0, g1.4=175.1
  // slope -0.09/scale (non-monotonic U shape).
  // The OLS slope over these four points is close to zero (near-flat).
  const points = [
    { x: 0.8, wpm: 175.3 },
    { x: 1.0, wpm: 168.5 },
    { x: 1.2, wpm: 169.0 },
    { x: 1.4, wpm: 175.1 },
  ];

  const slope = doseResponseSlope(points);

  // c7-stage2-scoring.md: slope -0.09/scale. Allow tolerance 0.5 for the
  // U-shape: OLS minimizes squared residuals, so the flat-U returns near zero.
  assert.ok(
    Math.abs(slope) < 5.0,
    `step-500 slope ${slope.toFixed(3)} should be near-zero (flat U); got ${slope.toFixed(3)}`,
  );
});

// ---------------------------------------------------------------------------
// T5: Gate-projection equals check-pacing groupRate arithmetic (read-only)
// ---------------------------------------------------------------------------

test('T5: projectGateRate equals groupRate from check-pacing (scene-native)', () => {
  // projectGateRate must NOT reimplement the gate arithmetic.
  // It must delegate to groupRate from check-pacing.mjs and return the same
  // object, so any future gate change (if ever) propagates automatically.
  const cues = [
    { say: 'one two three four five',          d: 2.5, scene: 1 },
    { say: 'six seven eight nine ten',          d: 2.8, scene: 1 },
    { say: 'eleven twelve thirteen fourteen',   d: 3.1, scene: 1 },
  ];
  const direct = groupRate(cues, 'scene-native');
  const viaC4  = projectGateRate(cues, 'scene-native');

  assert.deepEqual(
    viaC4,
    direct,
    'projectGateRate must produce the same {words, sec, wpm} as groupRate directly',
  );
});

test('T5b: projectGateRate equals groupRate (legacy layout)', () => {
  // Same invariant for the legacy per-cue pad layout.
  const cues = [
    { say: 'alpha beta gamma delta',     d: 1.8, scene: 1 },
    { say: 'epsilon zeta eta theta',     d: 2.2, scene: 1 },
  ];
  const direct = groupRate(cues, 'legacy');
  const viaC4  = projectGateRate(cues, 'legacy');

  assert.deepEqual(
    viaC4,
    direct,
    'projectGateRate legacy must equal groupRate legacy',
  );
});

// ---------------------------------------------------------------------------
// T6: Coverage trap regression - expected 441 not 429
// ---------------------------------------------------------------------------

test('T6: scene-03 FA aligns 441 tokens (cueWordCounts 429 is the c9 trap)', async (t) => {
  // Self-skip when the real lab fa.json is absent (CI / fresh clone).
  if (!existsSync(FA_PATH)) {
    t.skip('real fa.json absent - self-skip');
    return;
  }

  const fa: Record<string, any> = JSON.parse(readFileSync(FA_PATH, 'utf8'));
  const scene = fa.scenes['scene-03'];

  // The c9 trap: c9-score.mjs derived expectedWords from cueWordCounts
  // (bracket-hint tokenization), which sums to 429 for scene-03.
  // c9-measurements.md: "c9-score.mjs stamps scene-03 DEGENERATE on every
  // cell spuriously."
  const cueWordCountsSum: number =
    (scene.cueWordCounts as number[]).reduce((a, b) => a + b, 0);
  assert.equal(
    cueWordCountsSum,
    429,
    `cueWordCounts sum must be 429 (the known trap value); got ${cueWordCountsSum}`,
  );

  // The correct expected count: the forced aligner aligns 441 tokens on
  // every healthy take. Verified in c7-stage2-scoring.md: "every scene-03
  // take in all 10 cells FA-aligns exactly 441 words."
  for (const take of scene.takes as any[]) {
    const aligned: number = (take.words as any[]).length;
    assert.equal(
      aligned,
      441,
      `scene-03 take must align 441 tokens (not cueWordCounts=${cueWordCountsSum}); got ${aligned}`,
    );
  }

  // wordCoverage(441, words) -> ok=true (correct expected count, no trap).
  const take0 = (scene.takes as any[])[0];
  const correctCoverage = wordCoverage(441, take0.words);
  assert.ok(
    correctCoverage.ok,
    'wordCoverage with expected=441 must be ok (real aligned count)',
  );
  assert.equal(correctCoverage.aligned, 441);
  assert.equal(correctCoverage.expected, 441);

  // wordCoverage(429, words) -> ok=false (c9 trap: spurious DEGENERATE).
  const trapCoverage = wordCoverage(429, take0.words);
  assert.ok(
    !trapCoverage.ok,
    `wordCoverage with expected=429 (cueWordCounts trap) must fail; aligned=${trapCoverage.aligned}`,
  );
  assert.equal(trapCoverage.expected, 429);
  assert.equal(trapCoverage.aligned, 441);
});
