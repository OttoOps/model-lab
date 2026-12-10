/**
 * TDD RED step - candidate c9, angle c9-a5-mechanism-scorer.
 *
 * Tests: scripts/lib/c9-decomp.mts + scripts/c9-score.mts (both absent).
 * All tests MUST FAIL (TS2307 / MODULE_NOT_FOUND) until those files exist.
 *
 * Run: npx tsc && node --test scripts/c9-decomp.test.mjs
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import {
  mkdtempSync,
  mkdirSync,
  writeFileSync,
  existsSync,
  readFileSync,
} from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { tmpdir } from 'node:os';

// Existing libs (present) - gate coupling, no copy of literals.
import { sampleCv } from './lib/c7-metrics.mjs';
import { inBand, MIN_WPM, MAX_WPM } from './check-pacing.mjs';

// Missing lib - drives TS2307 at compile time / MODULE_NOT_FOUND at runtime.
import {
  pauseSegments,
  decomposeRender,
  wordCoverage,
  judgeMechanism,
  floorCv,
} from './lib/c9-decomp.mjs';

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = join(__dirname, '..');
const C9_SCORE_MJS = join(REPO_ROOT, 'scripts', 'c9-score.mjs');

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

type AlignWord = { start: number; end: number };

type DecomposeResult = {
  wpm: number;
  articWpm: number;
  pauseShare: number;
  pauseTot: number;
};

type JudgeInput = {
  articWpm: number;
  pauseShare: number;
  coverage: { ok: boolean };
};

type JudgeResult = {
  articulationMoved: boolean;
  pauseHeld: boolean;
  coverageOk: boolean;
  verdict: 'MECHANISM' | 'PAUSE_ONLY' | 'NO_EFFECT' | 'DEGENERATE';
};

// ---------------------------------------------------------------------------
// Fixture helpers
// ---------------------------------------------------------------------------

/**
 * Generate a synthetic word timeline with N words.
 * bigGapAfterIndices: inter-word positions (0-indexed after word i) that use
 * bigGapDur; all other positions use smallGap. Word phonation = wordDur each.
 * Leading/trailing silence is NOT included (words start at t=0).
 */
function makeSyntheticWords(
  n: number,
  wordDur: number,
  smallGap: number,
  bigGapAfterIndices: number[],
  bigGapDur: number,
): AlignWord[] {
  const words: AlignWord[] = [];
  const bigSet = new Set(bigGapAfterIndices);
  let t = 0.0;
  for (let i = 0; i < n; i++) {
    words.push({ start: t, end: t + wordDur });
    if (i < n - 1) {
      t += wordDur + (bigSet.has(i) ? bigGapDur : smallGap);
    }
  }
  return words;
}

// ---------------------------------------------------------------------------
// Step-50 scene-05 t0 fixture (from c7-stage1-scoring.md, Raw Per-Take Data):
//   53 words, wavSec=18.72 s, pauses totalling 4.26 s
//   Expected: wpm=169.9, artic=220.0, share=0.228, tolerance +-0.15
//
// Design: 5 big gaps of 0.852 s each (sum=4.26 s, each >= 0.15 threshold),
// 47 small gaps of 0.01 s each (< 0.15, excluded from pauseTot).
// Big gaps after word indices 10, 20, 30, 40, 50 (52 inter-word positions).
// ---------------------------------------------------------------------------

const FIXTURE_N = 53;
const FIXTURE_WAV_SEC = 18.72;
const BIG_GAP_DUR = 4.26 / 5; // 0.852 s exactly
const FIXTURE_PAUSE_TOT = 5 * BIG_GAP_DUR; // 4.26 s exactly

const FIXTURE_53_WORDS: AlignWord[] = makeSyntheticWords(
  FIXTURE_N,
  0.1,
  0.01,
  [10, 20, 30, 40, 50],
  BIG_GAP_DUR,
);

// Convenience shorthand for judgeMechanism input construction
function judgeInput(articWpm: number, pauseShare: number, coverageOk: boolean): JudgeInput {
  return { articWpm, pauseShare, coverage: { ok: coverageOk } };
}

// ---------------------------------------------------------------------------
// T1 - pauseSegments(words, threshold=0.15)
// Inter-word gaps >= threshold -> {start, end, dur}; sub-threshold excluded;
// leading/trailing silence NOT counted.
// ---------------------------------------------------------------------------

test('T1a: pauseSegments returns only inter-word gaps >= default threshold (0.15)', () => {
  // Gaps: 0.1 (sub), 0.20 (big, >= 0.15), 0.05 (sub)
  const words: AlignWord[] = [
    { start: 0.0, end: 0.5 },
    { start: 0.6, end: 1.0 },
    { start: 1.2, end: 1.7 },
    { start: 1.75, end: 2.0 },
  ];
  const segs = pauseSegments(words) as Array<{ start: number; end: number; dur: number }>;
  assert.equal(segs.length, 1, `expected 1 segment, got ${segs.length}`);
  assert.ok(Math.abs(segs[0].start - 1.0) < 1e-9, `start: ${segs[0].start}`);
  assert.ok(Math.abs(segs[0].end - 1.2) < 1e-9, `end: ${segs[0].end}`);
  assert.ok(Math.abs(segs[0].dur - 0.2) < 1e-9, `dur: ${segs[0].dur}`);
});

test('T1b: pauseSegments returns empty array when all gaps are sub-threshold', () => {
  const words: AlignWord[] = [
    { start: 0.0, end: 0.5 },
    { start: 0.55, end: 1.0 },
    { start: 1.05, end: 1.5 },
  ];
  const segs = pauseSegments(words) as unknown[];
  assert.equal(segs.length, 0, 'sub-threshold gaps must be excluded');
});

test('T1c: pauseSegments includes gap exactly equal to threshold (>= not >)', () => {
  // Gap exactly 0.15 -> must be included
  const words: AlignWord[] = [
    { start: 0.0, end: 0.5 },
    { start: 0.65, end: 1.0 },
  ];
  const segs = pauseSegments(words) as Array<{ dur: number }>;
  assert.equal(segs.length, 1, 'gap == threshold must be included (>= semantics)');
  assert.ok(Math.abs(segs[0].dur - 0.15) < 1e-9, `dur: ${segs[0].dur}`);
});

test('T1d: pauseSegments does not count leading or trailing silence', () => {
  // Leading silence: word starts at 5.0 (ignored).
  // Trailing silence: 18.72 s wav ends after word; ignored.
  // Only the one inter-word gap of 0.5 s is counted.
  const words: AlignWord[] = [
    { start: 5.0, end: 5.3 },
    { start: 5.3, end: 5.6 },   // gap to next: 0.5 s (big)
    { start: 6.1, end: 7.0 },
  ];
  const segs = pauseSegments(words) as Array<{ dur: number }>;
  assert.equal(segs.length, 1, 'only one inter-word gap should be returned');
  assert.ok(Math.abs(segs[0].dur - 0.5) < 1e-9, `dur: ${segs[0].dur}`);
});

test('T1e: pauseSegments respects custom threshold argument', () => {
  // Gap 0.2 s: included at 0.15, excluded at 0.25
  const words: AlignWord[] = [
    { start: 0.0, end: 0.5 },
    { start: 0.7, end: 1.2 },
  ];
  assert.equal(
    (pauseSegments(words, 0.15) as unknown[]).length,
    1,
    'gap 0.2 must be included at threshold 0.15',
  );
  assert.equal(
    (pauseSegments(words, 0.25) as unknown[]).length,
    0,
    'gap 0.2 must be excluded at threshold 0.25',
  );
});

// ---------------------------------------------------------------------------
// T2 - decomposeRender({nWords, wavSec, words}) -> {wpm, articWpm, pauseShare, pauseTot}
// Locks cross-phase comparability: reproduces step-50 scene-05 t0 from
// c7-stage1-scoring.md (53 words, 18.72 s, pause_tot=4.26 s).
//
// Arithmetic (c7-stage1-scoring.md definition):
//   wpm        = nWords * 60 / wavSec
//   pauseTot   = sum of inter-word gaps >= 0.15 s
//   articWpm   = nWords * 60 / (wavSec - pauseTot)
//   pauseShare = pauseTot / wavSec
// ---------------------------------------------------------------------------

test('T2a: decomposeRender matches c7-stage1-scoring step-50 scene-05 t0 row (tolerance +-0.15)', () => {
  const r = decomposeRender({
    nWords: FIXTURE_N,
    wavSec: FIXTURE_WAV_SEC,
    words: FIXTURE_53_WORDS,
  }) as DecomposeResult;

  // wpm = 53 * 60 / 18.72 = 169.87... (table: 169.9)
  assert.ok(
    Math.abs(r.wpm - 169.9) < 0.15,
    `wpm: expected ~169.9, got ${r.wpm}`,
  );

  // articWpm = 53 * 60 / (18.72 - 4.26) = 3180 / 14.46 = 220.05... (table: 220.0)
  assert.ok(
    Math.abs(r.articWpm - 220.0) < 0.15,
    `articWpm: expected ~220.0, got ${r.articWpm}`,
  );

  // pauseShare = 4.26 / 18.72 = 0.2275... (table: 0.228)
  assert.ok(
    Math.abs(r.pauseShare - 0.228) < 0.15,
    `pauseShare: expected ~0.228, got ${r.pauseShare}`,
  );

  // pauseTot = 5 * 0.852 = 4.26 (exact by construction)
  assert.ok(
    Math.abs(r.pauseTot - FIXTURE_PAUSE_TOT) < 1e-9,
    `pauseTot: expected ${FIXTURE_PAUSE_TOT}, got ${r.pauseTot}`,
  );
});

test('T2b: decomposeRender arithmetic identities hold exactly', () => {
  const r = decomposeRender({
    nWords: FIXTURE_N,
    wavSec: FIXTURE_WAV_SEC,
    words: FIXTURE_53_WORDS,
  }) as DecomposeResult;

  // wpm = nWords * 60 / wavSec
  const expectedWpm = FIXTURE_N * 60 / FIXTURE_WAV_SEC;
  assert.ok(Math.abs(r.wpm - expectedWpm) < 1e-9, `wpm identity: ${r.wpm} vs ${expectedWpm}`);

  // articWpm = nWords * 60 / (wavSec - pauseTot)
  const expectedArtic = FIXTURE_N * 60 / (FIXTURE_WAV_SEC - r.pauseTot);
  assert.ok(
    Math.abs(r.articWpm - expectedArtic) < 1e-9,
    `articWpm identity: ${r.articWpm} vs ${expectedArtic}`,
  );

  // pauseShare = pauseTot / wavSec
  const expectedShare = r.pauseTot / FIXTURE_WAV_SEC;
  assert.ok(
    Math.abs(r.pauseShare - expectedShare) < 1e-9,
    `pauseShare identity: ${r.pauseShare} vs ${expectedShare}`,
  );
});

// ---------------------------------------------------------------------------
// T3 - wordCoverage(expectedCount, words) -> {expected, aligned, ok}
// ok iff aligned === expected (FA word-count WER proxy).
// ---------------------------------------------------------------------------

test('T3a: wordCoverage returns ok=true when aligned count matches expected', () => {
  const words: AlignWord[] = [
    { start: 0, end: 0.1 },
    { start: 0.2, end: 0.3 },
  ];
  const r = wordCoverage(2, words) as { expected: number; aligned: number; ok: boolean };
  assert.equal(r.expected, 2);
  assert.equal(r.aligned, 2);
  assert.equal(r.ok, true);
});

test('T3b: wordCoverage returns ok=false when aligned count differs from expected', () => {
  const words: AlignWord[] = [{ start: 0, end: 0.1 }]; // 1 aligned, expected 5
  const r = wordCoverage(5, words) as { expected: number; aligned: number; ok: boolean };
  assert.equal(r.expected, 5);
  assert.equal(r.aligned, 1);
  assert.equal(r.ok, false);
});

test('T3c: wordCoverage returns ok=false for empty words array', () => {
  const r = wordCoverage(3, []) as { expected: number; aligned: number; ok: boolean };
  assert.equal(r.expected, 3);
  assert.equal(r.aligned, 0);
  assert.equal(r.ok, false);
});

// ---------------------------------------------------------------------------
// T4 - judgeMechanism(baseline, steered, opts): four verdicts, one per scenario.
//
// articulationMoved: steered.articWpm < baseline.articWpm - opts.minArticDrop
//   (default minArticDrop = 3)
// pauseHeld: |steered.pauseShare - baseline.pauseShare| <= 0.05
//   AND steered.pauseShare in [0.15, 0.28]
// coverageOk: baseline.coverage.ok AND steered.coverage.ok
// verdict rules:
//   DEGENERATE:  !coverageOk
//   MECHANISM:   articulationMoved && pauseHeld && coverageOk
//   PAUSE_ONLY:  !articulationMoved && !pauseHeld && coverageOk
//   NO_EFFECT:   !articulationMoved && pauseHeld && coverageOk
// ---------------------------------------------------------------------------

test('T4a: MECHANISM - articulationMoved AND pauseHeld AND coverageOk', () => {
  // artic: 210 < 220 - 3 = 217 -> moved
  // pause: |0.22 - 0.22| = 0 <= 0.05, 0.22 in [0.15, 0.28] -> held
  const baseline = judgeInput(220, 0.22, true);
  const steered  = judgeInput(210, 0.22, true);
  const r = judgeMechanism(baseline, steered, {}) as JudgeResult;
  assert.equal(r.verdict, 'MECHANISM', `expected MECHANISM, got ${r.verdict}`);
  assert.equal(r.articulationMoved, true);
  assert.equal(r.pauseHeld, true);
  assert.equal(r.coverageOk, true);
});

test('T4b: PAUSE_ONLY - pause-padding win: !articulationMoved AND !pauseHeld AND coverageOk', () => {
  // artic: 219 >= 220 - 3 = 217 -> not moved
  // pause: |0.25 - 0.10| = 0.15 > 0.05 -> not held (pause was padded)
  const baseline = judgeInput(220, 0.10, true);
  const steered  = judgeInput(219, 0.25, true);
  const r = judgeMechanism(baseline, steered, {}) as JudgeResult;
  assert.equal(r.verdict, 'PAUSE_ONLY', `expected PAUSE_ONLY, got ${r.verdict}`);
  assert.equal(r.articulationMoved, false);
  assert.equal(r.pauseHeld, false);
  assert.equal(r.coverageOk, true);
});

test('T4c: NO_EFFECT - !articulationMoved AND pauseHeld AND coverageOk', () => {
  // artic: 219 >= 220 - 3 = 217 -> not moved
  // pause: |0.23 - 0.22| = 0.01 <= 0.05, 0.23 in [0.15, 0.28] -> held
  const baseline = judgeInput(220, 0.22, true);
  const steered  = judgeInput(219, 0.23, true);
  const r = judgeMechanism(baseline, steered, {}) as JudgeResult;
  assert.equal(r.verdict, 'NO_EFFECT', `expected NO_EFFECT, got ${r.verdict}`);
  assert.equal(r.articulationMoved, false);
  assert.equal(r.pauseHeld, true);
  assert.equal(r.coverageOk, true);
});

test('T4d: DEGENERATE - broken coverage (FA word-count mismatch)', () => {
  // steered coverage broken -> DEGENERATE regardless of artic/pause
  const baseline = judgeInput(220, 0.22, true);
  const steered  = judgeInput(210, 0.22, false); // coverage broken
  const r = judgeMechanism(baseline, steered, {}) as JudgeResult;
  assert.equal(r.verdict, 'DEGENERATE', `expected DEGENERATE, got ${r.verdict}`);
  assert.equal(r.coverageOk, false);
});

test('T4e: minArticDrop option overrides default of 3', () => {
  // With minArticDrop=3 (default): 205 < 220-3=217 -> moved
  const baseline = judgeInput(220, 0.22, true);
  const steered  = judgeInput(205, 0.22, true);
  const r_def = judgeMechanism(baseline, steered, {}) as JudgeResult;
  assert.equal(r_def.articulationMoved, true, 'default minArticDrop=3: 205 < 217 -> moved');

  // With minArticDrop=20: 205 >= 220-20=200 -> still moved
  // Use minArticDrop=30: 205 >= 220-30=190 -> still moved
  // Use baseline artic=230, steered=219, minArticDrop=5: 219 >= 230-5=225? No -> moved
  // Use baseline artic=220, steered=218, minArticDrop=3: 218 >= 220-3=217 -> NOT moved
  const r_strict = judgeMechanism(
    judgeInput(220, 0.22, true),
    judgeInput(218, 0.22, true),
    { minArticDrop: 3 },
  ) as JudgeResult;
  assert.equal(
    r_strict.articulationMoved,
    false,
    'minArticDrop=3: 218 >= 220-3=217 -> not moved',
  );

  // With minArticDrop=1: 218 < 220-1=219 -> moved
  const r_loose = judgeMechanism(
    judgeInput(220, 0.22, true),
    judgeInput(218, 0.22, true),
    { minArticDrop: 1 },
  ) as JudgeResult;
  assert.equal(r_loose.articulationMoved, true, 'minArticDrop=1: 218 < 219 -> moved');
});

// ---------------------------------------------------------------------------
// T5 - floorCv(sceneWpms): CV floor >= 0.025 (variability gate, frozen)
// Reuses sampleCv from scripts/lib/c7-metrics.mjs.
// CV 0.01 fails (too uniform), CV 0.05 passes.
// Also asserts inBand/MIN_WPM/MAX_WPM from check-pacing.mjs are frozen.
// ---------------------------------------------------------------------------

test('T5a: floorCv fails when scene CV < 0.025 (too uniform)', () => {
  // [140, 142]: mean=141, SD=sqrt(2)=1.414, cv=1.414/141=0.01002 < 0.025
  const r = floorCv([140, 142]) as { cv: number; pass: boolean };
  assert.ok(typeof r.cv === 'number', 'cv must be a number');
  assert.equal(r.pass, false, `CV ${r.cv} should fail (< 0.025)`);
  // Must use sampleCv from c7-metrics.mjs (verify by matching)
  assert.ok(
    Math.abs(r.cv - sampleCv([140, 142])) < 1e-9,
    `floorCv.cv must equal sampleCv([140,142])=${sampleCv([140, 142])}`,
  );
});

test('T5b: floorCv passes when scene CV >= 0.025', () => {
  // [130, 152]: mean=141, SD=sqrt(242)=15.56, cv=15.56/141=0.1103 >= 0.025
  const r = floorCv([130, 152]) as { cv: number; pass: boolean };
  assert.equal(r.pass, true, `CV ${r.cv} should pass (>= 0.025)`);
  assert.ok(
    Math.abs(r.cv - sampleCv([130, 152])) < 1e-9,
    `floorCv.cv must equal sampleCv([130,152])=${sampleCv([130, 152])}`,
  );
});

test('T5c: inBand/MIN_WPM/MAX_WPM from check-pacing.mjs are the frozen 127.6.../156.0...', () => {
  // Read-only import - never edit the gate or its tests.
  assert.ok(Math.abs(MIN_WPM - 127.6) < 0.05, `MIN_WPM=${MIN_WPM} deviates from 127.6`);
  assert.ok(Math.abs(MAX_WPM - 156.0) < 0.05, `MAX_WPM=${MAX_WPM} deviates from 156.0`);
  assert.equal(inBand(141.81), true, 'anchor 141.81 must be in band');
  assert.equal(inBand(127.5), false, '127.5 is below MIN_WPM');
  assert.equal(inBand(156.1), false, '156.1 is above MAX_WPM');
});

// ---------------------------------------------------------------------------
// T6 - CLI smoke: c9-score.mjs --baseline <dirA> --steered <dirB> --out <tmp>
// Fixture dirs each hold a c7-format fa.json.
// Asserts: exit 0, c9-decomp.json written with verdicts, missing fa.json -> nonzero.
// ---------------------------------------------------------------------------

// Build fa.json in c7-format: {scenes:{label:{cueWordCounts, takes:[{take,wavSec,words}]}}}
function makeFaJson(
  nWords: number,
  wavSec: number,
  numTakes = 2,
): { scenes: Record<string, unknown> } {
  // Big gaps at 10,20,30,40,50 (capped at nWords-2 if smaller)
  const bigGapAt = [10, 20, 30, 40, 50].filter(i => i < nWords - 1);
  const words = makeSyntheticWords(nWords, 0.1, 0.01, bigGapAt, BIG_GAP_DUR);
  const half = Math.ceil(nWords / 2);
  return {
    scenes: {
      'scene-05': {
        cueWordCounts: [half, nWords - half],
        takes: Array.from({ length: numTakes }, (_, t) => ({
          take: t,
          wavSec,
          words,
        })),
      },
    },
  };
}

const tmpCli = mkdtempSync(join(tmpdir(), 'c9-score-test-'));
const baselineDir = join(tmpCli, 'baseline');
const steeredDir  = join(tmpCli, 'steered');
const cliOutDir   = join(tmpCli, 'out');

mkdirSync(baselineDir, { recursive: true });
mkdirSync(steeredDir,  { recursive: true });
mkdirSync(cliOutDir,   { recursive: true });

// Baseline: 53 words, 18.72 s (~170 wpm, articWpm~220 via big gaps)
writeFileSync(
  join(baselineDir, 'fa.json'),
  JSON.stringify(makeFaJson(53, 18.72), null, 2),
);

// Steered: 53 words, 19.5 s (slower; articWpm~209 < 220-3 -> MECHANISM expected)
writeFileSync(
  join(steeredDir, 'fa.json'),
  JSON.stringify(makeFaJson(53, 19.5), null, 2),
);

function runC9Score(...extra: string[]): ReturnType<typeof spawnSync> {
  return spawnSync(
    'node',
    [C9_SCORE_MJS, '--baseline', baselineDir, '--steered', steeredDir, '--out', cliOutDir, ...extra],
    { encoding: 'utf8' },
  );
}

test('T6a: c9-score exits 0 on valid baseline + steered dirs with fa.json', () => {
  const r = runC9Score();
  assert.strictEqual(
    r.status,
    0,
    `c9-score exited ${r.status}\nstdout: ${r.stdout}\nstderr: ${r.stderr}`,
  );
});

test('T6b: c9-decomp.json is written and contains per-scene per-take verdict data', () => {
  const decompPath = join(cliOutDir, 'c9-decomp.json');
  assert.ok(existsSync(decompPath), `c9-decomp.json not found at ${decompPath}`);
  const raw = readFileSync(decompPath, 'utf8');
  const parsed = JSON.parse(raw) as unknown;
  assert.ok(
    typeof parsed === 'object' && parsed !== null,
    'c9-decomp.json must parse as an object',
  );
  // Must contain at least one verdict value
  const hasVerdict = /MECHANISM|PAUSE_ONLY|NO_EFFECT|DEGENERATE/.test(raw);
  assert.ok(hasVerdict, `c9-decomp.json must contain a verdict string; got:\n${raw.slice(0, 400)}`);
});

test('T6c: c9-score exits nonzero with message when baseline fa.json is absent', () => {
  const emptyDir = mkdtempSync(join(tmpdir(), 'c9-empty-'));
  const r = spawnSync(
    'node',
    [C9_SCORE_MJS, '--baseline', emptyDir, '--steered', steeredDir, '--out', cliOutDir],
    { encoding: 'utf8' },
  );
  assert.notStrictEqual(r.status, 0, 'should exit nonzero when baseline fa.json is absent');
  const combined = (r.stdout + r.stderr).toLowerCase();
  assert.ok(
    combined.includes('fa.json') || combined.includes('not found') ||
    combined.includes('missing') || combined.includes('enoent'),
    `error message should mention fa.json or missing; got:\n${r.stdout}${r.stderr}`,
  );
});
