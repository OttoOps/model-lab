/**
 * TDD RED tests - candidate c9v2, angle c9v2-t4-gate-scorer.
 *
 * c9v2-gate-score.mts does not exist yet - all scenario/unit tests FAIL
 * because the subprocess import of c9v2-gate-score.mjs fails with
 * ERR_MODULE_NOT_FOUND.
 *
 * Six scenarios through judgeProbe (fa.json fixtures in mkdtempSync dirs):
 *   S1: clean PASS at a=6 (P1-P4 all true, noiseBand=3.0)
 *   S2: noise-only FAIL (all deltas inside noiseBand)
 *   S3: random-moves branch - |dRand| >= noiseBand triggers artifact
 *       diagnosis and tightened 1.5x + hard-P4 criterion -> FAIL
 *   S4: sign-flip FAIL (P2 < 4/5 seeds with consistent sign)
 *   S5: asymmetric PASS-with-caveat (P1-P3 pass, P4 fails)
 *   S6: coverage invalidation: aligned != median-expected drops the render,
 *       <4 valid seeds invalidates the cell and names backupSeed
 *
 * Unit tests:
 *   U1: noiseBand = max(3.0, 2*sd0/sqrt(K)) exact arithmetic
 *   U2: computePairedDeltas matched by take index
 *   U3: computeExpectedWords = median of alpha0 aligned counts
 *       (numeric fixture reproducing the 429-vs-441 c9 trap -> 441)
 *
 * Additive guards (PASS in RED; must continue to pass after implementation):
 *   A1: check-pacing ANCHOR_WPM = 141.81... (test:pacing guard)
 *   A2: c9-decomp judgeMechanism behavior unchanged (c9 suite guard)
 *   A3: c7-sweep expandGrid scenes-only unchanged (c7 suite guard)
 *
 * Run: npx tsc && node --test scripts/c9v2-gate-score.test.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { mkdtempSync, mkdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';

// Additive guard imports - these modules exist; must stay stable.
import { ANCHOR_WPM } from './check-pacing.mjs';
import { judgeMechanism } from './lib/c9-decomp.mjs';
import { expandGrid, type SweepCell } from './c7-sweep.mjs';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = join(__dirname, '..');
const GATE_SCORE_MJS = join(__dirname, 'c9v2-gate-score.mjs');

// TAKE_SEEDS: must match voxcpm-batch.py TAKE_SEEDS (per c9v2-capture.test.mts).
// With K=5 takes (indices 0-4), backupSeed = TAKE_SEEDS[5] = 7777.
const TAKE_SEEDS = [1234, 7, 42, 99, 2024, 7777];

// ---------------------------------------------------------------------------
// Fixture helpers
// ---------------------------------------------------------------------------

/**
 * Build a words array for n words over wavSec seconds with no inter-word
 * gaps >= 150 ms. With gap < threshold, pauseTot = 0 and:
 *   articWpm = nWords * 60 / wavSec = target rate
 *
 * Each word occupies 90 % of its time slot; the remaining 10 % is the gap:
 *   gap = 0.1 * (wavSec / n)  seconds
 * For articWpm >= 40 wpm: gap = 0.1 * (60 / articWpm) <= 0.15 s  (<=threshold)
 * All test rates are >= 100 wpm, so gap < 0.06 s << 0.15 s threshold.
 */
function makeWords(n: number, wavSec: number): Array<{ start: number; end: number }> {
  const slot = wavSec / n;
  const words: Array<{ start: number; end: number }> = [];
  for (let i = 0; i < n; i++) {
    words.push({ start: i * slot, end: (i + 0.9) * slot });
  }
  return words;
}

/**
 * Build a fa.json object for a single text item.
 *
 * @param textId     Scene label key in fa.json
 * @param nominalN   Expected word count (written to cueWordCounts)
 * @param takesData  Per-take entries: take index, target articWpm,
 *                   and optionally alignedN (defaults to nominalN) to
 *                   simulate FA returning a different word count.
 */
function makeFaJson(
  textId: string,
  nominalN: number,
  takesData: Array<{ take: number; articWpm: number; alignedN?: number }>,
): object {
  const takes = takesData.map(({ take, articWpm, alignedN }) => {
    const n = alignedN ?? nominalN;
    const wavSec = n * 60 / articWpm;
    return { take, wavSec, words: makeWords(n, wavSec) };
  });
  return {
    scenes: {
      [textId]: {
        cueWordCounts: [nominalN],
        takes,
      },
    },
  };
}

/** Create dir + write fa.json. */
function writeFa(dir: string, data: object): void {
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, 'fa.json'), JSON.stringify(data, null, 2));
}

// ---------------------------------------------------------------------------
// S1: Clean PASS at a=6 (P1-P4 all true)
// ---------------------------------------------------------------------------

test('S1: clean PASS at a=6 (P1-P4 all true, noiseBand=3.0)', () => {
  // FAILS in RED: c9v2-gate-score.mjs does not exist.
  const base = mkdtempSync(join(tmpdir(), 'c9v2-gs-s1-'));
  const alpha0Dir = join(base, 'alpha0');
  const probePosDir = join(base, 'probePos');
  const probeNegDir = join(base, 'probeNeg');
  const randomDir = join(base, 'rnd');

  // alpha0: all 141 wpm -> sd0 = 0 -> noiseBand = max(3.0, 0) = 3.0
  writeFa(alpha0Dir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 141 },
    { take: 1, articWpm: 141 },
    { take: 2, articWpm: 141 },
    { take: 3, articWpm: 141 },
    { take: 4, articWpm: 141 },
  ]));

  // probe+: all 147 wpm -> delta = +6 per take > noiseBand = 3.0 -> P1 true
  // 5/5 seeds positive -> P2 true
  writeFa(probePosDir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 147 },
    { take: 1, articWpm: 147 },
    { take: 2, articWpm: 147 },
    { take: 3, articWpm: 147 },
    { take: 4, articWpm: 147 },
  ]));

  // probe-: all 135 wpm -> delta_neg = -6 (opposite sign to probe+) -> P4 true
  writeFa(probeNegDir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 135 },
    { take: 1, articWpm: 135 },
    { take: 2, articWpm: 135 },
    { take: 3, articWpm: 135 },
    { take: 4, articWpm: 135 },
  ]));

  // random: all 141.5 wpm -> dRand = +0.5 < 3.0 -> no randomMovedFlag, P3 true
  writeFa(randomDir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 141.5 },
    { take: 1, articWpm: 141.5 },
    { take: 2, articWpm: 141.5 },
    { take: 3, articWpm: 141.5 },
    { take: 4, articWpm: 141.5 },
  ]));

  const prog = `
import { judgeProbe } from ${JSON.stringify(GATE_SCORE_MJS)};
const result = judgeProbe({
  alpha0Dir:   ${JSON.stringify(alpha0Dir)},
  probePosDir: ${JSON.stringify(probePosDir)},
  probeNegDir: ${JSON.stringify(probeNegDir)},
  randomDir:   ${JSON.stringify(randomDir)},
});
if (result.verdict !== 'PASS')
  throw new Error(\`S1 verdict expected PASS; got \${result.verdict}\`);
if (!result.P1)
  throw new Error('S1 P1 should be true: |delta|=6 > noiseBand=3.0');
if (!result.P2)
  throw new Error('S1 P2 should be true: 5/5 seeds positive');
if (!result.P3)
  throw new Error('S1 P3 should be true: |delta_probe|=6 > |delta_rand|=0.5');
if (!result.P4)
  throw new Error('S1 P4 should be true: probe- moves in opposite direction');
if (result.randomMovedFlag)
  throw new Error('S1 randomMovedFlag should be false');
if (Math.abs(result.noiseBand - 3.0) > 1e-9)
  throw new Error(\`S1 noiseBand expected 3.0; got \${result.noiseBand}\`);
console.log('OK');
`;

  const r = spawnSync('node', ['--input-type=module'], {
    input: prog, encoding: 'utf8', timeout: 30_000, cwd: ROOT,
  });
  assert.equal(r.status, 0, `S1 expected exit 0; stderr:\n${r.stderr.slice(0, 600)}`);
  assert.equal(r.stdout.trim(), 'OK', `S1 stdout: ${r.stdout.slice(0, 300)}`);
});

// ---------------------------------------------------------------------------
// S2: Noise-only FAIL (deltas inside noiseBand)
// ---------------------------------------------------------------------------

test('S2: noise-only FAIL (all deltas < noiseBand=3.0)', () => {
  // FAILS in RED: c9v2-gate-score.mjs does not exist.
  const base = mkdtempSync(join(tmpdir(), 'c9v2-gs-s2-'));
  const alpha0Dir = join(base, 'alpha0');
  const probePosDir = join(base, 'probePos');
  const probeNegDir = join(base, 'probeNeg');
  const randomDir = join(base, 'rnd');

  // alpha0: all 141 wpm -> noiseBand = 3.0
  writeFa(alpha0Dir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 141 },
    { take: 1, articWpm: 141 },
    { take: 2, articWpm: 141 },
    { take: 3, articWpm: 141 },
    { take: 4, articWpm: 141 },
  ]));

  // probe+: all 142.5 wpm -> delta = +1.5 < noiseBand = 3.0 -> P1 false -> FAIL
  writeFa(probePosDir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 142.5 },
    { take: 1, articWpm: 142.5 },
    { take: 2, articWpm: 142.5 },
    { take: 3, articWpm: 142.5 },
    { take: 4, articWpm: 142.5 },
  ]));

  // probe- and random: same as alpha0 (no movement)
  writeFa(probeNegDir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 141 },
    { take: 1, articWpm: 141 },
    { take: 2, articWpm: 141 },
    { take: 3, articWpm: 141 },
    { take: 4, articWpm: 141 },
  ]));
  writeFa(randomDir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 141 },
    { take: 1, articWpm: 141 },
    { take: 2, articWpm: 141 },
    { take: 3, articWpm: 141 },
    { take: 4, articWpm: 141 },
  ]));

  const prog = `
import { judgeProbe } from ${JSON.stringify(GATE_SCORE_MJS)};
const result = judgeProbe({
  alpha0Dir:   ${JSON.stringify(alpha0Dir)},
  probePosDir: ${JSON.stringify(probePosDir)},
  probeNegDir: ${JSON.stringify(probeNegDir)},
  randomDir:   ${JSON.stringify(randomDir)},
});
if (result.verdict !== 'FAIL')
  throw new Error(\`S2 verdict expected FAIL; got \${result.verdict}\`);
if (result.P1)
  throw new Error('S2 P1 should be false: delta=1.5 < noiseBand=3.0');
console.log('OK');
`;

  const r = spawnSync('node', ['--input-type=module'], {
    input: prog, encoding: 'utf8', timeout: 30_000, cwd: ROOT,
  });
  assert.equal(r.status, 0, `S2 expected exit 0; stderr:\n${r.stderr.slice(0, 600)}`);
  assert.equal(r.stdout.trim(), 'OK', `S2 stdout: ${r.stdout.slice(0, 300)}`);
});

// ---------------------------------------------------------------------------
// S3: Random-moves branch
//
// |dRand| >= noiseBand -> randomMovedFlag = true -> tightened 1.5x criterion.
// probe delta = +4 > noiseBand=3.0 (passes normal P1)
// but delta = +4 < 1.5*3.0 = 4.5 (fails tightened P1) -> verdict FAIL.
// The result exposes randomMovedFlag=true so the caller can diagnose the
// artifact (rate-vs-synthetic confound detected in the random control).
// ---------------------------------------------------------------------------

test('S3: random-moves branch - |dRand|>=noiseBand triggers tightened 1.5x+hard-P4 -> FAIL', () => {
  // FAILS in RED: c9v2-gate-score.mjs does not exist.
  const base = mkdtempSync(join(tmpdir(), 'c9v2-gs-s3-'));
  const alpha0Dir = join(base, 'alpha0');
  const probePosDir = join(base, 'probePos');
  const probeNegDir = join(base, 'probeNeg');
  const randomDir = join(base, 'rnd');

  // alpha0: all 141 wpm -> noiseBand = 3.0
  writeFa(alpha0Dir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 141 },
    { take: 1, articWpm: 141 },
    { take: 2, articWpm: 141 },
    { take: 3, articWpm: 141 },
    { take: 4, articWpm: 141 },
  ]));

  // probe+: all 145 wpm -> delta = +4 > noiseBand=3.0 (normal P1 passes)
  //                        but +4 < 1.5*3.0=4.5 (tightened P1 fails)
  writeFa(probePosDir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 145 },
    { take: 1, articWpm: 145 },
    { take: 2, articWpm: 145 },
    { take: 3, articWpm: 145 },
    { take: 4, articWpm: 145 },
  ]));

  // probe-: same as alpha0 (no movement in either direction; hard-P4 fails too)
  writeFa(probeNegDir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 141 },
    { take: 1, articWpm: 141 },
    { take: 2, articWpm: 141 },
    { take: 3, articWpm: 141 },
    { take: 4, articWpm: 141 },
  ]));

  // random: all 145 wpm -> dRand = +4 >= noiseBand=3.0 -> randomMovedFlag = true
  writeFa(randomDir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 145 },
    { take: 1, articWpm: 145 },
    { take: 2, articWpm: 145 },
    { take: 3, articWpm: 145 },
    { take: 4, articWpm: 145 },
  ]));

  const prog = `
import { judgeProbe } from ${JSON.stringify(GATE_SCORE_MJS)};
const result = judgeProbe({
  alpha0Dir:   ${JSON.stringify(alpha0Dir)},
  probePosDir: ${JSON.stringify(probePosDir)},
  probeNegDir: ${JSON.stringify(probeNegDir)},
  randomDir:   ${JSON.stringify(randomDir)},
});
// randomMovedFlag must be set (|dRand|=4 >= noiseBand=3)
if (!result.randomMovedFlag)
  throw new Error('S3 randomMovedFlag should be true: |dRand|=4 >= noiseBand=3.0');
// Under tightened criterion: probe delta=4 < 1.5*3=4.5 -> FAIL
if (result.verdict !== 'FAIL')
  throw new Error(\`S3 verdict expected FAIL (tightened 1.5x); got \${result.verdict}\`);
// P1 under applied (tightened) criterion must be false
if (result.P1)
  throw new Error('S3 P1 should be false under tightened criterion: 4 < 1.5*3.0=4.5');
// noiseBand itself unchanged at 3.0
if (Math.abs(result.noiseBand - 3.0) > 1e-9)
  throw new Error(\`S3 noiseBand expected 3.0; got \${result.noiseBand}\`);
console.log('OK');
`;

  const r = spawnSync('node', ['--input-type=module'], {
    input: prog, encoding: 'utf8', timeout: 30_000, cwd: ROOT,
  });
  assert.equal(r.status, 0, `S3 expected exit 0; stderr:\n${r.stderr.slice(0, 600)}`);
  assert.equal(r.stdout.trim(), 'OK', `S3 stdout: ${r.stdout.slice(0, 300)}`);
});

// ---------------------------------------------------------------------------
// S4: Sign-flip FAIL (P2 < 4/5 seeds)
//
// 3 takes show +14 (positive, large), 2 takes show -6 (negative).
// Mean delta = (14+14+14-6-6)/5 = +6 > noiseBand=3 -> P1 passes under normal
// criterion. But only 3/5 seeds have the correct sign -> P2 fails -> FAIL.
// ---------------------------------------------------------------------------

test('S4: sign-flip FAIL (only 3/5 seeds have consistent sign -> P2 false)', () => {
  // FAILS in RED: c9v2-gate-score.mjs does not exist.
  const base = mkdtempSync(join(tmpdir(), 'c9v2-gs-s4-'));
  const alpha0Dir = join(base, 'alpha0');
  const probePosDir = join(base, 'probePos');
  const probeNegDir = join(base, 'probeNeg');
  const randomDir = join(base, 'rnd');

  // alpha0: all 141 wpm -> noiseBand = 3.0
  writeFa(alpha0Dir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 141 },
    { take: 1, articWpm: 141 },
    { take: 2, articWpm: 141 },
    { take: 3, articWpm: 141 },
    { take: 4, articWpm: 141 },
  ]));

  // probe+: takes 0,1,2 -> 155 wpm (delta=+14); takes 3,4 -> 135 wpm (delta=-6)
  // mean delta = (14+14+14-6-6)/5 = 6 > 3.0 (P1 would pass in isolation)
  // positive count = 3/5 < 4/5 -> P2 false -> FAIL
  writeFa(probePosDir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 155 },
    { take: 1, articWpm: 155 },
    { take: 2, articWpm: 155 },
    { take: 3, articWpm: 135 },
    { take: 4, articWpm: 135 },
  ]));

  writeFa(probeNegDir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 141 },
    { take: 1, articWpm: 141 },
    { take: 2, articWpm: 141 },
    { take: 3, articWpm: 141 },
    { take: 4, articWpm: 141 },
  ]));

  // random: no movement
  writeFa(randomDir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 141 },
    { take: 1, articWpm: 141 },
    { take: 2, articWpm: 141 },
    { take: 3, articWpm: 141 },
    { take: 4, articWpm: 141 },
  ]));

  const prog = `
import { judgeProbe } from ${JSON.stringify(GATE_SCORE_MJS)};
const result = judgeProbe({
  alpha0Dir:   ${JSON.stringify(alpha0Dir)},
  probePosDir: ${JSON.stringify(probePosDir)},
  probeNegDir: ${JSON.stringify(probeNegDir)},
  randomDir:   ${JSON.stringify(randomDir)},
});
if (result.verdict !== 'FAIL')
  throw new Error(\`S4 verdict expected FAIL; got \${result.verdict}\`);
if (result.P2)
  throw new Error('S4 P2 should be false: only 3/5 seeds have positive sign');
console.log('OK');
`;

  const r = spawnSync('node', ['--input-type=module'], {
    input: prog, encoding: 'utf8', timeout: 30_000, cwd: ROOT,
  });
  assert.equal(r.status, 0, `S4 expected exit 0; stderr:\n${r.stderr.slice(0, 600)}`);
  assert.equal(r.stdout.trim(), 'OK', `S4 stdout: ${r.stdout.slice(0, 300)}`);
});

// ---------------------------------------------------------------------------
// S5: Asymmetric PASS-with-caveat (P1-P3 pass, P4 fails)
//
// probe+ shows strong positive movement (P1, P2, P3 all pass).
// probe- ALSO shows positive movement (same direction as probe+) -> P4 fails.
// This is the "asymmetric" case: the direction seems to push the rate in one
// direction regardless of sign, suggesting the probe is not cleanly rate-causal.
// Verdict: PASS_WITH_CAVEAT.
// ---------------------------------------------------------------------------

test('S5: asymmetric PASS-with-caveat (P1-P3 pass, P4 fails -> PASS_WITH_CAVEAT)', () => {
  // FAILS in RED: c9v2-gate-score.mjs does not exist.
  const base = mkdtempSync(join(tmpdir(), 'c9v2-gs-s5-'));
  const alpha0Dir = join(base, 'alpha0');
  const probePosDir = join(base, 'probePos');
  const probeNegDir = join(base, 'probeNeg');
  const randomDir = join(base, 'rnd');

  // alpha0: all 141 wpm -> noiseBand = 3.0
  writeFa(alpha0Dir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 141 },
    { take: 1, articWpm: 141 },
    { take: 2, articWpm: 141 },
    { take: 3, articWpm: 141 },
    { take: 4, articWpm: 141 },
  ]));

  // probe+: all 147 wpm -> delta=+6, P1=true, P2=true (5/5 positive)
  writeFa(probePosDir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 147 },
    { take: 1, articWpm: 147 },
    { take: 2, articWpm: 147 },
    { take: 3, articWpm: 147 },
    { take: 4, articWpm: 147 },
  ]));

  // probe-: also at 147 wpm (SAME direction as probe+) -> delta_neg = +6
  // P4 requires probe- to move in the opposite direction -> P4 false
  writeFa(probeNegDir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 147 },
    { take: 1, articWpm: 147 },
    { take: 2, articWpm: 147 },
    { take: 3, articWpm: 147 },
    { take: 4, articWpm: 147 },
  ]));

  // random: all 141.5 wpm -> dRand=0.5 < 3.0 -> P3 true, no randomMovedFlag
  writeFa(randomDir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 141.5 },
    { take: 1, articWpm: 141.5 },
    { take: 2, articWpm: 141.5 },
    { take: 3, articWpm: 141.5 },
    { take: 4, articWpm: 141.5 },
  ]));

  const prog = `
import { judgeProbe } from ${JSON.stringify(GATE_SCORE_MJS)};
const result = judgeProbe({
  alpha0Dir:   ${JSON.stringify(alpha0Dir)},
  probePosDir: ${JSON.stringify(probePosDir)},
  probeNegDir: ${JSON.stringify(probeNegDir)},
  randomDir:   ${JSON.stringify(randomDir)},
});
if (result.verdict !== 'PASS_WITH_CAVEAT')
  throw new Error(\`S5 verdict expected PASS_WITH_CAVEAT; got \${result.verdict}\`);
if (!result.P1) throw new Error('S5 P1 should be true');
if (!result.P2) throw new Error('S5 P2 should be true');
if (!result.P3) throw new Error('S5 P3 should be true');
if (result.P4)  throw new Error('S5 P4 should be false: probe- moved same direction as probe+');
if (result.randomMovedFlag) throw new Error('S5 randomMovedFlag should be false');
console.log('OK');
`;

  const r = spawnSync('node', ['--input-type=module'], {
    input: prog, encoding: 'utf8', timeout: 30_000, cwd: ROOT,
  });
  assert.equal(r.status, 0, `S5 expected exit 0; stderr:\n${r.stderr.slice(0, 600)}`);
  assert.equal(r.stdout.trim(), 'OK', `S5 stdout: ${r.stdout.slice(0, 300)}`);
});

// ---------------------------------------------------------------------------
// S6: Coverage invalidation
//
// alpha0 takes: all 20 aligned words -> computeExpectedWords([20,20,20,20,20])=20.
// probe+ takes:
//   take 0: 20 aligned (valid)
//   take 1: 20 aligned (valid)
//   take 2: 15 aligned (INVALID: aligned != expectedWords=20 -> dropped)
//   take 3: 18 aligned (INVALID: aligned != expectedWords=20 -> dropped)
//   take 4: 20 aligned (valid)
// Valid seed count = 3 < 4 -> verdict INVALID; backupSeed = TAKE_SEEDS[K=5] = 7777.
// ---------------------------------------------------------------------------

test('S6: coverage invalidation (<4 valid seeds -> INVALID, backupSeed=7777)', () => {
  // FAILS in RED: c9v2-gate-score.mjs does not exist.
  const base = mkdtempSync(join(tmpdir(), 'c9v2-gs-s6-'));
  const alpha0Dir = join(base, 'alpha0');
  const probePosDir = join(base, 'probePos');
  const probeNegDir = join(base, 'probeNeg');
  const randomDir = join(base, 'rnd');

  // alpha0: all 20 aligned words -> median = 20 = expectedWords
  writeFa(alpha0Dir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 141 },
    { take: 1, articWpm: 141 },
    { take: 2, articWpm: 141 },
    { take: 3, articWpm: 141 },
    { take: 4, articWpm: 141 },
  ]));

  // probe+: takes 0,1,4 have 20 words (valid); take 2 has 15 words; take 3 has 18 words
  writeFa(probePosDir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 147, alignedN: 20 },
    { take: 1, articWpm: 147, alignedN: 20 },
    { take: 2, articWpm: 147, alignedN: 15 }, // INVALID: 15 != expectedWords=20
    { take: 3, articWpm: 147, alignedN: 18 }, // INVALID: 18 != expectedWords=20
    { take: 4, articWpm: 147, alignedN: 20 },
  ]));

  writeFa(probeNegDir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 135 },
    { take: 1, articWpm: 135 },
    { take: 2, articWpm: 135 },
    { take: 3, articWpm: 135 },
    { take: 4, articWpm: 135 },
  ]));

  writeFa(randomDir, makeFaJson('t1', 20, [
    { take: 0, articWpm: 141.5 },
    { take: 1, articWpm: 141.5 },
    { take: 2, articWpm: 141.5 },
    { take: 3, articWpm: 141.5 },
    { take: 4, articWpm: 141.5 },
  ]));

  const expectedBackupSeed = TAKE_SEEDS[5]; // 7777

  const prog = `
import { judgeProbe, TAKE_SEEDS } from ${JSON.stringify(GATE_SCORE_MJS)};
const result = judgeProbe({
  alpha0Dir:   ${JSON.stringify(alpha0Dir)},
  probePosDir: ${JSON.stringify(probePosDir)},
  probeNegDir: ${JSON.stringify(probeNegDir)},
  randomDir:   ${JSON.stringify(randomDir)},
});
// Takes 2 and 3 dropped (aligned != expectedWords=20); valid count = 3 < 4
if (result.verdict !== 'INVALID')
  throw new Error(\`S6 verdict expected INVALID; got \${result.verdict}\`);
if (result.validSeedCount !== 3)
  throw new Error(\`S6 validSeedCount expected 3; got \${result.validSeedCount}\`);
// backupSeed = TAKE_SEEDS[K=5] = 7777
const expectedBackup = TAKE_SEEDS[5];
if (result.backupSeed !== expectedBackup)
  throw new Error(\`S6 backupSeed expected \${expectedBackup} (TAKE_SEEDS[5]); got \${result.backupSeed}\`);
if (!result.invalidReason || !result.invalidReason.toLowerCase().includes('coverage'))
  throw new Error(\`S6 invalidReason must mention 'coverage'; got \${result.invalidReason}\`);
console.log('OK');
`;

  const r = spawnSync('node', ['--input-type=module'], {
    input: prog, encoding: 'utf8', timeout: 30_000, cwd: ROOT,
  });
  assert.equal(r.status, 0, `S6 expected exit 0; stderr:\n${r.stderr.slice(0, 600)}`);
  assert.equal(r.stdout.trim(), 'OK', `S6 stdout: ${r.stdout.slice(0, 300)}`);
});

// ---------------------------------------------------------------------------
// U1: computeNoiseBand = max(3.0, 2*sd0/sqrt(K)) exact arithmetic
// ---------------------------------------------------------------------------

test('U1: computeNoiseBand = max(3.0, 2*sd0/sqrt(K)) exact arithmetic', () => {
  // FAILS in RED: c9v2-gate-score.mjs does not exist.
  const prog = `
import { computeNoiseBand } from ${JSON.stringify(GATE_SCORE_MJS)};

// Case 1: all equal rates -> sd0=0 -> noiseBand=max(3.0,0)=3.0
const nb1 = computeNoiseBand([141, 141, 141, 141, 141]);
if (Math.abs(nb1 - 3.0) > 1e-9)
  throw new Error(\`U1 case1: expected 3.0; got \${nb1}\`);

// Case 2: rates=[141,151,131,141,141], K=5
//   mean=141, deviations=[0,10,-10,0,0], sum_sq=200
//   sample variance (n-1) = 200/4 = 50, sd0 = sqrt(50)
//   noiseBand = max(3.0, 2*sqrt(50)/sqrt(5)) = max(3.0, 2*sqrt(10)) = 2*sqrt(10)
const nb2 = computeNoiseBand([141, 151, 131, 141, 141]);
const expected2 = Math.max(3.0, 2 * Math.sqrt(50) / Math.sqrt(5)); // 2*sqrt(10) ~ 6.3246
if (Math.abs(nb2 - expected2) > 1e-9)
  throw new Error(\`U1 case2: expected \${expected2}; got \${nb2}\`);

// Case 3: small spread -> still floors at 3.0
//   rates=[141,142,141,141,141], K=5, mean=141.2
//   deviations=[-.2,.8,-.2,-.2,-.2], sum_sq=0.04+0.64+0.04+0.04+0.04=0.8
//   sd0=sqrt(0.8/4)=sqrt(0.2), 2*sqrt(0.2)/sqrt(5)=2*sqrt(0.04)=2*0.2=0.4 < 3.0
const nb3 = computeNoiseBand([141, 142, 141, 141, 141]);
if (nb3 < 3.0 - 1e-9)
  throw new Error(\`U1 case3: noiseBand should be floored at 3.0; got \${nb3}\`);
if (Math.abs(nb3 - 3.0) > 1e-9)
  throw new Error(\`U1 case3: expected 3.0 (floor); got \${nb3}\`);

// Case 4: K=4 variant (different array length)
//   rates=[141,151,131,141], K=4, mean=141
//   sum_sq = 0+100+100+0 = 200, variance(n-1)=200/3, sd0=sqrt(200/3)
//   noiseBand = max(3.0, 2*sqrt(200/3)/sqrt(4)) = max(3.0, 2*sqrt(200/3)/2) = max(3.0, sqrt(200/3))
const nb4 = computeNoiseBand([141, 151, 131, 141]);
const expected4 = Math.max(3.0, Math.sqrt(200 / 3));  // sqrt(66.667) ~ 8.165
if (Math.abs(nb4 - expected4) > 1e-9)
  throw new Error(\`U1 case4: expected \${expected4}; got \${nb4}\`);

console.log('OK');
`;

  const r = spawnSync('node', ['--input-type=module'], {
    input: prog, encoding: 'utf8', timeout: 30_000, cwd: ROOT,
  });
  assert.equal(r.status, 0, `U1 expected exit 0; stderr:\n${r.stderr.slice(0, 600)}`);
  assert.equal(r.stdout.trim(), 'OK', `U1 stdout: ${r.stdout.slice(0, 300)}`);
});

// ---------------------------------------------------------------------------
// U2: computePairedDeltas matched by take index
//
// Alternating alpha0 rates [141,143,141,143,141] and probe rates [147,148,147,148,147]
// produce deltas [6,5,6,5,6]. The alternating pattern proves index matching:
// if take 0 of probe (147) were paired with take 1 of alpha0 (143) instead
// of take 0 (141), delta[0] would be 4, not 6.
// ---------------------------------------------------------------------------

test('U2: computePairedDeltas matched by take index (alternating pattern proves pairing)', () => {
  // FAILS in RED: c9v2-gate-score.mjs does not exist.
  const prog = `
import { computePairedDeltas } from ${JSON.stringify(GATE_SCORE_MJS)};

// alpha0 rates by take index: [141, 143, 141, 143, 141]
// probe+  rates by take index: [147, 148, 147, 148, 147]
// expected deltas: [6, 5, 6, 5, 6]  (proved by alternating pattern)
const alpha0Rates = [141, 143, 141, 143, 141];
const probeRates  = [147, 148, 147, 148, 147];
const deltas = computePairedDeltas(alpha0Rates, probeRates);

if (!Array.isArray(deltas) || deltas.length !== 5)
  throw new Error(\`U2: expected 5 deltas; got \${JSON.stringify(deltas)}\`);

const expected = [6, 5, 6, 5, 6];
for (let k = 0; k < 5; k++) {
  if (Math.abs(deltas[k] - expected[k]) > 1e-9)
    throw new Error(\`U2: delta[\${k}] expected \${expected[k]}; got \${deltas[k]}\`);
}

// Cross-check: equal rates -> all deltas zero
const zeroDeltas = computePairedDeltas([141, 141, 141], [141, 141, 141]);
for (let k = 0; k < 3; k++) {
  if (Math.abs(zeroDeltas[k]) > 1e-9)
    throw new Error(\`U2 zero-check: delta[\${k}] expected 0; got \${zeroDeltas[k]}\`);
}

console.log('OK');
`;

  const r = spawnSync('node', ['--input-type=module'], {
    input: prog, encoding: 'utf8', timeout: 30_000, cwd: ROOT,
  });
  assert.equal(r.status, 0, `U2 expected exit 0; stderr:\n${r.stderr.slice(0, 600)}`);
  assert.equal(r.stdout.trim(), 'OK', `U2 stdout: ${r.stdout.slice(0, 300)}`);
});

// ---------------------------------------------------------------------------
// U3: computeExpectedWords = median of alpha0 aligned counts
//
// Reproduces the 429-vs-441 c9 trap: alpha0 takes produce aligned counts
// [441, 441, 429, 441, 441]. Sorted: [429, 441, 441, 441, 441].
// Median (index 2 of 5) = 441, not 429.
// A naive mode or mean would still give 441 here, but median is specified
// because it is robust for even K and ties. Cross-check: reversed majority
// [429, 429, 441, 429, 429] -> median = 429 (not 441).
// ---------------------------------------------------------------------------

test('U3: computeExpectedWords = median of alpha0 aligned counts (429-vs-441 trap -> 441)', () => {
  // FAILS in RED: c9v2-gate-score.mjs does not exist.
  const prog = `
import { computeExpectedWords } from ${JSON.stringify(GATE_SCORE_MJS)};

// Reproduces the c9 trap: 4 takes aligned 441, 1 take aligned 429
// Median of [441,441,429,441,441] = 441 (take with 429 will be dropped)
const exp1 = computeExpectedWords([441, 441, 429, 441, 441]);
if (exp1 !== 441)
  throw new Error(\`U3 case1: expected 441 (resolves c9 trap); got \${exp1}\`);

// Reversed majority: 4 takes at 429, 1 at 441 -> median = 429
const exp2 = computeExpectedWords([429, 429, 441, 429, 429]);
if (exp2 !== 429)
  throw new Error(\`U3 case2: expected 429 (reversed majority); got \${exp2}\`);

// Uniform: all 20 -> median = 20
const exp3 = computeExpectedWords([20, 20, 20, 20, 20]);
if (exp3 !== 20)
  throw new Error(\`U3 case3: expected 20 (uniform); got \${exp3}\`);

// Even K=4: [429, 441, 441, 441] sorted -> median = avg(441,441) = 441
// (implementation must use lower-median for integer results, or the
//  convention must be documented; test accepts 441)
const exp4 = computeExpectedWords([429, 441, 441, 441]);
if (exp4 !== 441)
  throw new Error(\`U3 case4 (K=4): expected 441; got \${exp4}\`);

console.log('OK');
`;

  const r = spawnSync('node', ['--input-type=module'], {
    input: prog, encoding: 'utf8', timeout: 30_000, cwd: ROOT,
  });
  assert.equal(r.status, 0, `U3 expected exit 0; stderr:\n${r.stderr.slice(0, 600)}`);
  assert.equal(r.stdout.trim(), 'OK', `U3 stdout: ${r.stdout.slice(0, 300)}`);
});

// ---------------------------------------------------------------------------
// Additive guards (PASS in RED; must continue to pass after implementation)
// ---------------------------------------------------------------------------

// A1: test:pacing guard - ANCHOR_WPM must stay at 141.81...
test('A1 additive-guard: ANCHOR_WPM = 1493/631.7*60 = 141.81... (test:pacing unchanged)', () => {
  const expected = 1493 / 631.7 * 60; // 141.8139...
  assert.ok(
    Math.abs(ANCHOR_WPM - expected) < 1e-6,
    `ANCHOR_WPM expected ${expected}; got ${ANCHOR_WPM}`,
  );
});

// A2: c9 suite guard - judgeMechanism MECHANISM verdict unchanged
test('A2 additive-guard: judgeMechanism emits MECHANISM for articWpm drop + pauseHeld (c9 suite)', () => {
  const baseline = { articWpm: 155, pauseShare: 0.20, coverage: { ok: true } };
  const steered  = { articWpm: 145, pauseShare: 0.21, coverage: { ok: true } };
  const result = judgeMechanism(baseline, steered, {});
  assert.equal(result.verdict, 'MECHANISM', `expected MECHANISM; got ${result.verdict}`);
  assert.ok(result.articulationMoved, 'articulationMoved should be true');
  assert.ok(result.pauseHeld, 'pauseHeld should be true');
});

// A3: c7 suite guard - expandGrid scenes-only regression lock
test('A3 additive-guard: expandGrid scenes-only = exact pre-texts fixture (c7 suite)', () => {
  const cells = expandGrid({
    steps: [400],
    scales: [{ global: 1.0 }],
    cfgs: [1.5],
    scenes: [3, 5],
    takes: 5,
  });
  assert.deepStrictEqual(cells, [
    {
      id: 's0400-g1.00-cfg1.5',
      step: 400,
      scale: { global: 1.0 },
      cfg: 1.5,
      scenes: [3, 5],
      takes: 5,
    },
  ] satisfies SweepCell[],
  'scenes-only grid must expand to exact fixture (additive guard for c7 suite)',
  );
});
