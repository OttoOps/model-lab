#!/usr/bin/env node
// c9v2-gate-score.mts - Gate scorer for c9v2 probe candidates.
//
// Reads paired gate session cell dirs (c7 fa.json shape), computes per-text
// per-condition decompositions, emits gate-report.json (per-probe verdict
// PASS / PASS_WITH_CAVEAT / FAIL / INVALID with full per-seed deltas) plus a
// compact markdown table to stdout for the phase5 findings doc.
//
// This scorer's verdict - not raw wpm - is the sole authorization for any
// sweep-scale GPU spend.
//
// Usage:
//   node scripts/c9v2-gate-score.mjs \
//     --alpha0 <dir> \
//     --probe-pos <dir> \
//     --probe-neg <dir> \
//     --random <dir> \
//     --out <dir>

import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

import { decomposeRender, type AlignWord } from './lib/c9-decomp.mjs';
import {
  TAKE_SEEDS,
  computeNoiseBand,
  computePairedDeltas,
  computeExpectedWords,
} from './lib/c9v2-gate.mjs';

// Re-export pure functions so tests can import them from this module.
export { TAKE_SEEDS, computeNoiseBand, computePairedDeltas, computeExpectedWords };

const __dirname = dirname(fileURLToPath(import.meta.url));

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

interface FaTake {
  take: number;
  wavSec: number | null;
  words: AlignWord[] | null;
}

interface FaScene {
  cueWordCounts: number[];
  takes: FaTake[];
}

interface FaJson {
  scenes: Record<string, FaScene>;
}

export type Verdict = 'PASS' | 'FAIL' | 'PASS_WITH_CAVEAT' | 'INVALID';

export interface JudgeProbeResult {
  verdict: Verdict;
  noiseBand: number;
  P1: boolean;
  P2: boolean;
  P3: boolean;
  P4: boolean;
  randomMovedFlag: boolean;
  validSeedCount: number;
  invalidReason?: string;
  backupSeed?: number;
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

function readFa(dir: string): FaJson {
  return JSON.parse(readFileSync(join(dir, 'fa.json'), 'utf8')) as FaJson;
}

interface TakeStat {
  takeIndex: number;
  articWpm: number;           // mean articWpm over all texts for this take
  alignedNByText: Map<string, number>; // textId -> aligned word count
}

/**
 * Extract per-take stats from a fa.json.
 * Returns stats sorted by take index (ascending).
 */
function extractTakeStats(fa: FaJson): TakeStat[] {
  const byTake = new Map<number, { wpms: number[]; alignedN: Map<string, number> }>();

  for (const [textId, scene] of Object.entries(fa.scenes)) {
    for (const take of scene.takes) {
      if (
        !take.words ||
        take.wavSec === null ||
        take.wavSec === undefined ||
        take.wavSec <= 0
      ) {
        continue;
      }
      const words: AlignWord[] = take.words;
      const wavSec: number = take.wavSec;
      const nWords = words.length;
      const { articWpm } = decomposeRender({ nWords, wavSec, words });

      if (!byTake.has(take.take)) {
        byTake.set(take.take, { wpms: [], alignedN: new Map() });
      }
      const entry = byTake.get(take.take)!;
      entry.wpms.push(articWpm);
      entry.alignedN.set(textId, nWords);
    }
  }

  return [...byTake.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([takeIndex, entry]) => ({
      takeIndex,
      articWpm: entry.wpms.reduce((a, b) => a + b, 0) / entry.wpms.length,
      alignedNByText: entry.alignedN,
    }));
}

function arr_mean(xs: number[]): number {
  return xs.reduce((a, b) => a + b, 0) / xs.length;
}

// ---------------------------------------------------------------------------
// judgeProbe
// ---------------------------------------------------------------------------

/**
 * Judge whether a probe direction produces real, deconfounded rate movement.
 *
 * Criteria (P1-P4):
 *   P1: |mean_delta_pos| > effectiveBand
 *       (effectiveBand = noiseBand * 1.5 when randomMovedFlag, else noiseBand)
 *   P2: >= 80 % of valid seeds have consistent sign with mean_delta_pos
 *   P3: |mean_delta_pos| > |mean_delta_random|
 *   P4: probe- moves in the strictly opposite direction to probe+
 *
 * Verdicts:
 *   PASS             P1 && P2 && P3 && P4
 *   PASS_WITH_CAVEAT P1 && P2 && P3 && !P4
 *   FAIL             any of P1, P2, P3 false
 *   INVALID          valid seed count < 4 (coverage failure)
 */
export function judgeProbe(opts: {
  alpha0Dir: string;
  probePosDir: string;
  probeNegDir: string;
  randomDir: string;
}): JudgeProbeResult {
  const alpha0Fa  = readFa(opts.alpha0Dir);
  const probePosfa = readFa(opts.probePosDir);
  const probeNegFa = readFa(opts.probeNegDir);
  const randomFa  = readFa(opts.randomDir);

  const alpha0Stats   = extractTakeStats(alpha0Fa);
  const probePosStats = extractTakeStats(probePosfa);
  const probeNegStats = extractTakeStats(probeNegFa);
  const randomStats   = extractTakeStats(randomFa);

  const K       = alpha0Stats.length;
  const textIds = Object.keys(alpha0Fa.scenes);

  // Per-text expected word count: lower-median of alpha0 aligned counts.
  const expectedWordsPerText = new Map<string, number>();
  for (const textId of textIds) {
    const scene = alpha0Fa.scenes[textId];
    const counts = scene.takes
      .filter(t => t.words !== null)
      .map(t => (t.words as AlignWord[]).length);
    if (counts.length > 0) {
      expectedWordsPerText.set(textId, computeExpectedWords(counts));
    }
  }

  // Build lookup maps for the three probe conditions.
  const probePosMap = new Map(probePosStats.map(s => [s.takeIndex, s]));
  const probeNegMap = new Map(probeNegStats.map(s => [s.takeIndex, s]));
  const randomMap   = new Map(randomStats.map(s => [s.takeIndex, s]));

  // Validate each take: valid iff probePos aligned == expected for ALL texts,
  // AND data is present in all three probe conditions.
  const validIndices: number[] = [];
  for (let i = 0; i < K; i++) {
    const takeIdx     = alpha0Stats[i].takeIndex;
    const probePosStat = probePosMap.get(takeIdx);
    const probeNegStat = probeNegMap.get(takeIdx);
    const randomStat   = randomMap.get(takeIdx);
    if (!probePosStat || !probeNegStat || !randomStat) continue;

    let valid = true;
    for (const textId of textIds) {
      const expected = expectedWordsPerText.get(textId);
      const aligned  = probePosStat.alignedNByText.get(textId);
      if (expected === undefined || aligned === undefined || aligned !== expected) {
        valid = false;
        break;
      }
    }
    if (valid) validIndices.push(i);
  }

  const validSeedCount = validIndices.length;

  if (validSeedCount < 4) {
    return {
      verdict: 'INVALID',
      noiseBand: 3.0,
      P1: false,
      P2: false,
      P3: false,
      P4: false,
      randomMovedFlag: false,
      validSeedCount,
      invalidReason: `coverage: only ${validSeedCount} valid seeds (need >= 4)`,
      backupSeed: TAKE_SEEDS[K],
    };
  }

  // Noise band from all K alpha=0 rates.
  const alpha0Rates = alpha0Stats.map(s => s.articWpm);
  const noiseBand   = computeNoiseBand(alpha0Rates);

  // Rate arrays for valid seeds only.
  const validAlpha0Rates  = validIndices.map(i => alpha0Stats[i].articWpm);
  const validProbePosRates = validIndices.map(i =>
    probePosMap.get(alpha0Stats[i].takeIndex)!.articWpm);
  const validProbeNegRates = validIndices.map(i =>
    probeNegMap.get(alpha0Stats[i].takeIndex)!.articWpm);
  const validRandomRates   = validIndices.map(i =>
    randomMap.get(alpha0Stats[i].takeIndex)!.articWpm);

  const deltasPos  = computePairedDeltas(validAlpha0Rates, validProbePosRates);
  const deltasNeg  = computePairedDeltas(validAlpha0Rates, validProbeNegRates);
  const deltasRand = computePairedDeltas(validAlpha0Rates, validRandomRates);

  const meanDeltaPos  = arr_mean(deltasPos);
  const meanDeltaNeg  = arr_mean(deltasNeg);
  const meanDeltaRand = arr_mean(deltasRand);

  // Random artifact flag: random control itself exceeds the noise band.
  const randomMovedFlag = Math.abs(meanDeltaRand) >= noiseBand;

  // Tighten the criterion when a random confound is detected.
  const effectiveBand = randomMovedFlag ? noiseBand * 1.5 : noiseBand;

  // P1: mean probe-positive delta exceeds effective band.
  const P1 = Math.abs(meanDeltaPos) > effectiveBand;

  // P2: >= 80 % of valid seeds have the same sign as the mean delta.
  const expectedSign      = meanDeltaPos >= 0 ? 1 : -1;
  const consistentCount   = deltasPos.filter(d => d * expectedSign > 0).length;
  const requiredConsistent = Math.ceil(0.8 * validSeedCount);
  const P2 = consistentCount >= requiredConsistent;

  // P3: probe-positive delta beats the random control in magnitude.
  const P3 = Math.abs(meanDeltaPos) > Math.abs(meanDeltaRand);

  // P4: probe-negative moves in the strictly opposite direction.
  const P4 = meanDeltaNeg * meanDeltaPos < 0;

  let verdict: Verdict;
  if (!P1 || !P2 || !P3) {
    verdict = 'FAIL';
  } else if (P4) {
    verdict = 'PASS';
  } else {
    verdict = 'PASS_WITH_CAVEAT';
  }

  return { verdict, noiseBand, P1, P2, P3, P4, randomMovedFlag, validSeedCount };
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

function flagVal(argv: string[], flag: string): string | undefined {
  const prefix = `--${flag}=`;
  for (let i = 0; i < argv.length; i++) {
    if (argv[i].startsWith(prefix)) return argv[i].slice(prefix.length);
    if (argv[i] === `--${flag}` && i + 1 < argv.length) return argv[i + 1];
  }
  return undefined;
}

function main(): void {
  const args       = process.argv.slice(2);
  const alpha0Dir  = flagVal(args, 'alpha0');
  const probePosDir = flagVal(args, 'probe-pos');
  const probeNegDir = flagVal(args, 'probe-neg');
  const randomDir  = flagVal(args, 'random');
  const outDir     = flagVal(args, 'out');

  if (!alpha0Dir || !probePosDir || !probeNegDir || !randomDir || !outDir) {
    console.error(
      'Usage: c9v2-gate-score.mjs --alpha0 <dir> --probe-pos <dir> ' +
      '--probe-neg <dir> --random <dir> --out <dir>',
    );
    process.exit(1);
  }

  const result = judgeProbe({ alpha0Dir, probePosDir: probePosDir, probeNegDir: probeNegDir, randomDir });

  mkdirSync(outDir, { recursive: true });
  const reportPath = join(outDir, 'gate-report.json');
  writeFileSync(reportPath, JSON.stringify(result, null, 2) + '\n');
  console.log(`gate-report -> ${reportPath}`);

  // Compact markdown table for the phase5 findings doc.
  const rows: [string, string][] = [
    ['P1 (movement > band)',  result.P1 ? 'PASS' : 'FAIL'],
    ['P2 (sign consistency)', result.P2 ? 'PASS' : 'FAIL'],
    ['P3 (beats random)',     result.P3 ? 'PASS' : 'FAIL'],
    ['P4 (bidirectional)',    result.P4 ? 'PASS' : 'FAIL'],
    ['random artifact flag',  result.randomMovedFlag ? 'TRUE' : 'false'],
    ['valid seeds',           String(result.validSeedCount)],
    ['noise band',            result.noiseBand.toFixed(2) + ' wpm'],
    ['verdict',               result.verdict],
  ];

  const lines = [
    '| criterion | result |',
    '|---|---|',
    ...rows.map(([k, v]) => `| ${k} | ${v} |`),
  ];
  console.log(lines.join('\n'));
}

if (
  process.argv[1] !== undefined && (
    process.argv[1].endsWith('c9v2-gate-score.mjs') ||
    process.argv[1].endsWith('c9v2-gate-score.mts')
  )
) {
  main();
}
