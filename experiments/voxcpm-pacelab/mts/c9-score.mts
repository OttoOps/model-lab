#!/usr/bin/env node
// c9-score.mts - Mechanism scorer for candidate c9 activation/adapter steering.
// Reads paired baseline + steered cell dirs (c7 fa.json shape), decomposes
// per-take via gap-threshold method, judges mechanism, emits c9-decomp.json
// and a compact markdown table on stdout.
//
// Usage: node scripts/c9-score.mjs --baseline <dir> --steered <dir> --out <dir>

import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  pauseSegments as _pauseSegments,
  decomposeRender,
  wordCoverage,
  judgeMechanism,
  floorCv,
  ANCHOR_WPM,
  MIN_WPM,
  MAX_WPM,
  type AlignWord,
  type JudgeResult,
} from './lib/c9-decomp.mjs';

const __dirname = dirname(fileURLToPath(import.meta.url));

// ---------------------------------------------------------------------------
// Arg parsing
// ---------------------------------------------------------------------------

function flagVal(argv: string[], flag: string): string | undefined {
  const prefix = `--${flag}=`;
  for (let i = 0; i < argv.length; i++) {
    if (argv[i].startsWith(prefix)) return argv[i].slice(prefix.length);
    if (argv[i] === `--${flag}` && i + 1 < argv.length) return argv[i + 1];
  }
  return undefined;
}

// ---------------------------------------------------------------------------
// fa.json types (c7 shape)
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

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function mean(arr: number[]): number {
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

function fmt(n: number, d = 1): string {
  return isNaN(n) ? '-' : n.toFixed(d);
}

// ---------------------------------------------------------------------------
// Scene processing
// ---------------------------------------------------------------------------

interface TakeDecomp {
  take: number;
  wpm: number;
  articWpm: number;
  pauseShare: number;
  pauseTot: number;
  coverage: { expected: number; aligned: number; ok: boolean };
}

function processSceneTakes(
  scene: FaScene,
  expectedWords: number,
): TakeDecomp[] {
  const results: TakeDecomp[] = [];
  for (const take of scene.takes) {
    if (!take.words || take.wavSec === null || take.wavSec === undefined || take.wavSec <= 0) {
      continue;
    }
    const words = take.words;
    const decomp = decomposeRender({ nWords: words.length, wavSec: take.wavSec, words });
    const cov = wordCoverage(expectedWords, words);
    results.push({
      take: take.take,
      wpm: decomp.wpm,
      articWpm: decomp.articWpm,
      pauseShare: decomp.pauseShare,
      pauseTot: decomp.pauseTot,
      coverage: cov,
    });
  }
  return results;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  const baselineDir = flagVal(args, 'baseline');
  const steeredDir = flagVal(args, 'steered');
  const outDir = flagVal(args, 'out');

  if (!baselineDir || !steeredDir || !outDir) {
    console.error(
      'Usage: c9-score.mjs --baseline <dir> --steered <dir> --out <dir>',
    );
    process.exit(1);
  }

  const baselineFaPath = join(baselineDir, 'fa.json');
  if (!existsSync(baselineFaPath)) {
    console.error(`Error: fa.json not found in baseline dir: ${baselineFaPath}`);
    process.exit(1);
  }

  const steeredFaPath = join(steeredDir, 'fa.json');
  if (!existsSync(steeredFaPath)) {
    console.error(`Error: fa.json not found in steered dir: ${steeredFaPath}`);
    process.exit(1);
  }

  const baselineFa: FaJson = JSON.parse(readFileSync(baselineFaPath, 'utf8'));
  const steeredFa: FaJson = JSON.parse(readFileSync(steeredFaPath, 'utf8'));

  const sceneLabels = Object.keys(baselineFa.scenes).sort();

  // Per-scene decomposition + judgement
  const sceneResults: Record<string, {
    baseline: { takes: TakeDecomp[]; meanWpm: number; meanArticWpm: number; meanPauseShare: number; coverageOk: boolean };
    steered: { takes: TakeDecomp[]; meanWpm: number; meanArticWpm: number; meanPauseShare: number; coverageOk: boolean };
    judge: JudgeResult;
  }> = {};

  const sceneWpmsForCv: number[] = [];

  for (const label of sceneLabels) {
    const baselineScene = baselineFa.scenes[label];
    const steeredScene = steeredFa.scenes[label];
    if (!steeredScene) {
      console.warn(`[c9-score] scene ${label} missing from steered dir - skipping`);
      continue;
    }

    const expectedWords = baselineScene.cueWordCounts.reduce((a, b) => a + b, 0);

    const bTakes = processSceneTakes(baselineScene, expectedWords);
    const sTakes = processSceneTakes(steeredScene, expectedWords);

    if (bTakes.length === 0 || sTakes.length === 0) {
      console.warn(`[c9-score] scene ${label} has no valid takes in one or both dirs - skipping`);
      continue;
    }

    const bMeanWpm = mean(bTakes.map(t => t.wpm));
    const bMeanArticWpm = mean(bTakes.map(t => t.articWpm));
    const bMeanPauseShare = mean(bTakes.map(t => t.pauseShare));
    const bCoverageOk = bTakes.every(t => t.coverage.ok);

    const sMeanWpm = mean(sTakes.map(t => t.wpm));
    const sMeanArticWpm = mean(sTakes.map(t => t.articWpm));
    const sMeanPauseShare = mean(sTakes.map(t => t.pauseShare));
    const sCoverageOk = sTakes.every(t => t.coverage.ok);

    const baselineJudge = {
      articWpm: bMeanArticWpm,
      pauseShare: bMeanPauseShare,
      coverage: { ok: bCoverageOk },
    };
    const steeredJudge = {
      articWpm: sMeanArticWpm,
      pauseShare: sMeanPauseShare,
      coverage: { ok: sCoverageOk },
    };

    const judge = judgeMechanism(baselineJudge, steeredJudge, {});

    sceneWpmsForCv.push(sMeanWpm);

    sceneResults[label] = {
      baseline: {
        takes: bTakes,
        meanWpm: bMeanWpm,
        meanArticWpm: bMeanArticWpm,
        meanPauseShare: bMeanPauseShare,
        coverageOk: bCoverageOk,
      },
      steered: {
        takes: sTakes,
        meanWpm: sMeanWpm,
        meanArticWpm: sMeanArticWpm,
        meanPauseShare: sMeanPauseShare,
        coverageOk: sCoverageOk,
      },
      judge,
    };
  }

  const scenes = Object.keys(sceneResults);
  if (scenes.length === 0) {
    console.error('[c9-score] No scenes processed - nothing to score');
    process.exit(1);
  }

  // Aggregate verdict counts
  const verdictCounts: Record<string, number> = {};
  for (const s of scenes) {
    const v = sceneResults[s].judge.verdict;
    verdictCounts[v] = (verdictCounts[v] ?? 0) + 1;
  }

  // CV floor check (over steered scene mean wpms)
  const cvResult = sceneWpmsForCv.length >= 2
    ? floorCv(sceneWpmsForCv)
    : { cv: NaN, pass: false };

  // Build output JSON
  const output = {
    generatedAt: new Date().toISOString(),
    anchor: ANCHOR_WPM,
    band: [MIN_WPM, MAX_WPM] as [number, number],
    scenes: Object.fromEntries(
      scenes.map(label => [
        label,
        {
          baseline: sceneResults[label].baseline,
          steered: sceneResults[label].steered,
          verdict: sceneResults[label].judge.verdict,
          judge: sceneResults[label].judge,
        },
      ]),
    ),
    summary: {
      sceneCount: scenes.length,
      verdicts: verdictCounts,
      cvFloor: cvResult,
    },
  };

  writeFileSync(join(outDir, 'c9-decomp.json'), JSON.stringify(output, null, 2));

  // Compact markdown table to stdout
  const tableRows: string[] = [];
  tableRows.push('| scene | B.wpm | S.wpm | B.artic | S.artic | B.pause | S.pause | cov | verdict |');
  tableRows.push('|---|---|---|---|---|---|---|---|---|');
  for (const label of scenes) {
    const r = sceneResults[label];
    const covStr = r.baseline.coverageOk && r.steered.coverageOk ? 'ok' : 'BAD';
    tableRows.push(
      `| ${label} | ${fmt(r.baseline.meanWpm)} | ${fmt(r.steered.meanWpm)} ` +
      `| ${fmt(r.baseline.meanArticWpm)} | ${fmt(r.steered.meanArticWpm)} ` +
      `| ${fmt(r.baseline.meanPauseShare * 100)}% | ${fmt(r.steered.meanPauseShare * 100)}% ` +
      `| ${covStr} | ${r.judge.verdict} |`,
    );
  }
  console.log(tableRows.join('\n'));
  console.log('');
  console.log(`[c9-score] ${scenes.length} scene(s) scored. verdicts: ${JSON.stringify(verdictCounts)}`);
}

if (
  process.argv[1].endsWith('c9-score.mjs') ||
  process.argv[1].endsWith('c9-score.mts')
) {
  main().catch(e => {
    console.error(e);
    process.exit(1);
  });
}
