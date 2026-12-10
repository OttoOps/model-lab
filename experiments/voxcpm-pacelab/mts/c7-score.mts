#!/usr/bin/env node
// c7-score.mts - Scorer for c7 LoRA scale sweep output.
// Usage: node scripts/c7-score.mjs --out <dir> [--report <md-path>]

import { readdirSync, existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  overallWpm,
  articWpm as computeArticWpm,
  pauseShare as computePauseShare,
  perCueRates,
  sampleCv,
  rankCells,
  ANCHOR_WPM,
  MIN_WPM,
  MAX_WPM,
  inBand,
  type CellMetrics,
  type AlignWord,
} from './lib/c7-metrics.mjs';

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
// Types
// ---------------------------------------------------------------------------

interface CellJson {
  id: string;
  step?: number;
  scale?: Record<string, number>;
  cfg?: number;
  ckptDir: string;
  [k: string]: unknown;
}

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

interface ScoredCell extends CellMetrics {
  rank: number;
  step: number | undefined;
  scale: Record<string, number>;
  cfg: number | undefined;
  ckptDir: string;
  takeSpread: [number, number];
  flags: string[];
  eligible: boolean;
  unreliable: boolean;
  score: number;
}

// ---------------------------------------------------------------------------
// Scale helpers
// ---------------------------------------------------------------------------

/**
 * Resolve lm/dit from a scale spec using the same semantics as
 * lora_scale.resolve_scales: per-component override wins, else global, else 1.0.
 */
function resolveScales(scale: Record<string, number>): { lm: number; dit: number } {
  const g = scale['global'];
  const lm = scale['lm'] ?? g ?? 1.0;
  const dit = scale['dit'] ?? g ?? 1.0;
  return { lm, dit };
}

function hasOverdriveScale(scale: Record<string, number>): boolean {
  return Object.values(scale).some(v => v > 1.0);
}

function isAllZeroScale(scale: Record<string, number>): boolean {
  const vals = Object.values(scale);
  return vals.length > 0 && vals.every(v => v === 0.0);
}

// ---------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------

function fmt(n: number, d = 1): string {
  return isNaN(n) ? '-' : n.toFixed(d);
}

// ---------------------------------------------------------------------------
// Markdown builder
// ---------------------------------------------------------------------------

function buildMarkdown(cells: ScoredCell[], mergeCmd: string): string {
  const winner = cells[0];
  const lines: string[] = [];

  lines.push('# C7 LoRA Scale Sweep - Leaderboard');
  lines.push('');
  lines.push(`Generated: ${new Date().toISOString()}`);
  lines.push(`Anchor: ${ANCHOR_WPM.toFixed(2)} wpm | Band: [${MIN_WPM.toFixed(1)}, ${MAX_WPM.toFixed(1)}] wpm`);
  lines.push('');

  // Winner block
  if (winner) {
    lines.push('## Winner');
    lines.push('');
    lines.push(`**${winner.id}**`);
    lines.push('');
    lines.push(`- meanWpm: ${fmt(winner.meanWpm, 2)}`);
    lines.push(`- articWpm: ${fmt(winner.articWpm, 2)}`);
    lines.push(`- pauseShare: ${fmt(winner.pauseShare * 100, 1)}%`);
    lines.push(`- perCueCv: ${fmt(winner.perCueCv * 100, 1)}%`);
    lines.push(`- takesAligned: ${winner.takesAligned}`);
    lines.push(`- flags: ${winner.flags.join(', ') || 'none'}`);
    lines.push('');
    lines.push(
      '> **EAR CHECK REQUIRED: listen against assets/voice/narrator-gold.wav before accepting**'
    );
    lines.push('');
    lines.push('### Merge command');
    lines.push('');
    lines.push('```sh');
    lines.push(mergeCmd);
    lines.push('```');
    lines.push('');
  }

  // Ranked table
  lines.push('## Ranked Table');
  lines.push('');
  const headers = [
    'rank', 'id', 'step', 'scale', 'cfg',
    'meanWpm', 'delta%', 'articWpm', 'pauseShare', 'perCueCv',
    'takeSpread', 'flags',
  ];
  lines.push('| ' + headers.join(' | ') + ' |');
  lines.push('| ' + headers.map(() => '---').join(' | ') + ' |');

  for (const c of cells) {
    const delta = (c.meanWpm / ANCHOR_WPM - 1) * 100;
    const scaleStr = JSON.stringify(c.scale);
    const spreadStr = `[${fmt(c.takeSpread[0], 1)}, ${fmt(c.takeSpread[1], 1)}]`;
    const row = [
      String(c.rank),
      c.id,
      String(c.step ?? '-'),
      scaleStr,
      String(c.cfg ?? '-'),
      fmt(c.meanWpm, 2),
      (delta >= 0 ? '+' : '') + fmt(delta, 1),
      fmt(c.articWpm, 2),
      fmt(c.pauseShare * 100, 1) + '%',
      fmt(c.perCueCv * 100, 1) + '%',
      spreadStr,
      c.flags.join(',') || '-',
    ];
    lines.push('| ' + row.join(' | ') + ' |');
  }

  lines.push('');
  return lines.join('\n');
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  const outDir = flagVal(args, 'out');
  const reportPath = flagVal(args, 'report');

  if (!outDir) {
    console.error('Usage: c7-score.mjs --out <dir> [--report <md-path>]');
    process.exit(1);
  }

  if (!existsSync(outDir)) {
    console.error(`No cells found: output dir does not exist: ${outDir}`);
    process.exit(1);
  }

  // Scan for cell dirs containing both cell.json and fa.json
  const entries = readdirSync(outDir, { withFileTypes: true });
  const cellDirs: string[] = [];
  for (const e of entries) {
    if (!e.isDirectory()) continue;
    const cellPath = join(outDir, e.name);
    const hasCellJson = existsSync(join(cellPath, 'cell.json'));
    const hasFaJson = existsSync(join(cellPath, 'fa.json'));
    if (hasCellJson && hasFaJson) {
      cellDirs.push(cellPath);
    } else {
      console.warn(
        `[c7-score] skipping ${e.name}: missing ${!hasCellJson ? 'cell.json' : 'fa.json'}`
      );
    }
  }

  if (cellDirs.length === 0) {
    console.error(
      `No cells found (0 cells): ${outDir} has no dirs with both cell.json and fa.json`
    );
    process.exit(1);
  }

  // Process each cell
  const rawMetrics: Array<CellMetrics & {
    step: number | undefined;
    scale: Record<string, number>;
    cfg: number | undefined;
    ckptDir: string;
    takeSpread: [number, number];
  }> = [];

  for (const cellDir of cellDirs) {
    const cellJson: CellJson = JSON.parse(
      readFileSync(join(cellDir, 'cell.json'), 'utf8')
    );
    const faJson: FaJson = JSON.parse(
      readFileSync(join(cellDir, 'fa.json'), 'utf8')
    );

    const id = cellJson.id;
    const scale: Record<string, number> = cellJson.scale ?? {};
    const cfg = cellJson.cfg;
    const step = cellJson.step;
    const ckptDir = cellJson.ckptDir;

    // Per-scene metric accumulation
    const sceneLabels = Object.keys(faJson.scenes);
    const sceneWpmLists: number[][] = [];  // [scene][take] wpm
    const allArticWpms: number[] = [];
    const allPauseShares: number[] = [];
    const allPerCueWpms: number[] = [];
    const alignedCountsPerScene: number[] = [];
    // takeIdx -> wpms across scenes (for takeSpread)
    const perTakeMeanWpms = new Map<number, number[]>();

    for (const label of sceneLabels) {
      const scene = faJson.scenes[label];
      const cueWordCounts = scene.cueWordCounts;
      const sceneTakeWpms: number[] = [];

      for (const takeDat of scene.takes) {
        if (takeDat.words === null || takeDat.words === undefined) continue;
        const words = takeDat.words;
        const wavSec = takeDat.wavSec;
        if (wavSec === null || wavSec === undefined || wavSec <= 0) continue;

        const nWords = words.length;
        const wpm = overallWpm(nWords, wavSec);
        const aWpm = computeArticWpm(nWords, words);
        const pShare = computePauseShare(words, wavSec);

        sceneTakeWpms.push(wpm);
        allArticWpms.push(aWpm);
        allPauseShares.push(pShare);

        // Per-cue rates - skip on word-count mismatch
        try {
          const rates = perCueRates(words, cueWordCounts);
          for (const r of rates) {
            allPerCueWpms.push(r.wpm);
          }
        } catch {
          // word count mismatch - skip per-cue contribution for this take
        }

        // Accumulate per-take wpm (for takeSpread: mean wpm per take across scenes)
        const takeIdx = takeDat.take;
        if (!perTakeMeanWpms.has(takeIdx)) perTakeMeanWpms.set(takeIdx, []);
        perTakeMeanWpms.get(takeIdx)!.push(wpm);
      }

      sceneWpmLists.push(sceneTakeWpms);
      alignedCountsPerScene.push(sceneTakeWpms.length);
    }

    // sceneWpms: mean wpm per scene across aligned takes
    const sceneWpms = sceneWpmLists.map(arr =>
      arr.length > 0 ? arr.reduce((a, b) => a + b, 0) / arr.length : NaN
    );

    const validSceneWpms = sceneWpms.filter(w => !isNaN(w));
    const meanWpm =
      validSceneWpms.length > 0
        ? validSceneWpms.reduce((a, b) => a + b, 0) / validSceneWpms.length
        : NaN;

    const articWpmVal =
      allArticWpms.length > 0
        ? allArticWpms.reduce((a, b) => a + b, 0) / allArticWpms.length
        : NaN;

    const pauseShareVal =
      allPauseShares.length > 0
        ? allPauseShares.reduce((a, b) => a + b, 0) / allPauseShares.length
        : NaN;

    // perCueCv requires >= 2 values for sampleCv (n-1 denominator)
    const perCueCvVal =
      allPerCueWpms.length >= 2 ? sampleCv(allPerCueWpms) : 0;

    const takesAligned =
      alignedCountsPerScene.length > 0 ? Math.min(...alignedCountsPerScene) : 0;

    // takeSpread: [min, max] of per-take mean wpm across scenes
    const takeIndices = Array.from(perTakeMeanWpms.keys()).sort((a, b) => a - b);
    const takeMeans = takeIndices.map(k => {
      const arr = perTakeMeanWpms.get(k)!;
      return arr.reduce((a, b) => a + b, 0) / arr.length;
    });
    const takeSpread: [number, number] =
      takeMeans.length > 0
        ? [Math.min(...takeMeans), Math.max(...takeMeans)]
        : [meanWpm, meanWpm];

    rawMetrics.push({
      id,
      meanWpm,
      sceneWpms,
      articWpm: articWpmVal,
      pauseShare: pauseShareVal,
      perCueCv: perCueCvVal,
      takesAligned,
      step,
      scale,
      cfg,
      ckptDir,
      takeSpread,
    });
  }

  // Rank cells (uses CellMetrics subset)
  const ranked = rankCells(rawMetrics);

  // Build final scored cells with rank and flags
  const scoredCells: ScoredCell[] = ranked.map((cell, i) => {
    const raw = rawMetrics.find(m => m.id === cell.id)!;
    const rank = i + 1;
    const flags: string[] = [];

    // UNRELIABLE: takesAligned < 3
    if (cell.takesAligned < 3) flags.push('UNRELIABLE');

    // OUT_OF_BAND: meanWpm out of band OR any scene out of band
    if (!inBand(cell.meanWpm) || cell.sceneWpms.some(w => !inBand(w))) {
      flags.push('OUT_OF_BAND');
    }

    // EAR_CHECK: rank 1, or any scale multiplier > 1.0, or all-zero scale
    if (rank === 1 || hasOverdriveScale(raw.scale) || isAllZeroScale(raw.scale)) {
      flags.push('EAR_CHECK');
    }

    return {
      ...cell,
      rank,
      step: raw.step,
      scale: raw.scale,
      cfg: raw.cfg,
      ckptDir: raw.ckptDir,
      takeSpread: raw.takeSpread,
      flags,
    };
  });

  const winner = scoredCells[0];

  // Build merge command for winner
  const winnerResolved = resolveScales(winner.scale);
  const mergeCmd = [
    '/srv/src/voxcpm/.venv/bin/python',
    'scripts/lib/merge-voxcpm-lora.py',
    '--lora', winner.ckptDir,
    '--scale-lm', String(winnerResolved.lm),
    '--scale-dit', String(winnerResolved.dit),
    '--out', '/srv/models/voxcpm2-narrator-c7',
  ].join(' ');

  // Write leaderboard.json
  const leaderboard = {
    generatedAt: new Date().toISOString(),
    anchor: ANCHOR_WPM,
    band: [MIN_WPM, MAX_WPM] as [number, number],
    cells: scoredCells.map(c => ({
      rank: c.rank,
      id: c.id,
      step: c.step,
      scale: c.scale,
      cfg: c.cfg,
      meanWpm: c.meanWpm,
      articWpm: c.articWpm,
      pauseShare: c.pauseShare,
      perCueCv: c.perCueCv,
      takesAligned: c.takesAligned,
      takeSpread: c.takeSpread,
      flags: c.flags,
      eligible: c.eligible,
      unreliable: c.unreliable,
      score: c.score,
    })),
    winner: { id: winner.id, rank: winner.rank },
  };

  writeFileSync(join(outDir, 'leaderboard.json'), JSON.stringify(leaderboard, null, 2));

  // Write leaderboard.md
  const md = buildMarkdown(scoredCells, mergeCmd);
  writeFileSync(join(outDir, 'leaderboard.md'), md);

  // Optionally copy to report path
  if (reportPath) {
    writeFileSync(reportPath, md);
  }

  console.log(
    `[c7-score] done: ${scoredCells.length} cells ranked. Winner: ${winner.id}`
  );
}

// Guard: only run main when executed directly
if (
  process.argv[1].endsWith('c7-score.mjs') ||
  process.argv[1].endsWith('c7-score.mts')
) {
  main().catch(e => {
    console.error(e);
    process.exit(1);
  });
}
