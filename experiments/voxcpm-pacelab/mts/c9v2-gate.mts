#!/usr/bin/env node
// c9v2-gate.mts - Validation gate runner for c9v2 probe candidates.
//
// Builds a session grid (shared alpha=0 cell + random-direction control cells +
// per-probe +-alpha cells) and shells c7-sweep.mjs per probe stage.
//
// Usage:
//   node scripts/c9v2-gate.mjs \
//     --probes <probe1.pt,probe2.pt,...> \
//     --random <rnd.pt> \
//     --out <dir> \
//     [--texts <texts.json>] \
//     [--takes <N>] \
//     [--alphas <a,b,...>] \
//     [--dry-run] \
//     [--skip-gpu-check]

import { join, dirname, basename } from 'node:path';
import { fileURLToPath } from 'node:url';
import { writeFileSync, mkdirSync, readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import type { SweepCell } from './c7-sweep.mjs';

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = join(__dirname, '..');

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface ProbeSpec {
  id: string;
  vector: string;
}

export interface GateGridParams {
  probes: ProbeSpec[];
  randomVectorPath: string;
  texts: Array<{ id: string; text: string }>;
  takes?: number;
  alphas?: number[];
}

// ---------------------------------------------------------------------------
// buildGateGrid
// ---------------------------------------------------------------------------

/**
 * Build the full session grid for a c9v2 gate run.
 *
 * Grid structure for N probes, alphas=[2,6]:
 *   1   shared alpha=0 cell  (no steer)
 *   2   random-control cells (+2, +6 using randomVectorPath)
 *   N*4 per-probe cells      (+2, -2, +6, -6 for each probe.vector)
 *
 * All cells carry takes, texts=verbatim input texts.
 * All cell ids are unique; per-probe ids contain probe.id.
 */
export function buildGateGrid({
  probes,
  randomVectorPath,
  texts,
  takes = 5,
  alphas = [2, 6],
}: GateGridParams): SweepCell[] {
  const cells: SweepCell[] = [];

  // 1. Shared alpha=0 cell (no steer)
  cells.push({
    id: 'gate-alpha0',
    scale: { global: 1.0 },
    cfg: 1.5,
    scenes: [],
    takes,
    texts,
  });

  // 2. Random-control cells (positive alphas only)
  for (const alpha of alphas) {
    const signStr = alpha >= 0 ? '+' : '';
    cells.push({
      id: `gate-rnd-a${signStr}${alpha.toFixed(2)}`,
      scale: { global: 1.0 },
      cfg: 1.5,
      scenes: [],
      takes,
      texts,
      steer: { vector: randomVectorPath, alpha },
    });
  }

  // 3. Per-probe cells: +alpha and -alpha for each alpha, for each probe
  for (const probe of probes) {
    for (const alpha of alphas) {
      for (const sign of [1, -1]) {
        const a = alpha * sign;
        const signStr = a >= 0 ? '+' : '';
        cells.push({
          id: `gate-${probe.id}-a${signStr}${a.toFixed(2)}`,
          scale: { global: 1.0 },
          cfg: 1.5,
          scenes: [],
          takes,
          texts,
          steer: { vector: probe.vector, alpha: a },
        });
      }
    }
  }

  return cells;
}

// ---------------------------------------------------------------------------
// CLI helpers
// ---------------------------------------------------------------------------

function flagVal(argv: string[], flag: string): string | undefined {
  const prefix = `--${flag}=`;
  for (let i = 0; i < argv.length; i++) {
    if (argv[i].startsWith(prefix)) return argv[i].slice(prefix.length);
    if (argv[i] === `--${flag}` && i + 1 < argv.length) return argv[i + 1];
  }
  return undefined;
}

function hasFlag(argv: string[], flag: string): boolean {
  return argv.includes(`--${flag}`);
}

// ---------------------------------------------------------------------------
// CLI main
// ---------------------------------------------------------------------------

async function main(): Promise<void> {
  const args = process.argv.slice(2);

  const probesArg = flagVal(args, 'probes');
  const randomArg = flagVal(args, 'random');
  const outDir = flagVal(args, 'out');
  const textsArg = flagVal(args, 'texts');
  const takesArg = flagVal(args, 'takes');
  const alphasArg = flagVal(args, 'alphas');
  const dryRun = hasFlag(args, 'dry-run');
  const skipGpuCheck = hasFlag(args, 'skip-gpu-check');

  if (!probesArg || !randomArg || !outDir) {
    console.error(
      'Usage: c9v2-gate.mjs --probes <p1.pt,p2.pt,...> --random <rnd.pt> --out <dir>\n' +
      '  [--texts <texts.json>] [--takes <N>] [--alphas <a,b,...>]\n' +
      '  [--dry-run] [--skip-gpu-check]'
    );
    process.exit(1);
  }

  // Parse probes: each entry is a path; derive id from basename without extension
  const probes: ProbeSpec[] = probesArg.split(',').map(p => ({
    id: basename(p).replace(/\.[^.]+$/, ''),
    vector: p.trim(),
  }));

  const randomVectorPath = randomArg;

  // Parse texts: JSON file of [{id, text}] or use built-in micro-texts
  let texts: Array<{ id: string; text: string }>;
  if (textsArg) {
    texts = JSON.parse(readFileSync(textsArg, 'utf8')) as Array<{ id: string; text: string }>;
  } else {
    texts = [
      { id: 'micro-01', text: 'Pack my box with five dozen liquor jugs on the shelf.' },
      { id: 'micro-02', text: 'How vexingly quick daft zebras jump near the pond.' },
      { id: 'micro-03', text: 'The five boxing wizards jump quickly over the lazy dog.' },
      { id: 'micro-04', text: 'Sphinx of black quartz, judge my vow for good measure.' },
      { id: 'micro-05', text: 'Two driven jocks help fax my big quiz from the tower.' },
    ];
  }

  const takes = takesArg ? parseInt(takesArg, 10) : 5;
  const alphas = alphasArg ? alphasArg.split(',').map(Number) : [2, 6];

  const cells = buildGateGrid({ probes, randomVectorPath, texts, takes, alphas });

  mkdirSync(outDir, { recursive: true });

  // Write session grid JSON (all cells in rank order)
  const sessionGridPath = join(outDir, 'session-grid.json');
  writeFileSync(sessionGridPath, JSON.stringify(cells, null, 2) + '\n');
  console.log(`[c9v2-gate] session grid -> ${sessionGridPath} (${cells.length} cells)`);

  if (dryRun) {
    console.log('[c9v2-gate] dry-run: exiting before GPU work');
    return;
  }

  // Shell c7-sweep.mjs per probe stage.
  // Stage 0: alpha=0 + random-ctrl cells (baseline)
  // Stage 1..N: per-probe cells for probe[i]
  const C7_SWEEP = join(__dirname, 'c7-sweep.mjs');

  // Baseline stage: alpha=0 + random-ctrl
  const baselineCells = cells.filter(c => !c.steer || c.steer.vector === randomVectorPath);
  const baselineGridPath = join(outDir, 'grid-baseline.json');
  writeFileSync(baselineGridPath, JSON.stringify({
    model: '',
    scales: [{ global: 1.0 }],
    cfgs: [1.5],
    cells: baselineCells,
  }, null, 2));

  // Per-probe stages
  for (const probe of probes) {
    const probeCells = cells.filter(c => c.steer?.vector === probe.vector);
    const probeGridPath = join(outDir, `grid-${probe.id}.json`);
    writeFileSync(probeGridPath, JSON.stringify({
      model: '',
      scales: [{ global: 1.0 }],
      cfgs: [1.5],
      cells: probeCells,
    }, null, 2));

    const probeOutDir = join(outDir, `probe-${probe.id}`);
    mkdirSync(probeOutDir, { recursive: true });

    console.log(`[c9v2-gate] running probe stage: ${probe.id}`);
    const r = spawnSync(
      'node',
      [
        C7_SWEEP,
        '--grid', probeGridPath,
        '--out', probeOutDir,
        '--ckpt-root', outDir,
        ...(skipGpuCheck ? ['--skip-gpu-check'] : []),
      ],
      { stdio: 'inherit' }
    );

    if (r.status !== 0) {
      console.error(`[c9v2-gate] probe ${probe.id} stage failed (exit ${r.status})`);
      // Continue to next probe - early-stop marker written per cell by c7-sweep
    }
  }

  console.log('[c9v2-gate] all probe stages complete');
}

// Guard: only run main when executed directly
if (
  process.argv[1] !== undefined && (
    process.argv[1].endsWith('c9v2-gate.mjs') ||
    process.argv[1].endsWith('c9v2-gate.mts')
  )
) {
  main().catch(e => {
    console.error(e);
    process.exit(1);
  });
}
