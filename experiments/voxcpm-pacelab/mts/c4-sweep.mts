#!/usr/bin/env node
// c4-sweep.mts - Segmented-generation sweep harness for candidate c4.
// Extends c7-sweep with a 'segments' axis that crosses base cells with
// per-segment generation strategies: segScene (c7 compat), segCue (per-cue),
// segW025 (sentence-boundary 25-word windows).
//
// Real mode generates each segment independently, assembles take-aligned scenes
// (assembled take k = crossfade-concat of all segments' take k, zero gaps),
// runs FA on assembled scenes, and writes fa.json + segments.json per cell.
//
// Usage:
//   node scripts/c4-sweep.mjs --grid <grid.json> --out <dir> [--ckpt-root <dir>]
//                              [--dry-run] [--force] [--skip-gpu-check]

import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  existsSync,
  mkdirSync,
  writeFileSync,
  readFileSync,
  createWriteStream,
} from 'node:fs';
import { spawnSync, spawn } from 'node:child_process';

// Reuse c7-sweep rather than forking it.
import {
  expandGrid as c7ExpandGrid,
  buildCellPlan as c7BuildCellPlan,
  resolveCkptDir,
  type GridParams,
  type ScaleSpec,
  type SweepCell,
  type ManifestItem,
  type FaPlan,
  type CellPlan,
} from './c7-sweep.mjs';

import { resolveNarrationPath, loadNarration } from './lib/narration-io.mjs';
import { stripSayText } from './lib/c7-metrics.mjs';
import { alignText } from './lib/vibevoice-split.mjs';
import { segmentCues } from './lib/c4-segmenter.mjs';
import { assembleSegments } from './lib/c4-assembler.mjs';

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export type SegmentStrategy = 'segScene' | 'segCue' | `segW${string}`;

/** Parse the window size from a segW0NN strategy name (e.g. segW025 -> 25). */
export function segWindowWords(segment: string): number {
  const m = segment.match(/^segW0*(\d+)$/);
  if (!m) throw new Error(`segWindowWords: not a segW strategy: ${segment}`);
  return parseInt(m[1], 10);
}

/** C4 grid spec: c7 GridParams plus optional segments axis. */
export interface C4GridParams extends GridParams {
  segments?: SegmentStrategy[];
}

/** C4 sweep cell: c7 SweepCell plus optional segment strategy. */
export interface C4SweepCell extends SweepCell {
  segment?: SegmentStrategy;
}

/** C4 cell plan: c7 CellPlan plus optional segment strategy and takes count. */
export interface C4CellPlan extends CellPlan {
  segment?: SegmentStrategy;
  takes?: number;
}

// ---------------------------------------------------------------------------
// Module-level helpers
// ---------------------------------------------------------------------------

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = join(__dirname, '..');

const VOXCPM_DIR = '/srv/src/voxcpm';
const PYTHON_BIN = join(VOXCPM_DIR, '.venv/bin/python');
const BATCH_SCRIPT = join(__dirname, 'lib/voxcpm-batch.py');
const PACE_REF = join(REPO_ROOT, 'assets/voice/narrator-pace-ref.wav');

function sceneLabel(n: number): string {
  return `scene-${String(n).padStart(2, '0')}`;
}

/** Load cues for each requested scene number, grouped by scene. */
function loadSceneCues(scenes: number[]): Map<number, any[]> {
  const narDir = join(REPO_ROOT, 'training/course-100');
  const narPath = resolveNarrationPath(narDir);
  if (!narPath) throw new Error(`narration.yaml not found under ${narDir}`);
  const allCues: any[] = loadNarration(narPath);
  const result = new Map<number, any[]>();
  for (const sceneNum of scenes) {
    result.set(sceneNum, allCues.filter((c: any) => c.scene === sceneNum));
  }
  return result;
}

/** Build the voxcpm-batch.py argv array for a cell (shared by all segment strategies). */
function buildArgv(cell: C4SweepCell, ckptDir: string, manifestPath: string): string[] {
  const argv: string[] = [BATCH_SCRIPT];

  if (cell.model) {
    // Merged-model cell: --model, no --lora or scale flags.
    argv.push('--model', cell.model);
  } else {
    argv.push('--lora', ckptDir);
    if (cell.scaleMap) {
      argv.push('--scale-map', cell.scaleMap);
    } else if ('global' in cell.scale) {
      if ((cell.scale as { global: number }).global !== 1.0) {
        argv.push('--lora-scale', String((cell.scale as { global: number }).global));
      }
    } else {
      const s = cell.scale as { lm: number; dit: number };
      argv.push('--lora-scale-lm', String(s.lm), '--lora-scale-dit', String(s.dit));
    }
  }

  argv.push(
    '--pace-ref', PACE_REF,
    '--manifest', manifestPath,
    '--takes', String(cell.takes),
  );

  if (cell.cfg !== 1.5) {
    argv.push('--cfg', String(cell.cfg));
  }

  if (cell.steer) {
    argv.push('--steer-vector', cell.steer.vector, '--steer-alpha', String(cell.steer.alpha));
    if (cell.steer.renorm) argv.push('--steer-renorm');
  }

  return argv;
}

// ---------------------------------------------------------------------------
// expandGrid - wraps c7 with segments axis
// ---------------------------------------------------------------------------

/**
 * Expand a C4 grid spec into sweep cells.
 * If spec.segments is provided, crosses the base cells (steps x scales x cfgs)
 * with the segment-strategy axis: each base cell becomes N cells, one per strategy.
 * Cell ids gain a -<strategyName> suffix.
 * Without spec.segments, behavior is identical to c7-sweep.expandGrid.
 */
export function expandGrid(spec: C4GridParams): C4SweepCell[] {
  const baseCells = c7ExpandGrid(spec) as C4SweepCell[];

  if (!spec.segments || spec.segments.length === 0) {
    return baseCells;
  }

  const result: C4SweepCell[] = [];
  for (const base of baseCells) {
    for (const seg of spec.segments) {
      result.push({ ...base, id: `${base.id}-${seg}`, segment: seg });
    }
  }
  return result;
}

// ---------------------------------------------------------------------------
// buildCellPlan - segmented manifest + faPlan
// ---------------------------------------------------------------------------

/**
 * Build a C4CellPlan for a cell.
 *
 * segScene  - delegates to c7 (one manifest item per scene, takes faPlan items).
 * segCue    - one manifest item per cue; faPlan = takes x cues items.
 * segW025   - sentence-boundary 25-word windows per cue; faPlan = takes x items.
 *
 * All segment texts are stripped of voice tags and pronunciation hints so they
 * can be rejoined to the full scene text (matching c7's stripped scene text).
 */
export function buildCellPlan(
  cell: C4SweepCell,
  ckptDir: string,
  outRoot: string,
): C4CellPlan {
  const segment = cell.segment ?? 'segScene';

  if (segment === 'segScene') {
    // c7 compat: whole-scene generation, one manifest item per scene.
    const base = c7BuildCellPlan(cell, ckptDir, outRoot);
    return { ...base, segment, takes: cell.takes } as C4CellPlan;
  }

  const outDir = join(outRoot, cell.id);
  const manifestPath = join(outDir, 'manifest.json');

  const sceneCuesMap = loadSceneCues(cell.scenes);

  const manifestItems: ManifestItem[] = [];
  const faItems: Array<{ id: string; wav: string; text: string }> = [];

  for (const sceneNum of cell.scenes) {
    const label = sceneLabel(sceneNum);
    const sceneCues = sceneCuesMap.get(sceneNum) ?? [];

    if (segment === 'segCue') {
      // One manifest item per cue (a1 segmentation).
      for (let i = 0; i < sceneCues.length; i++) {
        const text = stripSayText(sceneCues[i].say as string);
        const segLabel = `${label}-cue-${i}`;
        manifestItems.push({
          label: segLabel,
          text,
          out: join(outDir, `${segLabel}.raw.wav`),
        });
        for (let k = 0; k < cell.takes; k++) {
          faItems.push({
            id: `${segLabel}.take.${k}`,
            wav: join(outDir, `${segLabel}.take.${k}.wav`),
            text: alignText(text),
          });
        }
      }
    } else {
      // segW0NN: sentence-boundary-aware NN-word windows (segW025 -> 25, etc).
      // Operate on stripped text so item texts rejoin to SCENE03_TEXT.
      const strippedCues = sceneCues.map((c: any) => ({
        ...c,
        say: stripSayText(c.say as string),
      }));
      const segs = segmentCues(strippedCues, { maxWords: segWindowWords(segment) });

      for (let i = 0; i < segs.length; i++) {
        const text = segs[i].text;
        const segLabel = `${label}-seg-${i}`;
        manifestItems.push({
          label: segLabel,
          text,
          out: join(outDir, `${segLabel}.raw.wav`),
        });
        for (let k = 0; k < cell.takes; k++) {
          faItems.push({
            id: `${segLabel}.take.${k}`,
            wav: join(outDir, `${segLabel}.take.${k}.wav`),
            text: alignText(text),
          });
        }
      }
    }
  }

  const argv = buildArgv(cell, ckptDir, manifestPath);

  return {
    id: cell.id,
    ckptDir,
    argv,
    cwd: VOXCPM_DIR,
    manifestItems,
    outDir,
    faPlan: { items: faItems },
    segment,
    takes: cell.takes,
  };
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
// Real-mode helpers: FA, resample, assemble
// ---------------------------------------------------------------------------

async function runFa(
  items: Array<{ id: string; wav: string; text: string }>,
): Promise<Record<string, any[]>> {
  const FA_SCRIPT = join(REPO_ROOT, 'scripts/forced-align.py');
  return new Promise((resolve) => {
    const proc = spawn('uv', ['run', FA_SCRIPT], {
      stdio: ['pipe', 'pipe', 'inherit'],
    });
    let out = '';
    proc.stdout!.on('data', (d: Buffer) => { out += d; });
    proc.on('close', (code: number | null) => {
      if (code !== 0) return resolve({});
      try { resolve(JSON.parse(out)); } catch { resolve({}); }
    });
    proc.on('error', () => resolve({}));
    proc.stdin!.end(JSON.stringify(items));
  });
}

async function resampleWav(src: string, dst: string): Promise<boolean> {
  const result = spawnSync('ffmpeg', [
    '-y', '-i', src, '-ar', '24000', '-ac', '1', dst,
  ], { stdio: 'inherit' });
  return result.status === 0;
}

// ---------------------------------------------------------------------------
// CLI main
// ---------------------------------------------------------------------------

async function main(): Promise<void> {
  const args = process.argv.slice(2);

  const gridFile  = flagVal(args, 'grid');
  const outDir    = flagVal(args, 'out');
  const ckptRoot  = flagVal(args, 'ckpt-root');
  const dryRun    = hasFlag(args, 'dry-run');
  const force     = hasFlag(args, 'force');
  const skipGpu   = hasFlag(args, 'skip-gpu-check');

  if (!gridFile || !outDir) {
    process.stderr.write(
      'Usage: c4-sweep.mjs --grid <file> --out <dir> [--ckpt-root <dir>] ' +
      '[--dry-run] [--force] [--skip-gpu-check]\n',
    );
    process.exit(1);
  }

  let gridSpec: C4GridParams;
  try {
    gridSpec = JSON.parse(readFileSync(gridFile, 'utf8'));
  } catch (e: any) {
    process.stderr.write(`Failed to read grid file: ${e.message}\n`);
    process.exit(1);
  }

  const cells = expandGrid(gridSpec);

  const plans: C4CellPlan[] = [];
  for (const cell of cells) {
    let ckptDir: string;
    if (cell.model) {
      ckptDir = '';
    } else {
      if (!ckptRoot) {
        process.stderr.write('--ckpt-root required for step-based cells\n');
        process.exit(1);
      }
      ckptDir = resolveCkptDir(ckptRoot, cell.step!);
    }
    plans.push(buildCellPlan(cell, ckptDir, outDir));
  }

  if (dryRun) {
    process.stdout.write(JSON.stringify(plans, null, 2) + '\n');
    return;
  }

  // --- Real mode ---

  if (!skipGpu) {
    const nv = spawnSync('nvidia-smi', [
      '--query-gpu=memory.used', '--format=csv,noheader,nounits',
    ], { encoding: 'utf8' });

    if (nv.error || nv.status !== 0) {
      process.stderr.write('nvidia-smi failed - cannot confirm GPU idle baseline. ' +
        'Use --skip-gpu-check to bypass.\n');
      process.exit(1);
    }
    const usedMiB = parseInt(nv.stdout.trim(), 10);
    if (isNaN(usedMiB)) {
      process.stderr.write(`Cannot parse nvidia-smi output: ${nv.stdout.trim()}\n`);
      process.exit(1);
    }
    if (usedMiB > 4000) {
      process.stderr.write(
        `GPU memory used ${usedMiB} MiB exceeds 4000 MiB threshold. ` +
        'Use --skip-gpu-check to bypass.\n',
      );
      process.exit(1);
    }
    process.stdout.write(`[c4-sweep] GPU memory: ${usedMiB} MiB used (ok)\n`);
  }

  mkdirSync(outDir, { recursive: true });
  const sweepLog = join(outDir, 'sweep.log');
  const logStream = createWriteStream(sweepLog, { flags: 'a' });

  function logLine(msg: string): void {
    const line = `[${new Date().toISOString()}] ${msg}\n`;
    process.stdout.write(line);
    logStream.write(line);
  }

  for (const plan of plans) {
    const faFile = join(plan.outDir, 'fa.json');
    if (!force && existsSync(faFile)) {
      logLine(`[skip] ${plan.id} - fa.json exists (use --force to rerun)`);
      continue;
    }

    logLine(`[start] ${plan.id}`);
    mkdirSync(plan.outDir, { recursive: true });

    // Write manifest for this cell.
    const manifestPath = join(plan.outDir, 'manifest.json');
    writeFileSync(manifestPath, JSON.stringify(plan.manifestItems));

    // Fix manifest path in argv (c7 builds it as a placeholder inside outDir/id/).
    const driverArgv = plan.argv.slice();
    const mIdx = driverArgv.indexOf('--manifest') + 1;
    if (mIdx > 0) driverArgv[mIdx] = manifestPath;

    // Run voxcpm-batch.py - generates all segment WAVs + takes.
    const exitCode = await new Promise<number>((resolve) => {
      const proc = spawn(PYTHON_BIN, driverArgv, {
        cwd: plan.cwd,
        stdio: ['ignore', 'pipe', 'pipe'],
      });
      proc.stdout!.on('data', (d: Buffer) => { process.stdout.write(d); logStream.write(d); });
      proc.stderr!.on('data', (d: Buffer) => { process.stderr.write(d); logStream.write(d); });
      proc.on('close', (code: number | null) => resolve(code ?? 1));
      proc.on('error', (e: Error) => { logLine(`[error] spawn failed: ${e.message}`); resolve(1); });
    });

    if (exitCode !== 0) {
      logLine(`[fail] ${plan.id} driver exited ${exitCode}`);
      continue;
    }

    const segment = plan.segment ?? 'segScene';

    if (segment === 'segScene') {
      // segScene: c7-compatible FA path (one WAV per scene per take).
      for (const item of plan.manifestItems) {
        for (let k = 0; k < (plan.faPlan.items.filter(fi => fi.id.startsWith(item.label)).length); k++) {
          const src = `${join(plan.outDir, plan.id, item.label)}.raw.wav.take.${k}`;
          const dst = join(plan.outDir, plan.id, `${item.label}.take.${k}.wav`);
          if (existsSync(src)) await resampleWav(src, dst);
        }
      }
      // FA on assembled (whole-scene) takes.
      const faItems = plan.faPlan.items.map(fi => {
        const parts = fi.id.split('.take.');
        const lbl = parts[0];
        const t = parseInt(parts[1] ?? '0', 10);
        return { id: fi.id, wav: join(plan.outDir, plan.id, `${lbl}.take.${t}.wav`), text: fi.text };
      });
      const faResult = await runFa(faItems);
      writeFileSync(faFile, JSON.stringify({ scenes: buildFaJson(plan, faResult) }, null, 2));

    } else {
      // segCue / segW025: per-segment resample, then assemble take-aligned scenes.
      // Resample each segment take.
      for (const item of plan.manifestItems) {
        for (let k = 0; k < plan.takes!; k++) {
          // voxcpm-batch outputs: <item.out>.take.<k> (raw, driver-specific extension)
          const rawBase = item.out.replace(/\.raw\.wav$/, '');
          const src = `${item.out}.take.${k}`;
          const dst = join(plan.outDir, `${item.label}.take.${k}.wav`);
          if (existsSync(src)) {
            const ok = await resampleWav(src, dst);
            if (!ok) logLine(`[warn] resample failed: ${src}`);
          }
        }
      }

      // Group items by scene.
      const sceneGroups = new Map<string, ManifestItem[]>();
      for (const item of plan.manifestItems) {
        const sc = item.label.match(/^(scene-\d+)/)?.[1] ?? item.label;
        if (!sceneGroups.has(sc)) sceneGroups.set(sc, []);
        sceneGroups.get(sc)!.push(item);
      }

      // Per-take assembly: assembled take k = a2-concat of all segments' take k.
      // A coverage-failed segment take invalidates assembled take k.
      const assembledFaItems: Array<{ id: string; wav: string; text: string }> = [];
      const segmentsRecord: Record<string, any> = {};

      for (const [scLbl, items] of sceneGroups) {
        const sceneText = items.map(it => it.text).join(' ');
        const takesCount = plan.takes ?? 3;

        for (let k = 0; k < takesCount; k++) {
          const segWavs = items.map(it => join(plan.outDir, `${it.label}.take.${k}.wav`));
          const allPresent = segWavs.every(w => existsSync(w));
          const assembledWav = join(plan.outDir, `${scLbl}.assembled.take.${k}.wav`);

          if (!allPresent) {
            logLine(`[warn] ${scLbl} take ${k} - missing segment WAVs, skipping assembly`);
            // Record invalidated take.
            segmentsRecord[`${scLbl}.take.${k}`] = { assembled: false, missingSegments: true };
            continue;
          }

          try {
            await assembleSegments(segWavs, assembledWav);
            assembledFaItems.push({
              id: `${scLbl}.assembled.take.${k}`,
              wav: assembledWav,
              text: alignText(sceneText),
            });
            segmentsRecord[`${scLbl}.take.${k}`] = { assembled: true };
          } catch (e: any) {
            logLine(`[warn] ${scLbl} take ${k} assembly failed: ${e.message}`);
            segmentsRecord[`${scLbl}.take.${k}`] = { assembled: false, error: e.message };
          }
        }
      }

      // FA on assembled scenes.
      const faResult = await runFa(assembledFaItems);

      // Build fa.json in c7 shape: scenes keyed by label, takes with FA-token counts.
      const scenesOut: Record<string, any> = {};
      for (const [scLbl, items] of sceneGroups) {
        const takesCount = plan.takes ?? 3;
        const takes: any[] = [];
        for (let k = 0; k < takesCount; k++) {
          const faId = `${scLbl}.assembled.take.${k}`;
          const wavPath = join(plan.outDir, `${scLbl}.assembled.take.${k}.wav`);
          let wavSec: number | null = null;
          if (existsSync(wavPath)) {
            const probe = spawnSync('ffprobe', [
              '-v', 'error', '-show_entries', 'format=duration',
              '-of', 'default=noprint_wrappers=1:nokey=1', wavPath,
            ], { encoding: 'utf8' });
            if (probe.status === 0) wavSec = parseFloat(probe.stdout.trim());
          }
          takes.push({
            take: k,
            wavSec,
            words: faResult[faId] ?? null,
            assembled: segmentsRecord[`${scLbl}.take.${k}`]?.assembled ?? false,
          });
        }
        // FA-token counts from first successful take (for shape compatibility with c7).
        const firstTake = takes.find(t => t.words != null);
        const faTokenCounts = firstTake
          ? items.map((it: ManifestItem) => alignText(it.text).split(/\s+/).filter(Boolean).length)
          : items.map(() => 0);

        scenesOut[scLbl] = { takes, faTokenCounts };
      }

      writeFileSync(faFile, JSON.stringify({ scenes: scenesOut }, null, 2));
      writeFileSync(
        join(plan.outDir, 'segments.json'),
        JSON.stringify(segmentsRecord, null, 2),
      );
    }

    writeFileSync(
      join(plan.outDir, 'cell.json'),
      JSON.stringify({ ...plan, timestamps: { start: new Date().toISOString() } }, null, 2),
    );

    logLine(`[done] ${plan.id}`);
  }

  logStream.end();
}

/** Build the c7-shaped scenes object for segScene cells (cueWordCounts included). */
function buildFaJson(
  plan: C4CellPlan,
  faResult: Record<string, any[]>,
): Record<string, any> {
  const narDir = join(REPO_ROOT, 'training/course-100');
  const narPath = resolveNarrationPath(narDir);
  const allCues: any[] = narPath ? loadNarration(narPath) : [];

  const scenesOut: Record<string, any> = {};
  for (const item of plan.manifestItems) {
    const match = item.label.match(/scene-(\d+)/);
    const sceneNum = match ? parseInt(match[1], 10) : 0;
    const sceneCues = allCues.filter((c: any) => c.scene === sceneNum);
    const cueWordCounts = sceneCues.map((c: any) =>
      stripSayText(c.say).split(/\s+/).filter(Boolean).length,
    );
    const takesForScene = plan.faPlan.items.filter(fi => fi.id.startsWith(item.label + '.take.')).length;
    const takes: any[] = [];
    for (let t = 0; t < takesForScene; t++) {
      const faId = `${item.label}.take.${t}`;
      const wavPath = join(plan.outDir, plan.id, `${item.label}.take.${t}.wav`);
      let wavSec: number | null = null;
      if (existsSync(wavPath)) {
        const probe = spawnSync('ffprobe', [
          '-v', 'error', '-show_entries', 'format=duration',
          '-of', 'default=noprint_wrappers=1:nokey=1', wavPath,
        ], { encoding: 'utf8' });
        if (probe.status === 0) wavSec = parseFloat(probe.stdout.trim());
      }
      takes.push({ take: t, wavSec, words: faResult[faId] ?? null });
    }
    scenesOut[item.label] = { takes, cueWordCounts };
  }
  return scenesOut;
}

// Guard: only run main when executed directly.
if (
  process.argv[1].endsWith('c4-sweep.mjs') ||
  process.argv[1].endsWith('c4-sweep.mts')
) {
  main().catch((e: Error) => {
    process.stderr.write(`${e.stack ?? e.message}\n`);
    process.exit(1);
  });
}
