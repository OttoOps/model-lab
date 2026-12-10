#!/usr/bin/env node
// c7-sweep.mts - LoRA scale sweep harness for candidate c7.
// Expands a grid spec into per-cell plans; in real mode runs sequentially.
// Usage:
//   node scripts/c7-sweep.mjs --grid <grid.json> --out <dir> --ckpt-root <dir> [--dry-run] [--force] [--skip-gpu-check]

import { join, dirname, basename } from 'node:path';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import {
  existsSync,
  mkdirSync,
  writeFileSync,
  createWriteStream,
} from 'node:fs';
import { spawnSync, spawn } from 'node:child_process';
import { resolveNarrationPath, loadNarration } from './lib/narration-io.mjs';
import { stripSayText } from './lib/c7-metrics.mjs';
import { alignText } from './lib/vibevoice-split.mjs';

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export type ScaleSpec =
  | { global: number }
  | { lm: number; dit: number };

export interface SteerSpec {
  vector: string;
  alpha: number;
  renorm?: boolean;
}

export interface GridParams {
  steps?: number[];
  scales: ScaleSpec[];
  cfgs: number[];
  scenes?: number[];
  takes?: number;
  model?: string;
  steers?: SteerSpec[];
  scaleMaps?: string[];
  texts?: Array<{ id: string; text: string }>;
}

export interface SweepCell {
  id: string;
  step?: number;
  model?: string;
  scale: ScaleSpec;
  cfg: number;
  scenes: number[];
  takes: number;
  steer?: SteerSpec;
  scaleMap?: string;
  texts?: Array<{ id: string; text: string }>;
}

export interface ManifestItem {
  label: string;
  text: string;
  out: string;
}

export interface FaPlan {
  items: Array<{ id: string; wav: string; text: string }>;
}

export interface CellPlan {
  id: string;
  ckptDir: string;
  argv: string[];
  cwd: string;
  manifestItems: ManifestItem[];
  outDir: string;
  faPlan: FaPlan;
}

// ---------------------------------------------------------------------------
// Cell id helpers
// ---------------------------------------------------------------------------

function step4d(step: number): string {
  return String(step).padStart(4, '0');
}

function scale2dp(n: number): string {
  return n.toFixed(2);
}

/** Format cfg: integer values get .0 suffix so cfg2.0 != cfg2 confusion is clear. */
function fmtCfg(cfg: number): string {
  return Number.isInteger(cfg) ? `${cfg}.0` : String(cfg);
}

function scalePart(scale: ScaleSpec): string {
  if ('global' in scale) {
    return `-g${scale2dp(scale.global)}`;
  }
  return `-lm${scale2dp(scale.lm)}-dit${scale2dp(scale.dit)}`;
}

function makeCellId(step: number, scale: ScaleSpec, cfg: number): string {
  return `s${step4d(step)}${scalePart(scale)}-cfg${fmtCfg(cfg)}`;
}

function makeModelCellId(model: string, scale: ScaleSpec, cfg: number): string {
  return `m-${basename(model)}${scalePart(scale)}-cfg${fmtCfg(cfg)}`;
}

function steerSuffix(steer: SteerSpec): string {
  const sign = steer.alpha >= 0 ? '+' : '';
  return `-a${sign}${steer.alpha.toFixed(2)}`;
}

function scaleMapSuffix(mapPath: string): string {
  const sha = createHash('sha256').update(mapPath).digest('hex').slice(0, 8);
  return `-map${sha}`;
}

// ---------------------------------------------------------------------------
// Exported pure functions
// ---------------------------------------------------------------------------

/** Expand a grid spec into a flat list of cells (steps x scales x cfgs, plus optional axes). */
export function expandGrid(spec: GridParams): SweepCell[] {
  if (spec.model !== undefined && spec.steps !== undefined && spec.steps.length > 0) {
    throw new Error('GridParams: model and steps are mutually exclusive');
  }
  if (spec.scenes !== undefined && spec.texts !== undefined) {
    throw new Error('GridParams: texts and scenes are mutually exclusive');
  }

  const scenes: number[] = spec.texts ? [] : (spec.scenes ?? [3, 5]);
  const takes = spec.takes ?? 3;

  // Build base cells from model or steps x scales x cfgs.
  const baseCells: SweepCell[] = [];

  if (spec.model !== undefined) {
    for (const scale of spec.scales) {
      for (const cfg of spec.cfgs) {
        baseCells.push({
          id: makeModelCellId(spec.model, scale, cfg),
          model: spec.model,
          scale,
          cfg,
          scenes,
          takes,
          ...(spec.texts ? { texts: spec.texts } : {}),
        });
      }
    }
  } else {
    for (const step of spec.steps ?? []) {
      for (const scale of spec.scales) {
        for (const cfg of spec.cfgs) {
          baseCells.push({
            id: makeCellId(step, scale, cfg),
            step,
            scale,
            cfg,
            scenes,
            takes,
            ...(spec.texts ? { texts: spec.texts } : {}),
          });
        }
      }
    }
  }

  // Cross with steers axis.
  let steerCrossed: SweepCell[];
  if (spec.steers && spec.steers.length > 0) {
    steerCrossed = [];
    for (const base of baseCells) {
      for (const steer of spec.steers) {
        steerCrossed.push({ ...base, id: base.id + steerSuffix(steer), steer });
      }
    }
  } else {
    steerCrossed = baseCells;
  }

  // Cross with scaleMaps axis.
  let result: SweepCell[];
  if (spec.scaleMaps && spec.scaleMaps.length > 0) {
    result = [];
    for (const base of steerCrossed) {
      for (const mapPath of spec.scaleMaps) {
        result.push({ ...base, id: base.id + scaleMapSuffix(mapPath), scaleMap: mapPath });
      }
    }
  } else {
    result = steerCrossed;
  }

  return result;
}

/**
 * Resolve and validate a checkpoint directory.
 * Expected path: <root>/step_NNNNNNN (7-digit zero-padded).
 * Throws if the directory or lora_config.json is absent.
 */
export function resolveCkptDir(root: string, step: number): string {
  const dirName = `step_${String(step).padStart(7, '0')}`;
  const ckptDir = join(root, dirName);
  if (!existsSync(ckptDir)) {
    throw new Error(
      `Checkpoint directory not found for step ${step}: ${ckptDir}`
    );
  }
  const configPath = join(ckptDir, 'lora_config.json');
  if (!existsSync(configPath)) {
    throw new Error(
      `lora_config.json missing in step ${step} checkpoint dir: ${ckptDir}`
    );
  }
  return ckptDir;
}

// ---------------------------------------------------------------------------
// Narration helpers
// ---------------------------------------------------------------------------

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = join(__dirname, '..');

function sceneLabel(n: number): string {
  return `scene-${String(n).padStart(2, '0')}`;
}

function loadSceneTexts(
  scenes: number[]
): Map<number, { text: string; faText: string }> {
  const narrationDir = join(REPO_ROOT, 'training/course-100');
  const narPath = resolveNarrationPath(narrationDir);
  if (!narPath) {
    throw new Error(`narration.yaml not found under ${narrationDir}`);
  }
  const cues: any[] = loadNarration(narPath);
  const result = new Map<number, { text: string; faText: string }>();
  for (const sceneNum of scenes) {
    const sceneCues = cues.filter((c: any) => c.scene === sceneNum);
    const text = sceneCues.map((c: any) => stripSayText(c.say)).join(' ');
    const faText = sceneCues
      .map((c: any) => alignText(stripSayText(c.say)))
      .join(' ');
    result.set(sceneNum, { text, faText });
  }
  return result;
}

// ---------------------------------------------------------------------------
// buildCellPlan
// ---------------------------------------------------------------------------

const VOXCPM_DIR = '/srv/src/voxcpm';
const PYTHON_BIN = join(VOXCPM_DIR, '.venv/bin/python');
const BATCH_SCRIPT = join(__dirname, 'lib/voxcpm-batch.py');
const PACE_REF = join(REPO_ROOT, 'assets/voice/narrator-pace-ref.wav');

function buildScaleFlags(scale: ScaleSpec): string[] {
  if ('global' in scale) {
    if (scale.global === 1.0) return [];
    return ['--lora-scale', String(scale.global)];
  }
  // asymmetric: always emit both
  return [
    '--lora-scale-lm', String(scale.lm),
    '--lora-scale-dit', String(scale.dit),
  ];
}

function buildCfgFlags(cfg: number): string[] {
  if (cfg === 1.5) return [];
  return ['--cfg', String(cfg)];
}

function buildSteerFlags(steer: SteerSpec): string[] {
  const flags: string[] = [
    '--steer-vector', steer.vector,
    '--steer-alpha', String(steer.alpha),
  ];
  if (steer.renorm) {
    flags.push('--steer-renorm');
  }
  return flags;
}

function buildScaleMapFlag(mapPath: string): string[] {
  return ['--scale-map', mapPath];
}

export function buildCellPlan(
  cell: SweepCell,
  ckptDir: string,
  outRoot: string
): CellPlan {
  const outDir = join(outRoot, cell.id);
  const manifestPath = join(outDir, 'manifest.json');

  const manifestItems: ManifestItem[] = [];
  let faPlan: FaPlan;

  if (cell.texts && cell.texts.length > 0) {
    // Texts branch: use verbatim texts; no narration lookup.
    for (const t of cell.texts) {
      manifestItems.push({
        label: t.id,
        text: t.text,
        out: join(outDir, cell.id, `${t.id}.raw.wav`),
      });
    }
    faPlan = {
      items: cell.texts.flatMap(t =>
        Array.from({ length: cell.takes }, (_, k) => ({
          id: `${t.id}.take.${k}`,
          wav: join(outDir, cell.id, `${t.id}.take.${k}.wav`),
          text: t.text,
        }))
      ),
    };
  } else {
    // Scenes branch: load texts from narration.
    const sceneTexts = loadSceneTexts(cell.scenes);

    for (const sceneNum of cell.scenes) {
      const label = sceneLabel(sceneNum);
      const data = sceneTexts.get(sceneNum);
      const text = data?.text ?? '';
      manifestItems.push({
        label,
        text,
        out: join(outDir, cell.id, `${label}.raw.wav`),
      });
    }

    faPlan = {
      items: cell.scenes.flatMap(sceneNum => {
        const label = sceneLabel(sceneNum);
        const data = sceneTexts.get(sceneNum);
        const text = data?.faText ?? data?.text ?? '';
        return Array.from({ length: cell.takes }, (_, k) => ({
          id: `${label}.take.${k}`,
          wav: join(outDir, cell.id, `${label}.raw.wav.take.${k}`),
          text,
        }));
      }),
    };
  }

  const argv: string[] = [BATCH_SCRIPT];

  if (cell.model) {
    // Merged-model cell: use --model, no --lora or scale flags.
    argv.push('--model', cell.model);
  } else {
    argv.push('--lora', ckptDir);
    if (cell.scaleMap) {
      // Scale-map overrides per-component scale flags.
      argv.push(...buildScaleMapFlag(cell.scaleMap));
    } else {
      argv.push(...buildScaleFlags(cell.scale));
    }
  }

  argv.push(
    '--pace-ref', PACE_REF,
    '--manifest', manifestPath,
    '--takes', String(cell.takes),
    ...buildCfgFlags(cell.cfg),
  );

  if (cell.steer) {
    argv.push(...buildSteerFlags(cell.steer));
  }

  return {
    id: cell.id,
    ckptDir,
    argv,
    cwd: VOXCPM_DIR,
    manifestItems,
    outDir,
    faPlan,
  };
}

// ---------------------------------------------------------------------------
// CLI main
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

async function main(): Promise<void> {
  const args = process.argv.slice(2);

  const gridFile = flagVal(args, 'grid');
  const outDir = flagVal(args, 'out');
  const ckptRoot = flagVal(args, 'ckpt-root');
  const dryRun = hasFlag(args, 'dry-run');
  const force = hasFlag(args, 'force');
  const skipGpuCheck = hasFlag(args, 'skip-gpu-check');

  if (!gridFile || !outDir || !ckptRoot) {
    console.error('Usage: c7-sweep.mjs --grid <file> --out <dir> --ckpt-root <dir> [--dry-run] [--force] [--skip-gpu-check]');
    process.exit(1);
  }

  // Parse grid
  let gridSpec: GridParams;
  try {
    const raw = (await import('node:fs')).readFileSync(gridFile, 'utf8');
    gridSpec = JSON.parse(raw);
  } catch (e: any) {
    console.error(`Failed to read grid file: ${e.message}`);
    process.exit(1);
  }

  // Expand grid
  const cells = expandGrid(gridSpec);

  // Resolve checkpoint dirs for all cells
  const plans: CellPlan[] = [];
  for (const cell of cells) {
    let ckptDir: string;
    if (cell.model) {
      // Model cells do not use a checkpoint dir.
      ckptDir = '';
    } else {
      ckptDir = resolveCkptDir(ckptRoot!, cell.step!);
    }
    const plan = buildCellPlan(cell, ckptDir, outDir);
    plans.push(plan);
  }

  if (dryRun) {
    process.stdout.write(JSON.stringify(plans, null, 2) + '\n');
    return;
  }

  // --- Real mode ---

  // GPU preflight
  if (!skipGpuCheck) {
    const nvResult = spawnSync('nvidia-smi', [
      '--query-gpu=memory.used',
      '--format=csv,noheader,nounits',
    ], { encoding: 'utf8' });

    if (nvResult.error || nvResult.status !== 0) {
      console.error('nvidia-smi failed - cannot confirm GPU idle baseline. Use --skip-gpu-check to bypass.');
      process.exit(1);
    }

    const usedMiB = parseInt(nvResult.stdout.trim(), 10);
    if (isNaN(usedMiB)) {
      console.error(`Could not parse nvidia-smi output: ${nvResult.stdout.trim()}`);
      process.exit(1);
    }
    if (usedMiB > 4000) {
      console.error(
        `GPU memory used ${usedMiB} MiB exceeds 4000 MiB threshold. Unexplained usage - stop and report. Use --skip-gpu-check to bypass.`
      );
      process.exit(1);
    }
    console.log(`[c7-sweep] GPU memory check: ${usedMiB} MiB used (ok)`);
  }

  // Ensure output dir + sweep log
  mkdirSync(outDir, { recursive: true });
  const sweepLog = join(outDir, 'sweep.log');
  const logStream = createWriteStream(sweepLog, { flags: 'a' });

  function logLine(msg: string): void {
    const line = `[${new Date().toISOString()}] ${msg}\n`;
    process.stdout.write(line);
    logStream.write(line);
  }

  // Strictly sequential cell execution
  for (const plan of plans) {
    const faFile = join(plan.outDir, 'fa.json');
    if (!force && existsSync(faFile)) {
      logLine(`[skip] ${plan.id} - fa.json exists (use --force to rerun)`);
      continue;
    }

    logLine(`[start] ${plan.id}`);
    mkdirSync(plan.outDir, { recursive: true });
    mkdirSync(join(plan.outDir, plan.id), { recursive: true });

    // Write manifest tmp file
    const manifestPath = join(plan.outDir, 'manifest.json');
    writeFileSync(manifestPath, JSON.stringify(plan.manifestItems));

    // Build actual argv with real manifest path
    const driverArgv = plan.argv.map(a =>
      a === join(plan.outDir, plan.id, 'manifest.json') ? manifestPath : a
    );
    // Fix manifest path in argv
    const manifestIdx = driverArgv.indexOf('--manifest') + 1;
    if (manifestIdx > 0) {
      driverArgv[manifestIdx] = manifestPath;
    }

    // Spawn driver with stdio inherited + teed to sweep.log
    const exitCode = await new Promise<number>((resolve) => {
      const proc = spawn(PYTHON_BIN, driverArgv, {
        cwd: plan.cwd,
        stdio: ['ignore', 'pipe', 'pipe'],
      });
      proc.stdout!.on('data', (d: Buffer) => {
        process.stdout.write(d);
        logStream.write(d);
      });
      proc.stderr!.on('data', (d: Buffer) => {
        process.stderr.write(d);
        logStream.write(d);
      });
      proc.on('close', code => resolve(code ?? 1));
      proc.on('error', (e) => {
        logLine(`[error] spawn failed: ${e.message}`);
        resolve(1);
      });
    });

    if (exitCode !== 0) {
      logLine(`[fail] ${plan.id} driver exited ${exitCode}`);
      continue;
    }

    // Resample: scene-NN.raw.wav.take.K -> scene-NN.take.K.wav
    for (const item of plan.manifestItems) {
      const rawBase = join(plan.outDir, plan.id, `${item.label}.raw.wav`);
      for (let k = 0; k < plan.faPlan.items.filter(i => i.id.startsWith(item.label)).length / plan.faPlan.items.filter(i => i.id.startsWith(item.label)).length; k++) {
        // Determine takes count from cell
        const takesForScene = plan.faPlan.items.filter(i =>
          i.id.startsWith(item.label + '.take.')
        ).length;
        for (let t = 0; t < takesForScene; t++) {
          const src = `${rawBase}.take.${t}`;
          const dst = join(plan.outDir, plan.id, `${item.label}.take.${t}.wav`);
          if (!existsSync(src)) continue;
          const ffRes = spawnSync('ffmpeg', ['-y', '-i', src, '-ar', '24000', '-ac', '1', dst], {
            stdio: 'inherit',
          });
          if (ffRes.status !== 0) {
            logLine(`[warn] ffmpeg resample failed for ${src}`);
          }
        }
        break; // inner loop is just for scope; outer k loop not needed
      }
    }

    // Forced alignment
    const faItems = plan.faPlan.items.map(fi => {
      const parts = fi.id.split('.take.');
      const sceneLbl = parts[0];
      const takeIdx = parseInt(parts[1] ?? '0', 10);
      const wav = join(plan.outDir, plan.id, `${sceneLbl}.take.${takeIdx}.wav`);
      return { id: fi.id, wav, text: fi.text };
    });

    const FA_SCRIPT = join(REPO_ROOT, 'scripts/forced-align.py');
    const faResult = await new Promise<Record<string, any[]>>((resolve) => {
      const proc = spawn('uv', ['run', FA_SCRIPT], {
        stdio: ['pipe', 'pipe', 'inherit'],
      });
      let out = '';
      proc.stdout!.on('data', (d: Buffer) => { out += d; });
      proc.on('close', code => {
        if (code !== 0) return resolve({});
        try { resolve(JSON.parse(out)); } catch { resolve({}); }
      });
      proc.on('error', () => resolve({}));
      proc.stdin!.end(JSON.stringify(faItems));
    });

    // Build fa.json
    const sceneNums = plan.manifestItems.map(m => {
      const match = m.label.match(/scene-(\d+)/);
      return match ? parseInt(match[1], 10) : 0;
    });

    // Load narration for word counts
    const narDir = join(REPO_ROOT, 'training/course-100');
    const narPath = resolveNarrationPath(narDir);
    const allCues: any[] = narPath ? loadNarration(narPath) : [];

    const scenesOut: Record<string, any> = {};
    for (const item of plan.manifestItems) {
      const match = item.label.match(/scene-(\d+)/);
      const sceneNum = match ? parseInt(match[1], 10) : 0;
      const sceneCues = allCues.filter((c: any) => c.scene === sceneNum);
      const cueWordCounts = sceneCues.map((c: any) =>
        stripSayText(c.say).split(/\s+/).filter(Boolean).length
      );

      const takesCount = plan.faPlan.items.filter(fi =>
        fi.id.startsWith(item.label + '.take.')
      ).length;

      const takes: any[] = [];
      for (let t = 0; t < takesCount; t++) {
        const faId = `${item.label}.take.${t}`;
        const wavPath = join(plan.outDir, plan.id, `${item.label}.take.${t}.wav`);
        let wavSec: number | null = null;

        // Get wav duration via ffprobe
        if (existsSync(wavPath)) {
          const probeRes = spawnSync('ffprobe', [
            '-v', 'error', '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1', wavPath,
          ], { encoding: 'utf8' });
          if (probeRes.status === 0) {
            wavSec = parseFloat(probeRes.stdout.trim());
          }
        }

        takes.push({
          take: t,
          wavSec,
          words: faResult[faId] ?? null,
        });
      }

      scenesOut[item.label] = {
        takes,
        cueWordCounts,
      };
    }

    const faJson = {
      scenes: scenesOut,
    };

    const cellJson = {
      ...plan,
      timestamps: {
        start: new Date().toISOString(),
      },
    };

    writeFileSync(faFile, JSON.stringify(faJson, null, 2));
    writeFileSync(join(plan.outDir, 'cell.json'), JSON.stringify(cellJson, null, 2));

    logLine(`[done] ${plan.id}`);
  }

  logStream.end();
}

// Guard: only run main when executed directly
if (process.argv[1].endsWith('c7-sweep.mjs') || process.argv[1].endsWith('c7-sweep.mts')) {
  main().catch(e => {
    console.error(e);
    process.exit(1);
  });
}
