/**
 * c7-score.test.mts - TDD RED tests for scripts/c7-score.mts
 *
 * Builds synthetic sweep-out fixtures (4 cells) and asserts scorer CLI behavior.
 * Run: npx tsc && node --test scripts/c7-score.test.mjs
 *
 * CI-safe: pure node + os.tmpdir(), no GPU/venv dependencies.
 * The merge-command STRING may contain absolute paths; nothing is executed.
 *
 * Fixture cells:
 *   F1 s0400-lm1.00-dit1.00-cfg1.5  in-band winner  meanWpm = 142.0
 *   F2 s0400-lm1.00-dit1.00-cfg2.0  fast out-of-band meanWpm = 175.0
 *   F3 s0400-lm0.90-dit0.90-cfg1.5  unreliable (take 2 null words)
 *   F4 s0400-g1.20-cfg1.5           overdrive global=1.2, in-band meanWpm = 145.0
 *
 * Hand-computed expected meanWpm:
 *   F1: nWords=40, wavSec=40*60/142, wpm=142.0 (exact by construction)
 *   F2: nWords=40, wavSec=40*60/175, wpm=175.0 (exact by construction)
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

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = join(__dirname, '..');
const SCORE_MJS = join(REPO_ROOT, 'scripts/c7-score.mjs');

// ---------------------------------------------------------------------------
// AlignWord type (mirrors c7-metrics.mts)
// ---------------------------------------------------------------------------

interface AlignWord {
  start: number;
  end: number;
}

// ---------------------------------------------------------------------------
// Fixture helpers
// ---------------------------------------------------------------------------

/**
 * Build n AlignWord entries uniformly distributed across wavSec.
 * Each word phonates for wordDur seconds; gaps fill the remainder.
 */
function makeWords(n: number, wavSec: number, wordDur = 0.30): AlignWord[] {
  const gap = (wavSec - n * wordDur) / n;
  return Array.from({ length: n }, (_, k) => {
    const s = k * (wordDur + gap);
    return { start: s, end: s + wordDur };
  });
}

interface SceneSpec {
  /** Per-cue word counts; sum = total words for this scene */
  cueWordCounts: number[];
  /** Target overall wpm for aligned takes */
  targetWpm: number;
  /** Number of takes; takes >= nullTakeIdx get words: null */
  takes: number;
  /** Index of take that should have words: null (simulates alignment failure) */
  nullTakeIdx?: number;
}

interface CellFixture {
  id: string;
  step: number;
  /** scale object written to cell.json for scorer to read */
  scale: Record<string, number>;
  cfg: number;
  /** Absolute path to a fake ckpt dir (created by caller) */
  ckptDir: string;
  scenes: Record<string, SceneSpec>;
}

/**
 * Write <outDir>/<cell.id>/cell.json and fa.json for the fixture cell.
 * Mirrors the exact JSON shapes written by c7-sweep.mts real mode:
 *   cell.json: {...CellPlan, step, scale, cfg, timestamps}
 *   fa.json:   {scenes: {[label]: {cueWordCounts, takes: [{take, wavSec, words}]}}}
 *
 * NOTE: c7-sweep.mts CellPlan does not include step/scale/cfg; this fixture
 * adds them so the scorer can consume them without parsing the id. The impl
 * agent may either read them here or extend c7-sweep.mts to emit them.
 */
function buildCell(outDir: string, cell: CellFixture): void {
  const cellDir = join(outDir, cell.id);
  mkdirSync(cellDir, { recursive: true });

  // Build fa.json scenes
  const scenesOut: Record<string, unknown> = {};
  for (const [label, spec] of Object.entries(cell.scenes)) {
    const nWords = spec.cueWordCounts.reduce((a, b) => a + b, 0);
    const wavSec = (nWords * 60) / spec.targetWpm;

    const takes = Array.from({ length: spec.takes }, (_, t) => ({
      take: t,
      wavSec,
      words: t === spec.nullTakeIdx ? null : makeWords(nWords, wavSec),
    }));

    scenesOut[label] = {
      cueWordCounts: spec.cueWordCounts,
      takes,
    };
  }

  writeFileSync(
    join(cellDir, 'fa.json'),
    JSON.stringify({ scenes: scenesOut }, null, 2)
  );

  // Build cell.json (mirrors CellPlan + timestamps, extended with step/scale/cfg)
  const cellJson = {
    id: cell.id,
    step: cell.step,
    scale: cell.scale,
    cfg: cell.cfg,
    ckptDir: cell.ckptDir,
    argv: [],
    cwd: REPO_ROOT,
    manifestItems: [],
    outDir: cellDir,
    faPlan: { items: [] },
    timestamps: { start: new Date().toISOString() },
  };
  writeFileSync(
    join(cellDir, 'cell.json'),
    JSON.stringify(cellJson, null, 2)
  );
}

// ---------------------------------------------------------------------------
// Fixture cell ids and expected values
// ---------------------------------------------------------------------------

/** F1: in-band winner, step=400, lm=1.0, dit=1.0, cfg=1.5, meanWpm=142.0 */
const F1_ID = 's0400-lm1.00-dit1.00-cfg1.5';
/** F2: fast out-of-band (~175 wpm > MAX_WPM=156.0), same step/lm/dit, cfg=2.0 */
const F2_ID = 's0400-lm1.00-dit1.00-cfg2.0';
/** F3: unreliable - take 2 has null words -> takesAligned=2 < 3 */
const F3_ID = 's0400-lm0.90-dit0.90-cfg1.5';
/** F4: overdrive global=1.2 - in band but EAR_CHECK due to scale>1.0 */
const F4_ID = 's0400-g1.20-cfg1.5';

// Hand-computed expected meanWpm (exact by construction: wpm = nWords/wavSec*60)
const EXPECTED_F1_MEAN_WPM = 142.0;
const EXPECTED_F2_MEAN_WPM = 175.0;

// Per-scene per-take cue word counts (2 cues, 20 words each, 40 words/scene)
const CUE_COUNTS = [20, 20];
const SCENES = ['scene-03', 'scene-05'];

// ---------------------------------------------------------------------------
// Module-level fixture setup (synchronous)
// ---------------------------------------------------------------------------

const tmpOut = mkdtempSync(join(tmpdir(), 'c7-score-test-'));
const ckptDir = join(tmpOut, 'ckpts', 'step_0000400');
mkdirSync(ckptDir, { recursive: true });

const sceneSpec = (targetWpm: number, nullTakeIdx?: number): SceneSpec => ({
  cueWordCounts: CUE_COUNTS,
  targetWpm,
  takes: 3,
  nullTakeIdx,
});

buildCell(tmpOut, {
  id: F1_ID,
  step: 400,
  scale: { lm: 1.0, dit: 1.0 },
  cfg: 1.5,
  ckptDir,
  scenes: Object.fromEntries(SCENES.map(s => [s, sceneSpec(142.0)])),
});

buildCell(tmpOut, {
  id: F2_ID,
  step: 400,
  scale: { lm: 1.0, dit: 1.0 },
  cfg: 2.0,
  ckptDir,
  scenes: Object.fromEntries(SCENES.map(s => [s, sceneSpec(175.0)])),
});

buildCell(tmpOut, {
  id: F3_ID,
  step: 400,
  scale: { lm: 0.9, dit: 0.9 },
  cfg: 1.5,
  ckptDir,
  scenes: Object.fromEntries(SCENES.map(s => [s, sceneSpec(142.0, 2)])),
});

buildCell(tmpOut, {
  id: F4_ID,
  step: 400,
  scale: { global: 1.2 },
  cfg: 1.5,
  ckptDir,
  scenes: Object.fromEntries(SCENES.map(s => [s, sceneSpec(145.0)])),
});

// ---------------------------------------------------------------------------
// Helper: parse leaderboard.json; returns cells array and winner id
// ---------------------------------------------------------------------------

interface LbCell {
  id: string;
  rank?: number;
  meanWpm?: number;
  flags?: string[];
  [k: string]: unknown;
}

interface Leaderboard {
  cells: LbCell[];
  winner?: { id: string; [k: string]: unknown };
}

function loadLeaderboard(): Leaderboard {
  const lbPath = join(tmpOut, 'leaderboard.json');
  assert.ok(existsSync(lbPath), `leaderboard.json not found at ${lbPath}`);
  const raw = JSON.parse(readFileSync(lbPath, 'utf8')) as unknown;

  // Accept either {cells:[...], winner:{...}} or a bare array
  if (Array.isArray(raw)) {
    return { cells: raw as LbCell[], winner: undefined };
  }
  const obj = raw as Record<string, unknown>;
  return {
    cells: (obj['cells'] as LbCell[]) ?? [],
    winner: obj['winner'] as { id: string } | undefined,
  };
}

function runScorer(...extraArgs: string[]): ReturnType<typeof spawnSync> {
  return spawnSync('node', [SCORE_MJS, '--out', tmpOut, ...extraArgs], {
    encoding: 'utf8',
  });
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test('T1: scorer exits 0 on valid sweep dir', () => {
  const r = runScorer();
  assert.strictEqual(
    r.status,
    0,
    `scorer exited ${r.status}\nstdout: ${r.stdout}\nstderr: ${r.stderr}`
  );
});

test('T2: leaderboard.json is written and parses', () => {
  const lbPath = join(tmpOut, 'leaderboard.json');
  assert.ok(existsSync(lbPath), 'leaderboard.json not found');
  const lb = loadLeaderboard();
  assert.ok(Array.isArray(lb.cells) && lb.cells.length > 0, 'leaderboard cells must be a non-empty array');
});

test('T3: winner id is F1 (in-band, closest to anchor)', () => {
  const lb = loadLeaderboard();
  const winnerId =
    lb.winner?.id ?? lb.cells[0]?.id;
  assert.strictEqual(
    winnerId,
    F1_ID,
    `winner should be ${F1_ID}, got ${winnerId}`
  );
});

test('T4: F3 is ranked last and flagged UNRELIABLE (takesAligned < 3)', () => {
  const lb = loadLeaderboard();
  const f3 = lb.cells.find(c => c.id === F3_ID);
  assert.ok(f3, `F3 (${F3_ID}) not found in leaderboard`);

  const flags = f3.flags ?? [];
  assert.ok(
    flags.includes('UNRELIABLE'),
    `F3 should be flagged UNRELIABLE, got: ${JSON.stringify(flags)}`
  );

  // F3 must be ranked last
  const last = lb.cells[lb.cells.length - 1];
  assert.strictEqual(
    last.id,
    F3_ID,
    `F3 should be last, but last cell is ${last.id}`
  );
});

test('T5: F4 is flagged EAR_CHECK (scale.global = 1.2 > 1.0 = overdrive)', () => {
  const lb = loadLeaderboard();
  const f4 = lb.cells.find(c => c.id === F4_ID);
  assert.ok(f4, `F4 (${F4_ID}) not found in leaderboard`);

  const flags = f4.flags ?? [];
  assert.ok(
    flags.includes('EAR_CHECK'),
    `F4 should be flagged EAR_CHECK, got: ${JSON.stringify(flags)}`
  );
});

test('T6: F2 is flagged OUT_OF_BAND (meanWpm 175 > MAX_WPM 156)', () => {
  const lb = loadLeaderboard();
  const f2 = lb.cells.find(c => c.id === F2_ID);
  assert.ok(f2, `F2 (${F2_ID}) not found in leaderboard`);

  const flags = f2.flags ?? [];
  assert.ok(
    flags.includes('OUT_OF_BAND'),
    `F2 should be flagged OUT_OF_BAND, got: ${JSON.stringify(flags)}`
  );
});

test('T7: F1 winner also flagged EAR_CHECK (winner = rank 1 always earmarked)', () => {
  const lb = loadLeaderboard();
  const f1 = lb.cells.find(c => c.id === F1_ID);
  assert.ok(f1, `F1 (${F1_ID}) not found in leaderboard`);

  const flags = f1.flags ?? [];
  assert.ok(
    flags.includes('EAR_CHECK'),
    `F1 (winner) should be flagged EAR_CHECK, got: ${JSON.stringify(flags)}`
  );
});

test('T8: F1 and F2 meanWpm match hand-computed values', () => {
  const lb = loadLeaderboard();
  const f1 = lb.cells.find(c => c.id === F1_ID);
  const f2 = lb.cells.find(c => c.id === F2_ID);
  assert.ok(f1, 'F1 not found');
  assert.ok(f2, 'F2 not found');

  assert.ok(
    Math.abs((f1.meanWpm ?? NaN) - EXPECTED_F1_MEAN_WPM) < 0.5,
    `F1 meanWpm: expected ~${EXPECTED_F1_MEAN_WPM}, got ${f1.meanWpm}`
  );
  assert.ok(
    Math.abs((f2.meanWpm ?? NaN) - EXPECTED_F2_MEAN_WPM) < 0.5,
    `F2 meanWpm: expected ~${EXPECTED_F2_MEAN_WPM}, got ${f2.meanWpm}`
  );
});

test('T9: leaderboard.md contains ranked table and winner block', () => {
  const mdPath = join(tmpOut, 'leaderboard.md');
  assert.ok(existsSync(mdPath), 'leaderboard.md not found');
  const md = readFileSync(mdPath, 'utf8');

  // Table header columns
  assert.ok(md.includes('rank'), 'md missing rank column header');
  assert.ok(md.includes('meanWpm'), 'md missing meanWpm column header');
  assert.ok(md.includes('delta%'), 'md missing delta% column header');
  assert.ok(md.includes('articWpm'), 'md missing articWpm column header');
  assert.ok(md.includes('pauseShare'), 'md missing pauseShare column header');
  assert.ok(md.includes('perCueCv'), 'md missing perCueCv column header');
  assert.ok(md.includes('flags'), 'md missing flags column header');

  // Winner block: winner id
  assert.ok(
    md.includes(F1_ID),
    `md should contain winner id ${F1_ID}`
  );

  // Ear-check instruction referencing narrator-gold
  assert.ok(
    md.includes('narrator-gold.wav'),
    'md missing narrator-gold.wav ear-check reference'
  );

  // Merge command
  assert.ok(
    md.includes('merge-voxcpm-lora.py'),
    'md missing merge-voxcpm-lora.py in merge command'
  );
  assert.ok(
    md.includes(ckptDir),
    `md merge command missing F1 ckptDir: ${ckptDir}`
  );
  assert.ok(
    md.includes('voxcpm2-narrator-c7'),
    'md merge command missing output dir voxcpm2-narrator-c7'
  );
});

test('T10: --report copies leaderboard.md to the given path', () => {
  const reportPath = join(tmpOut, 'my-report.md');
  const r = runScorer('--report', reportPath);
  assert.strictEqual(
    r.status,
    0,
    `scorer exited ${r.status} with --report\nstderr: ${r.stderr}`
  );
  assert.ok(existsSync(reportPath), `--report: file not found at ${reportPath}`);

  const lbMd = readFileSync(join(tmpOut, 'leaderboard.md'), 'utf8');
  const report = readFileSync(reportPath, 'utf8');
  assert.strictEqual(report, lbMd, '--report file differs from leaderboard.md');
});

test('T11: exits nonzero with a clear message for an empty sweep dir', () => {
  const emptyDir = mkdtempSync(join(tmpdir(), 'c7-score-empty-'));
  const r = spawnSync('node', [SCORE_MJS, '--out', emptyDir], {
    encoding: 'utf8',
  });
  assert.notStrictEqual(r.status, 0, 'scorer should exit nonzero for empty dir');
  const combined = (r.stdout + r.stderr).toLowerCase();
  assert.ok(
    combined.includes('no cell') ||
    combined.includes('empty') ||
    combined.includes('found 0') ||
    combined.includes('0 cells') ||
    combined.includes('no cells'),
    `output should describe empty dir, got:\n${r.stdout}${r.stderr}`
  );
});
