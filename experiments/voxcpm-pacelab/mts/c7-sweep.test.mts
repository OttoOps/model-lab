// RED tests for the c7 sweep harness (scripts/c7-sweep.mts).
// Run: npx tsc && node --test scripts/c7-sweep.test.mjs
//
// Grid JSON schema (documented by assertions below):
//   {
//     steps:  number[],       // checkpoint step numbers, e.g. [400, 450]
//     scales: ScaleSpec[],    // [{global: n}] | [{lm: n, dit: n}] (or mixed)
//     cfgs:   number[],       // cfg values; 1.5 is the pace-ref default
//     scenes?: number[],      // scene numbers to render; default [3, 5]
//     takes?:  number         // takes per item; default 3
//   }
//
// Cell id format (pinned by T1 assertions):
//   global scale:      s<step4d>-g<scale2dp>-cfg<cfg>
//   asymmetric:        s<step4d>-lm<lm2dp>-dit<dit2dp>-cfg<cfg>
//   zero-LoRA global:  s<step4d>-g0.00-cfg<cfg>
//
//   <step4d>  = zero-padded 4-digit step, e.g. 0400
//   <scale2dp>= fixed 2 decimal places, e.g. 1.00, 0.50, 0.00
//   <cfg>     = bare number as JS String(), e.g. 1.5, 2, 2.0
//
//   Examples:  s0400-g1.00-cfg1.5   s0400-lm0.50-dit1.00-cfg2.0
//
// Scale flag convention (T3):
//   {global: 1.0}   -> no scale flags (unscaled production default)
//   {global: X!=1}  -> --lora-scale X
//   {lm:L, dit:D}   -> --lora-scale-lm L --lora-scale-dit D (always both)
//
// Cfg flag convention (T3):
//   cfg 1.5 (pace-ref default) -> no --cfg flag
//   cfg X != 1.5               -> --cfg X

import test from 'node:test';
import assert from 'node:assert/strict';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { mkdtempSync, mkdirSync, writeFileSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { spawnSync } from 'node:child_process';

// --- imports from the harness (will fail: c7-sweep.mts not yet written) ---
import {
  expandGrid,
  resolveCkptDir,
  buildCellPlan,
  type GridParams,
  type ScaleSpec,
  type SweepCell,
  type CellPlan,
} from './c7-sweep.mjs';

// --- imports from already-merged prior angles ---
import { resolveNarrationPath, loadNarration } from './lib/narration-io.mjs';
import { stripSayText } from './lib/c7-metrics.mjs';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = join(__dirname, '..');

// ---------------------------------------------------------------------------
// T1 - expandGrid: 8 cells, unique deterministic ids
// ---------------------------------------------------------------------------

test('T1: expandGrid returns 8 cells with unique deterministic ids', () => {
  const params: GridParams = {
    steps: [400, 450],
    scales: [{ global: 1.0 }, { lm: 0.5, dit: 1.0 }],
    cfgs: [1.5, 2.0],
    scenes: [3, 5],
    takes: 3,
  };
  const cells: SweepCell[] = expandGrid(params);

  // 2 steps x 2 scales x 2 cfgs = 8
  assert.equal(cells.length, 8, '2 steps x 2 scales x 2 cfgs must yield 8 cells');

  // All ids must be unique
  const ids = cells.map(c => c.id);
  assert.equal(new Set(ids).size, 8, 'cell ids must all be distinct');

  // --- Exact id format: global scale, cfg 1.5 (default) ---
  const g100cfg15 = cells.find(c => c.id === 's0400-g1.00-cfg1.5');
  assert.ok(g100cfg15, 'expected cell id s0400-g1.00-cfg1.5');
  assert.deepEqual((g100cfg15 as SweepCell).scale, { global: 1.0 });
  assert.equal((g100cfg15 as SweepCell).step, 400);
  assert.equal((g100cfg15 as SweepCell).cfg, 1.5);
  assert.deepEqual((g100cfg15 as SweepCell).scenes, [3, 5]);
  assert.equal((g100cfg15 as SweepCell).takes, 3);

  // --- Exact id format: asymmetric scale, cfg 2.0 ---
  const asymCfg2 = cells.find(c => c.id === 's0400-lm0.50-dit1.00-cfg2.0');
  assert.ok(asymCfg2, 'expected cell id s0400-lm0.50-dit1.00-cfg2.0');
  assert.deepEqual((asymCfg2 as SweepCell).scale, { lm: 0.5, dit: 1.0 });
  assert.equal((asymCfg2 as SweepCell).cfg, 2.0);

  // Step 450 ids also formed correctly
  assert.ok(cells.find(c => c.id === 's0450-g1.00-cfg1.5'), 'step 450 global id');
  assert.ok(cells.find(c => c.id === 's0450-lm0.50-dit1.00-cfg2.0'), 'step 450 asym id');
  assert.ok(cells.find(c => c.id === 's0450-g1.00-cfg2.0'), 'step 450 global cfg2');
  assert.ok(cells.find(c => c.id === 's0450-lm0.50-dit1.00-cfg1.5'), 'step 450 asym cfg1.5');

  // --- Zero-LoRA cell: {global: 0} is expressible ---
  const zeroCells: SweepCell[] = expandGrid({
    steps: [400],
    scales: [{ global: 0 }],
    cfgs: [1.5],
    scenes: [3, 5],
    takes: 3,
  });
  assert.equal(zeroCells.length, 1);
  assert.equal(zeroCells[0].id, 's0400-g0.00-cfg1.5', 'zero-LoRA cell id');
  assert.deepEqual(zeroCells[0].scale, { global: 0 });
});

// ---------------------------------------------------------------------------
// T2 - resolveCkptDir: path resolution and lora_config.json validation
// ---------------------------------------------------------------------------

test('T2: resolveCkptDir resolves valid step and throws informatively on missing', () => {
  const tmpRoot = mkdtempSync(join(tmpdir(), 'c7-ckpt-'));

  // Create a valid step dir with lora_config.json
  const validDir = join(tmpRoot, 'step_0000400');
  mkdirSync(validDir);
  writeFileSync(join(validDir, 'lora_config.json'), '{}');

  // Valid case: returns <root>/step_0000400
  const resolved = resolveCkptDir(tmpRoot, 400);
  assert.equal(resolved, validDir, 'resolveCkptDir must return <root>/step_0000400');

  // Missing dir: must throw with step number in message
  assert.throws(
    () => resolveCkptDir(tmpRoot, 450),
    (err: Error) => {
      assert.ok(
        err.message.includes('450') || err.message.includes('step_0000450'),
        `error message must mention step 450; got: ${err.message}`
      );
      return true;
    },
    'resolveCkptDir must throw when step dir is absent'
  );

  // Dir exists but lora_config.json is missing: must throw
  const noConfigDir = join(tmpRoot, 'step_0000500');
  mkdirSync(noConfigDir);
  assert.throws(
    () => resolveCkptDir(tmpRoot, 500),
    (err: Error) => {
      assert.ok(
        err.message.includes('lora_config') || err.message.includes('500'),
        `error message must mention lora_config.json or step 500; got: ${err.message}`
      );
      return true;
    },
    'resolveCkptDir must throw when lora_config.json is absent'
  );
});

// ---------------------------------------------------------------------------
// T3 - buildCellPlan: argv shape, scale flags, cfg flag, cwd, outDir
// ---------------------------------------------------------------------------

test('T3: buildCellPlan produces correct argv for each scale/cfg variant', () => {
  const tmpOut = mkdtempSync(join(tmpdir(), 'c7-plan-'));
  const fakeCkpt = '/fake/checkpoints/step_0000400';

  // Helper: find a flag's next-token value in argv
  function argAfter(argv: string[], flag: string): string | undefined {
    const i = argv.indexOf(flag);
    return i >= 0 ? argv[i + 1] : undefined;
  }

  // ---- A: global scale 1.0, cfg 1.5 (defaults) ----
  const cellA: SweepCell = {
    id: 's0400-g1.00-cfg1.5',
    step: 400,
    scale: { global: 1.0 },
    cfg: 1.5,
    scenes: [3, 5],
    takes: 3,
  };
  const planA: CellPlan = buildCellPlan(cellA, fakeCkpt, tmpOut);
  const argvA = planA.argv;

  // --lora <ckptDir>
  assert.ok(argvA.includes('--lora'), 'A: --lora flag required');
  assert.equal(argAfter(argvA, '--lora'), fakeCkpt, 'A: --lora value must be ckptDir');

  // --pace-ref ends with assets/voice/narrator-pace-ref.wav
  assert.ok(argvA.includes('--pace-ref'), 'A: --pace-ref required');
  assert.ok(
    (argAfter(argvA, '--pace-ref') ?? '').endsWith('assets/voice/narrator-pace-ref.wav'),
    `A: --pace-ref must end with assets/voice/narrator-pace-ref.wav; got ${argAfter(argvA, '--pace-ref')}`
  );

  // --takes 3
  assert.ok(argvA.includes('--takes'), 'A: --takes required');
  assert.equal(argAfter(argvA, '--takes'), '3', 'A: --takes must be 3');

  // global 1.0: NO scale flags
  assert.ok(!argvA.includes('--lora-scale'), 'A: global 1.0 must not emit --lora-scale');
  assert.ok(!argvA.includes('--lora-scale-lm'), 'A: global 1.0 must not emit --lora-scale-lm');
  assert.ok(!argvA.includes('--lora-scale-dit'), 'A: global 1.0 must not emit --lora-scale-dit');

  // cfg 1.5 (default): NO --cfg flag
  assert.ok(!argvA.includes('--cfg'), 'A: cfg 1.5 (default) must not emit --cfg');

  // cwd must be /srv/src/voxcpm
  assert.equal(planA.cwd, '/srv/src/voxcpm', 'A: cwd must be voxcpm dir');

  // outDir = <out>/<cellId>
  assert.equal(planA.outDir, join(tmpOut, cellA.id), 'A: outDir must be <out>/<cellId>');

  // ---- B: asymmetric scale {lm:0.5, dit:1.0}, cfg 2.0 ----
  const cellB: SweepCell = {
    id: 's0400-lm0.50-dit1.00-cfg2.0',
    step: 400,
    scale: { lm: 0.5, dit: 1.0 },
    cfg: 2.0,
    scenes: [3, 5],
    takes: 3,
  };
  const planB: CellPlan = buildCellPlan(cellB, fakeCkpt, tmpOut);
  const argvB = planB.argv;

  // lm and dit flags always emitted for asymmetric
  assert.ok(argvB.includes('--lora-scale-lm'), 'B: --lora-scale-lm required for asymmetric');
  assert.ok(
    Math.abs(parseFloat(argAfter(argvB, '--lora-scale-lm') ?? 'NaN') - 0.5) < 1e-9,
    `B: --lora-scale-lm must be 0.5; got ${argAfter(argvB, '--lora-scale-lm')}`
  );
  assert.ok(argvB.includes('--lora-scale-dit'), 'B: --lora-scale-dit required for asymmetric');
  assert.ok(
    Math.abs(parseFloat(argAfter(argvB, '--lora-scale-dit') ?? 'NaN') - 1.0) < 1e-9,
    `B: --lora-scale-dit must be 1.0; got ${argAfter(argvB, '--lora-scale-dit')}`
  );
  assert.ok(!argvB.includes('--lora-scale'), 'B: asymmetric must not emit global --lora-scale');

  // cfg 2.0 (non-default): --cfg flag required
  assert.ok(argvB.includes('--cfg'), 'B: cfg 2.0 must emit --cfg');
  assert.ok(
    Math.abs(parseFloat(argAfter(argvB, '--cfg') ?? 'NaN') - 2.0) < 1e-9,
    `B: --cfg must be 2.0; got ${argAfter(argvB, '--cfg')}`
  );

  // ---- C: zero-LoRA {global:0}, cfg 1.5 ----
  const cellC: SweepCell = {
    id: 's0400-g0.00-cfg1.5',
    step: 400,
    scale: { global: 0 },
    cfg: 1.5,
    scenes: [3, 5],
    takes: 3,
  };
  const planC: CellPlan = buildCellPlan(cellC, fakeCkpt, tmpOut);
  const argvC = planC.argv;

  // global 0: emit --lora-scale 0
  assert.ok(argvC.includes('--lora-scale'), 'C: zero-LoRA must emit --lora-scale');
  assert.ok(
    parseFloat(argAfter(argvC, '--lora-scale') ?? 'NaN') === 0,
    `C: --lora-scale must be 0; got ${argAfter(argvC, '--lora-scale')}`
  );
  assert.ok(!argvC.includes('--lora-scale-lm'), 'C: zero-LoRA must not emit --lora-scale-lm');
  assert.ok(!argvC.includes('--lora-scale-dit'), 'C: zero-LoRA must not emit --lora-scale-dit');

  // cfg 1.5 (default): no --cfg
  assert.ok(!argvC.includes('--cfg'), 'C: cfg 1.5 must not emit --cfg');

  // planA also has manifestItems and faPlan fields (structural check)
  assert.ok(Array.isArray(planA.manifestItems), 'plan must have manifestItems array');
  assert.ok(planA.faPlan != null, 'plan must have faPlan');
  assert.ok(planA.ckptDir === fakeCkpt, 'plan must record ckptDir');
});

// ---------------------------------------------------------------------------
// T4 - end-to-end --dry-run via CLI
// ---------------------------------------------------------------------------

test('T4: dry-run prints JSON plan, spot-checks scene-03 text, creates no files', () => {
  const tmpRoot = mkdtempSync(join(tmpdir(), 'c7-e2e-ckpt-'));
  const tmpOut = mkdtempSync(join(tmpdir(), 'c7-e2e-out-'));

  // Fake checkpoint root with one valid step
  const validDir = join(tmpRoot, 'step_0000400');
  mkdirSync(validDir);
  writeFileSync(join(validDir, 'lora_config.json'), '{}');

  // Grid: 1 step x 1 scale x 1 cfg = 1 cell
  const grid = {
    steps: [400],
    scales: [{ global: 1.0 }],
    cfgs: [1.5],
    scenes: [3, 5],
    takes: 3,
  };
  const gridFile = join(tmpRoot, 'grid.json');
  writeFileSync(gridFile, JSON.stringify(grid));

  const result = spawnSync(
    'node',
    [
      join(ROOT, 'scripts/c7-sweep.mjs'),
      '--grid', gridFile,
      '--out', tmpOut,
      '--ckpt-root', tmpRoot,
      '--dry-run',
    ],
    { encoding: 'utf8', timeout: 30_000 }
  );

  assert.equal(
    result.status, 0,
    `dry-run must exit 0; stderr:\n${result.stderr}`
  );

  let plans: CellPlan[];
  try {
    plans = JSON.parse(result.stdout);
  } catch {
    assert.fail(`stdout is not valid JSON:\n${result.stdout.slice(0, 800)}`);
  }

  assert.equal(plans.length, 1, '1 step x 1 scale x 1 cfg = 1 cell plan');

  const plan = plans[0];
  // Required plan fields
  assert.equal(plan.id, 's0400-g1.00-cfg1.5', 'plan.id must match cell id');
  assert.equal(plan.cwd, '/srv/src/voxcpm', 'plan.cwd must be voxcpm dir');
  assert.ok(Array.isArray(plan.argv), 'plan.argv must be array');
  assert.ok(plan.ckptDir, 'plan.ckptDir must be present');
  assert.ok(Array.isArray(plan.manifestItems), 'plan.manifestItems must be array');
  assert.ok(plan.outDir, 'plan.outDir must be present');
  assert.ok(plan.faPlan != null, 'plan.faPlan must be present');

  // --- Spot-check: manifestItems scene-03 text matches joined stripped say fields ---
  const narrationPath = resolveNarrationPath(join(ROOT, 'training/course-100'));
  assert.ok(narrationPath, 'training/course-100/narration.yaml must exist');
  const cues: any[] = loadNarration(narrationPath!);

  const scene3Cues = cues.filter((c: any) => c.scene === 3);
  assert.ok(scene3Cues.length > 0, 'scene 3 must have cues in narration.yaml');
  const expectedText3 = scene3Cues.map((c: any) => stripSayText(c.say)).join(' ');

  const item3 = plan.manifestItems.find((it: any) => it.label === 'scene-03');
  assert.ok(item3, 'manifestItems must include an entry labelled scene-03');
  assert.equal(
    item3.text,
    expectedText3,
    'scene-03 manifest text must be joined stripped say fields of all scene-3 cues'
  );

  // scene-05 also present
  const item5 = plan.manifestItems.find((it: any) => it.label === 'scene-05');
  assert.ok(item5, 'manifestItems must include an entry labelled scene-05');

  // No files created under tmpOut
  let outContents: string[] = [];
  try {
    outContents = readdirSync(tmpOut);
  } catch {
    // dir absent counts as empty
  }
  assert.equal(outContents.length, 0, 'dry-run must not write any files under --out');
});

// ---------------------------------------------------------------------------
// T5 - dry-run CI-safety: works without nvidia-smi, uv, or voxcpm venv
// ---------------------------------------------------------------------------

test('T5: dry-run works in CI with no GPU tooling in PATH', () => {
  const tmpRoot = mkdtempSync(join(tmpdir(), 'c7-ci-ckpt-'));
  const tmpOut = mkdtempSync(join(tmpdir(), 'c7-ci-out-'));

  mkdirSync(join(tmpRoot, 'step_0000400'));
  writeFileSync(join(tmpRoot, 'step_0000400', 'lora_config.json'), '{}');

  const grid = { steps: [400], scales: [{ global: 1.0 }], cfgs: [1.5] };
  const gridFile = join(tmpRoot, 'grid.json');
  writeFileSync(gridFile, JSON.stringify(grid));

  // Restrict PATH to node + basic system dirs only (no nvidia-smi, uv, python venvs)
  const nodeDir = dirname(process.execPath);
  const env = { ...process.env, PATH: `${nodeDir}:/usr/bin:/bin` };

  const result = spawnSync(
    'node',
    [
      join(ROOT, 'scripts/c7-sweep.mjs'),
      '--grid', gridFile,
      '--out', tmpOut,
      '--ckpt-root', tmpRoot,
      '--dry-run',
    ],
    { encoding: 'utf8', timeout: 30_000, env }
  );

  assert.equal(
    result.status, 0,
    `dry-run must exit 0 without nvidia-smi/uv/venv; stderr:\n${result.stderr}`
  );

  // stdout must be valid JSON with one plan
  let plans: any[];
  try {
    plans = JSON.parse(result.stdout);
  } catch {
    assert.fail(`stdout must be JSON even in CI; got:\n${result.stdout.slice(0, 400)}`);
  }
  assert.equal(plans.length, 1, 'CI dry-run must produce 1 plan');
});
