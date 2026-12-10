// RED tests for c9 angle c9-a6-sweep-axes.
// Extends expandGrid / buildCellPlan in scripts/c7-sweep.mts with three new axes:
//
//   steers?: Array<{ vector: string; alpha: number; renorm?: boolean }>
//     Crosses with all existing cells.
//     Cell id gains suffix -a<signed-alpha-2dp>, e.g. -a-1.50 or -a+0.50
//     Cell carries a `steer` field.
//
//   scaleMaps?: string[]  (paths)
//     Crosses with all existing cells.
//     Cell id gains suffix -map<first-8-chars-of-sha256(path)>
//     Cell carries a `scaleMap` field.
//
//   model?: string  (path to a merged model dir; alternative to steps)
//     Cells carry `model` field, NOT `step`.
//     id prefix m-<basename(model)>
//     Supplying both model and steps throws.
//
// T1  - steers axis: crossing, id suffix, cell fields
// T1b - scaleMaps axis: crossing, id suffix (sha), cell fields
// T1c - steers x scaleMaps cartesian product
// T1d - regression lock: c7-style grid (no new keys) deep-equals pre-extension fixture
// T2  - model axis: prefix, cell carries model not step
// T2b - model + steps mutual exclusion throws
// T2c - model x multiple scales/cfgs
// T3  - buildCellPlan: steer cell argv has --steer-vector / --steer-alpha (no --steer-renorm if unset)
// T3b - buildCellPlan: --steer-renorm emitted only when renorm: true; negative alpha correct
// T3c - buildCellPlan: model cell has --model and NO --lora
// T3d - buildCellPlan: scale-map cell has --scale-map and no --lora-scale*
// T4  - c7 baseline regression (additive-only guard): re-runs c7 core assertions inline
// T4b - c7 baseline: zero-LoRA cell unchanged
// T4c - c7 baseline: buildCellPlan baseline argv unchanged

import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { join, dirname, basename } from 'node:path';
import { fileURLToPath } from 'node:url';
import { mkdtempSync, mkdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';

import {
  expandGrid,
  buildCellPlan,
  type GridParams,
  type SweepCell,
  type CellPlan,
} from './c7-sweep.mjs';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = join(__dirname, '..');

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/** 8-char sha256 of a path string (mirrors the expected implementation). */
function pathSha8(p: string): string {
  return createHash('sha256').update(p).digest('hex').slice(0, 8);
}

/** Return the value of the next token after `flag` in argv. */
function argAfter(argv: string[], flag: string): string | undefined {
  const i = argv.indexOf(flag);
  return i >= 0 ? argv[i + 1] : undefined;
}

// ---------------------------------------------------------------------------
// Regression fixture - captured from current (pre-extension) expandGrid output.
// The test asserts that a c7-style grid (no new keys) continues to produce
// byte-identical ids and fields after the extension is applied.
// ---------------------------------------------------------------------------
const C7_FIXTURE_GRID: GridParams = {
  steps: [400],
  scales: [{ global: 1.0 }],
  cfgs: [1.5],
  scenes: [3, 5],
  takes: 3,
};

const C7_FIXTURE_CELLS: SweepCell[] = [
  {
    id: 's0400-g1.00-cfg1.5',
    step: 400,
    scale: { global: 1.0 },
    cfg: 1.5,
    scenes: [3, 5],
    takes: 3,
  },
];

// ---------------------------------------------------------------------------
// T1 - steers axis
// ---------------------------------------------------------------------------

test('T1: expandGrid crosses steers axis with existing cells and generates correct id suffixes', () => {
  const vectorPath = '/tmp/direction-v.pt';

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const cells = (expandGrid as any)({
    steps: [400],
    scales: [{ global: 1.0 }],
    cfgs: [1.5],
    scenes: [3, 5],
    takes: 3,
    steers: [
      { vector: vectorPath, alpha: 0.5 },
      { vector: vectorPath, alpha: -1.5, renorm: true },
    ],
  });

  // 1 step x 1 scale x 1 cfg x 2 steers = 2 cells
  assert.equal(cells.length, 2, '1 base cell x 2 steers = 2 steer cells');

  // Positive alpha: suffix -a+0.50
  const pos = cells.find((c: SweepCell & any) => c.id === 's0400-g1.00-cfg1.5-a+0.50');
  assert.ok(pos, 'expected cell id s0400-g1.00-cfg1.5-a+0.50 for alpha=+0.5');
  assert.equal(pos.steer?.alpha, 0.5, 'steer cell must carry steer.alpha = 0.5');
  assert.equal(pos.steer?.vector, vectorPath, 'steer cell must carry steer.vector');
  assert.ok(!(pos.steer?.renorm), 'renorm must be absent/falsy when not set');

  // Negative alpha: suffix -a-1.50
  const neg = cells.find((c: SweepCell & any) => c.id === 's0400-g1.00-cfg1.5-a-1.50');
  assert.ok(neg, 'expected cell id s0400-g1.00-cfg1.5-a-1.50 for alpha=-1.5');
  assert.equal(neg.steer?.alpha, -1.5, 'steer cell must carry steer.alpha = -1.5');
  assert.equal(neg.steer?.renorm, true, 'renorm must be true when set');
});

// ---------------------------------------------------------------------------
// T1b - scaleMaps axis
// ---------------------------------------------------------------------------

test('T1b: expandGrid crosses scaleMaps axis with existing cells and generates sha suffix', () => {
  const mapPath = '/tmp/scale-map-lm.npz';

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const cells = (expandGrid as any)({
    steps: [400],
    scales: [{ global: 1.0 }],
    cfgs: [1.5],
    scenes: [3, 5],
    takes: 3,
    scaleMaps: [mapPath],
  });

  // 1 step x 1 scale x 1 cfg x 1 scaleMap = 1 cell
  assert.equal(cells.length, 1, '1 base cell x 1 scaleMap = 1 cell');

  const sha = pathSha8(mapPath);
  const expectedId = `s0400-g1.00-cfg1.5-map${sha}`;
  const cell = cells.find((c: SweepCell & any) => c.id === expectedId);
  assert.ok(cell, `expected cell id ${expectedId}`);
  assert.equal(cell.scaleMap, mapPath, 'cell must carry scaleMap path');
});

// ---------------------------------------------------------------------------
// T1c - steers x scaleMaps cartesian product
// ---------------------------------------------------------------------------

test('T1c: expandGrid produces full cartesian product of steers and scaleMaps axes', () => {
  const vecPath = '/tmp/v.pt';
  const mapPath = '/tmp/lm-scale.npz';

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const cells = (expandGrid as any)({
    steps: [400],
    scales: [{ global: 1.0 }],
    cfgs: [1.5],
    scenes: [3, 5],
    takes: 3,
    steers: [{ vector: vecPath, alpha: 0.5 }],
    scaleMaps: [mapPath],
  });

  // 1 x 1 x 1 x 1 steer x 1 scaleMap = 1 combined cell
  assert.equal(cells.length, 1, 'steer x scaleMap should produce 1 combined cell');

  const sha = pathSha8(mapPath);
  const expectedId = `s0400-g1.00-cfg1.5-a+0.50-map${sha}`;
  const cell = cells.find((c: SweepCell & any) => c.id === expectedId);
  assert.ok(cell, `expected combined id ${expectedId}; got ids: ${cells.map((c: any) => c.id).join(', ')}`);
  assert.equal(cell.steer?.alpha, 0.5, 'combined cell carries steer');
  assert.equal(cell.scaleMap, mapPath, 'combined cell carries scaleMap');
});

// ---------------------------------------------------------------------------
// T1d - regression lock
// ---------------------------------------------------------------------------

test('T1d regression-lock: c7-style grid (no new keys) expands deep-equal to pre-extension fixture', () => {
  // Cast to any to allow passing to potentially-extended signature without TS errors
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const cells = expandGrid(C7_FIXTURE_GRID as any);
  assert.deepStrictEqual(
    cells,
    C7_FIXTURE_CELLS,
    'c7-style grid must expand byte-identically to the pre-extension fixture (no extra fields added)'
  );
});

// ---------------------------------------------------------------------------
// T2 - model axis
// ---------------------------------------------------------------------------

test('T2: expandGrid accepts model string and produces m-<basename> prefixed cells', () => {
  const modelPath = '/srv/models/voxcpm2-narrator-s400';

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const cells = (expandGrid as any)({
    model: modelPath,
    scales: [{ global: 1.0 }],
    cfgs: [1.5],
    scenes: [3, 5],
    takes: 3,
  });

  // 1 model x 1 scale x 1 cfg = 1 cell
  assert.equal(cells.length, 1, '1 model x 1 scale x 1 cfg = 1 cell');

  const cell = cells[0] as SweepCell & any;
  const expectedBase = basename(modelPath);
  assert.ok(
    cell.id.startsWith(`m-${expectedBase}`),
    `cell id must start with m-${expectedBase}; got ${cell.id}`
  );
  assert.equal(cell.model, modelPath, 'model cell must carry model field');
  assert.ok(
    !('step' in cell) || cell.step === undefined,
    'model cell must NOT carry a step field'
  );
});

// ---------------------------------------------------------------------------
// T2b - model + steps mutual exclusion
// ---------------------------------------------------------------------------

test('T2b: expandGrid with both model and steps throws', () => {
  assert.throws(
    () => (expandGrid as any)({
      model: '/path/to/model',
      steps: [400],
      scales: [{ global: 1.0 }],
      cfgs: [1.5],
    }),
    (err: Error) => {
      assert.ok(
        err.message.toLowerCase().includes('model') ||
        err.message.toLowerCase().includes('steps'),
        `error must mention 'model' or 'steps'; got: ${err.message}`
      );
      return true;
    },
    'supplying both model and steps must throw'
  );
});

// ---------------------------------------------------------------------------
// T2c - model x multiple scales/cfgs
// ---------------------------------------------------------------------------

test('T2c: model cells with multiple scales/cfgs all carry correct model and id prefix', () => {
  const modelPath = '/models/voxcpm2-narrator';

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const cells = (expandGrid as any)({
    model: modelPath,
    scales: [{ global: 1.0 }, { lm: 0.5, dit: 1.0 }],
    cfgs: [1.5, 2.0],
    scenes: [3, 5],
    takes: 3,
  });

  // 1 model x 2 scales x 2 cfgs = 4 cells
  assert.equal(cells.length, 4, '1 model x 2 scales x 2 cfgs = 4 cells');

  const base = basename(modelPath);
  for (const cell of cells as any[]) {
    assert.ok(
      cell.id.startsWith(`m-${base}`),
      `all model cells must start with m-${base}; got ${cell.id}`
    );
    assert.equal(cell.model, modelPath, 'each cell must carry model field');
    assert.ok(
      !('step' in cell) || cell.step === undefined,
      `model cell must not carry step; got ${cell.step}`
    );
  }
});

// ---------------------------------------------------------------------------
// T3 - buildCellPlan: steer cell argv
// ---------------------------------------------------------------------------

test('T3: buildCellPlan emits --steer-vector and --steer-alpha for steer cells (no --steer-renorm)', () => {
  const tmpOut = mkdtempSync(join(tmpdir(), 'c9-plan-steer-'));
  const fakeCkpt = '/fake/checkpoints/step_0000400';
  const vectorPath = '/path/to/direction.pt';

  const steerCell = {
    id: 's0400-g1.00-cfg1.5-a+0.50',
    step: 400,
    scale: { global: 1.0 },
    cfg: 1.5,
    scenes: [3, 5] as number[],
    takes: 3,
    steer: { vector: vectorPath, alpha: 0.5 },
  };

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const plan: CellPlan = (buildCellPlan as any)(steerCell, fakeCkpt, tmpOut);
  const argv = plan.argv;

  assert.ok(argv.includes('--steer-vector'), 'steer cell argv must include --steer-vector');
  assert.equal(
    argAfter(argv, '--steer-vector'),
    vectorPath,
    '--steer-vector value must be the vector path'
  );

  assert.ok(argv.includes('--steer-alpha'), 'steer cell argv must include --steer-alpha');
  const alphaVal = parseFloat(argAfter(argv, '--steer-alpha') ?? 'NaN');
  assert.ok(
    Math.abs(alphaVal - 0.5) < 1e-9,
    `--steer-alpha must be 0.5; got ${argAfter(argv, '--steer-alpha')}`
  );

  // renorm NOT set -> no --steer-renorm flag
  assert.ok(!argv.includes('--steer-renorm'), 'must not emit --steer-renorm when renorm is not set');

  // Baseline flags preserved
  assert.ok(argv.includes('--lora'), 'steer cell must still have --lora');
  assert.ok(argv.includes('--pace-ref'), 'steer cell must still have --pace-ref');
  assert.ok(argv.includes('--takes'), 'steer cell must still have --takes');
  assert.ok(argv.includes('--manifest'), 'steer cell must still have --manifest');
});

// ---------------------------------------------------------------------------
// T3b - --steer-renorm emitted only when renorm: true; negative alpha
// ---------------------------------------------------------------------------

test('T3b: buildCellPlan emits --steer-renorm only when renorm is true; negative alpha correct', () => {
  const tmpOut = mkdtempSync(join(tmpdir(), 'c9-plan-renorm-'));
  const fakeCkpt = '/fake/checkpoints/step_0000400';

  const steerCellRenorm = {
    id: 's0400-g1.00-cfg1.5-a-1.50',
    step: 400,
    scale: { global: 1.0 },
    cfg: 1.5,
    scenes: [3, 5] as number[],
    takes: 3,
    steer: { vector: '/v.pt', alpha: -1.5, renorm: true },
  };

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const plan: CellPlan = (buildCellPlan as any)(steerCellRenorm, fakeCkpt, tmpOut);
  const argv = plan.argv;

  assert.ok(argv.includes('--steer-renorm'), 'steer cell with renorm=true must emit --steer-renorm');

  const alphaVal = parseFloat(argAfter(argv, '--steer-alpha') ?? 'NaN');
  assert.ok(
    Math.abs(alphaVal - (-1.5)) < 1e-9,
    `--steer-alpha must be -1.5; got ${argAfter(argv, '--steer-alpha')}`
  );
});

// ---------------------------------------------------------------------------
// T3c - model cell: --model present, --lora absent
// ---------------------------------------------------------------------------

test('T3c: buildCellPlan for model cell emits --model and NO --lora', () => {
  const tmpOut = mkdtempSync(join(tmpdir(), 'c9-plan-model-'));
  const modelPath = '/srv/models/voxcpm2-narrator';

  const modelCell = {
    id: `m-${basename(modelPath)}-g1.00-cfg1.5`,
    model: modelPath,
    scale: { global: 1.0 },
    cfg: 1.5,
    scenes: [3, 5] as number[],
    takes: 3,
  };

  // ckptDir is not meaningful for model cells; pass empty string
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const plan: CellPlan = (buildCellPlan as any)(modelCell, '', tmpOut);
  const argv = plan.argv;

  assert.ok(argv.includes('--model'), 'model cell argv must include --model');
  assert.equal(
    argAfter(argv, '--model'),
    modelPath,
    '--model value must be the model path'
  );

  assert.ok(!argv.includes('--lora'), 'model cell must NOT include --lora');

  // Baseline flags preserved
  assert.ok(argv.includes('--pace-ref'), 'model cell must still have --pace-ref');
  assert.ok(argv.includes('--takes'), 'model cell must still have --takes');
  assert.ok(argv.includes('--manifest'), 'model cell must still have --manifest');
});

// ---------------------------------------------------------------------------
// T3d - scale-map cell: --scale-map present, no --lora-scale*
// ---------------------------------------------------------------------------

test('T3d: buildCellPlan for scale-map cell emits --scale-map and no --lora-scale*', () => {
  const tmpOut = mkdtempSync(join(tmpdir(), 'c9-plan-scalemap-'));
  const fakeCkpt = '/fake/checkpoints/step_0000400';
  const mapPath = '/path/to/lm-scale.npz';

  const sha = pathSha8(mapPath);
  const scaleMapCell = {
    id: `s0400-g1.00-cfg1.5-map${sha}`,
    step: 400,
    scale: { global: 1.0 },
    cfg: 1.5,
    scenes: [3, 5] as number[],
    takes: 3,
    scaleMap: mapPath,
  };

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const plan: CellPlan = (buildCellPlan as any)(scaleMapCell, fakeCkpt, tmpOut);
  const argv = plan.argv;

  assert.ok(argv.includes('--scale-map'), 'scale-map cell argv must include --scale-map');
  assert.equal(
    argAfter(argv, '--scale-map'),
    mapPath,
    '--scale-map value must be the map path'
  );

  // No --lora-scale* flags (scale-map overrides them)
  assert.ok(!argv.includes('--lora-scale'), 'scale-map cell must not include --lora-scale');
  assert.ok(!argv.includes('--lora-scale-lm'), 'scale-map cell must not include --lora-scale-lm');
  assert.ok(!argv.includes('--lora-scale-dit'), 'scale-map cell must not include --lora-scale-dit');

  // Baseline flags preserved
  assert.ok(argv.includes('--lora'), 'scale-map cell must still have --lora');
  assert.ok(argv.includes('--pace-ref'), 'scale-map cell must still have --pace-ref');
  assert.ok(argv.includes('--takes'), 'scale-map cell must still have --takes');
  assert.ok(argv.includes('--manifest'), 'scale-map cell must still have --manifest');
});

// ---------------------------------------------------------------------------
// T4 - c7 baseline regression (additive-only guard)
// Re-runs the core assertions from c7-sweep.test.mts inline (no spawns).
// These must continue to pass after the c9 extension is applied.
// ---------------------------------------------------------------------------

test('T4: c7 baseline - expandGrid 2x2x2 grid: 8 cells, ids and fields byte-identical', () => {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const cells = expandGrid({
    steps: [400, 450],
    scales: [{ global: 1.0 }, { lm: 0.5, dit: 1.0 }],
    cfgs: [1.5, 2.0],
    scenes: [3, 5],
    takes: 3,
  } as any);

  assert.equal(cells.length, 8, '2 steps x 2 scales x 2 cfgs = 8 cells');
  assert.equal(new Set(cells.map((c: SweepCell) => c.id)).size, 8, 'all ids must be distinct');

  // Spot-check every id from the original c7 T1 test
  assert.ok(cells.find((c: SweepCell) => c.id === 's0400-g1.00-cfg1.5'));
  assert.ok(cells.find((c: SweepCell) => c.id === 's0400-lm0.50-dit1.00-cfg2.0'));
  assert.ok(cells.find((c: SweepCell) => c.id === 's0450-g1.00-cfg1.5'));
  assert.ok(cells.find((c: SweepCell) => c.id === 's0450-lm0.50-dit1.00-cfg2.0'));
  assert.ok(cells.find((c: SweepCell) => c.id === 's0450-g1.00-cfg2.0'));
  assert.ok(cells.find((c: SweepCell) => c.id === 's0450-lm0.50-dit1.00-cfg1.5'));
  assert.ok(cells.find((c: SweepCell) => c.id === 's0400-g1.00-cfg2.0'));
  assert.ok(cells.find((c: SweepCell) => c.id === 's0400-lm0.50-dit1.00-cfg1.5'));

  // Full field check on the s0400-g1.00-cfg1.5 cell
  const cell = cells.find((c: SweepCell) => c.id === 's0400-g1.00-cfg1.5') as SweepCell;
  assert.deepStrictEqual(cell.scale, { global: 1.0 });
  assert.equal(cell.step, 400);
  assert.equal(cell.cfg, 1.5);
  assert.deepStrictEqual(cell.scenes, [3, 5]);
  assert.equal(cell.takes, 3);
});

// ---------------------------------------------------------------------------
// T4b - c7 baseline: zero-LoRA cell unchanged
// ---------------------------------------------------------------------------

test('T4b: c7 baseline - zero-LoRA cell id and fields unchanged', () => {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const cells = expandGrid({
    steps: [400],
    scales: [{ global: 0 }],
    cfgs: [1.5],
    scenes: [3, 5],
    takes: 3,
  } as any);

  assert.equal(cells.length, 1);
  assert.equal(cells[0].id, 's0400-g0.00-cfg1.5', 'zero-LoRA cell id');
  assert.deepStrictEqual((cells[0] as SweepCell).scale, { global: 0 });
});

// ---------------------------------------------------------------------------
// T4c - c7 baseline: buildCellPlan baseline argv (global 1.0, cfg 1.5) unchanged
// ---------------------------------------------------------------------------

test('T4c: c7 baseline - buildCellPlan global-1.0 cfg-1.5 argv is unchanged', () => {
  const tmpOut = mkdtempSync(join(tmpdir(), 'c9-t4c-'));
  const fakeCkpt = '/fake/checkpoints/step_0000400';

  const cell: SweepCell = {
    id: 's0400-g1.00-cfg1.5',
    step: 400,
    scale: { global: 1.0 },
    cfg: 1.5,
    scenes: [3, 5],
    takes: 3,
  };

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const plan: CellPlan = (buildCellPlan as any)(cell, fakeCkpt, tmpOut);
  const argv = plan.argv;

  assert.ok(argv.includes('--lora'), 'baseline: --lora present');
  assert.equal(argAfter(argv, '--lora'), fakeCkpt, '--lora value is ckptDir');
  assert.ok(argv.includes('--pace-ref'), 'baseline: --pace-ref present');
  assert.ok(
    (argAfter(argv, '--pace-ref') ?? '').endsWith('assets/voice/narrator-pace-ref.wav'),
    '--pace-ref ends with assets/voice/narrator-pace-ref.wav'
  );
  assert.equal(argAfter(argv, '--takes'), '3', '--takes is 3');
  assert.ok(!argv.includes('--lora-scale'), 'global 1.0: no --lora-scale emitted');
  assert.ok(!argv.includes('--cfg'), 'cfg 1.5 (default): no --cfg emitted');
  assert.equal(plan.cwd, '/srv/src/voxcpm', 'cwd must be voxcpm dir');
  assert.equal(plan.outDir, join(tmpOut, cell.id), 'outDir must be <out>/<cellId>');
  assert.ok(Array.isArray(plan.manifestItems), 'manifestItems must be array');
  assert.ok(plan.faPlan != null, 'faPlan must be present');
  assert.equal(plan.ckptDir, fakeCkpt, 'ckptDir must be recorded');
});
