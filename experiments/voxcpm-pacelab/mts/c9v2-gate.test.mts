// TDD RED tests - candidate c9v2, angle c9v2-t3-micro-gate-runner.
// All tests MUST FAIL against the current tree.
//
// T1: GridParams gains texts: [{id,text}] mutually exclusive with scenes;
//     scenes-grid regression lock (byte-identical to pre-texts fixture).
// T2: buildCellPlan with texts emits verbatim texts in manifestItems;
//     FA plan ids are <textId>.take.<k>; steer/model/cfg/pace-ref argv unchanged.
// T3: c9v2-gate.mts buildGateGrid emits exact session grid
//     (shared alpha0 cell, random-control cells +2/+6,
//      per-probe cells +-2/+-6, K=5 takes).
// T4: additive guard - c7-sweep and c9-sweep-axes baselines unchanged (inline).
//
// Run: npx tsc && node --test scripts/c9v2-gate.test.mjs

import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { mkdtempSync } from 'node:fs';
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
const C9V2_GATE_MJS = join(__dirname, 'c9v2-gate.mjs');

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

// Scenes-grid fixture locked from current (pre-texts) expandGrid behavior.
// Used in T1b regression lock and T4c.
const SCENES_FIXTURE_GRID: GridParams = {
  steps: [400],
  scales: [{ global: 1.0 }],
  cfgs: [1.5],
  scenes: [3, 5],
  takes: 5,
};

const SCENES_FIXTURE_CELLS: SweepCell[] = [
  {
    id: 's0400-g1.00-cfg1.5',
    step: 400,
    scale: { global: 1.0 },
    cfg: 1.5,
    scenes: [3, 5],
    takes: 5,
  },
];

// Pinned micro-texts shared by T2 and T3.
const MICRO_TEXTS = [
  { id: 'micro-01', text: 'Pack my box with five dozen liquor jugs on the shelf.' },
  { id: 'micro-02', text: 'How vexingly quick daft zebras jump near the pond.' },
];

// Helper: next token after a flag in argv.
function argAfter(argv: string[], flag: string): string | undefined {
  const i = argv.indexOf(flag);
  return i >= 0 ? argv[i + 1] : undefined;
}

// ---------------------------------------------------------------------------
// T1 - GridParams.texts: mutual exclusion + regression lock
// ---------------------------------------------------------------------------

test('T1a: expandGrid with both scenes and texts throws (mutual exclusion)', () => {
  // FAILS in RED: current expandGrid does not validate texts vs scenes.
  assert.throws(
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    () => (expandGrid as any)({
      steps: [400],
      scales: [{ global: 1.0 }],
      cfgs: [1.5],
      scenes: [3],
      texts: [{ id: 'micro-01', text: 'test sentence here.' }],
      takes: 5,
    }),
    (err: Error) => {
      assert.ok(
        err.message.toLowerCase().includes('texts') ||
        err.message.toLowerCase().includes('scenes') ||
        err.message.toLowerCase().includes('mutually exclusive'),
        `error must mention 'texts', 'scenes', or 'mutually exclusive'; got: ${err.message}`
      );
      return true;
    },
    'GridParams.texts and GridParams.scenes must be mutually exclusive'
  );
});

test('T1b regression-lock: scenes-grid expands byte-identically to pre-texts fixture', () => {
  // PASSES in RED: locked against current behavior before texts extension.
  // Must still pass after implementation (strictly additive).
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const cells = (expandGrid as any)(SCENES_FIXTURE_GRID);
  assert.deepStrictEqual(
    cells,
    SCENES_FIXTURE_CELLS,
    'scenes-grid must expand identically after texts support is added (no extra fields)'
  );
});

// ---------------------------------------------------------------------------
// T2 - buildCellPlan with texts
// ---------------------------------------------------------------------------

test('T2a: buildCellPlan with texts emits manifestItems with verbatim label+text', () => {
  // FAILS in RED: current buildCellPlan ignores texts; uses scenes (empty -> 0 items).
  const tmpOut = mkdtempSync(join(tmpdir(), 'c9v2-gate-t2a-'));

  const textCell = {
    id: 'gate-a+0.00',
    model: '/tmp/fake-model',
    scale: { global: 1.0 },
    cfg: 1.5,
    scenes: [] as number[],
    texts: MICRO_TEXTS,
    takes: 5,
  };

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const plan: CellPlan = (buildCellPlan as any)(textCell, '', tmpOut);
  const items = plan.manifestItems;

  assert.equal(
    items.length,
    MICRO_TEXTS.length,
    `manifestItems.length expected ${MICRO_TEXTS.length}; got ${items.length}`
  );

  for (let i = 0; i < MICRO_TEXTS.length; i++) {
    assert.equal(
      items[i].label,
      MICRO_TEXTS[i].id,
      `items[${i}].label expected '${MICRO_TEXTS[i].id}'; got '${items[i].label}'`
    );
    assert.equal(
      items[i].text,
      MICRO_TEXTS[i].text,
      `items[${i}].text must match pinned micro-text verbatim`
    );
  }
});

test('T2b: buildCellPlan with texts emits FA plan ids <textId>.take.<k>', () => {
  // FAILS in RED: current faPlan derives ids from scenes (empty -> 0 items).
  const tmpOut = mkdtempSync(join(tmpdir(), 'c9v2-gate-t2b-'));
  const K = 5;

  const textCell = {
    id: 'gate-a+0.00',
    model: '/tmp/fake-model',
    scale: { global: 1.0 },
    cfg: 1.5,
    scenes: [] as number[],
    texts: MICRO_TEXTS,
    takes: K,
  };

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const plan: CellPlan = (buildCellPlan as any)(textCell, '', tmpOut);
  const faIds = plan.faPlan.items.map((it: { id: string }) => it.id);

  // Expected: for each text id, K take entries in declaration order
  const expectedIds = MICRO_TEXTS.flatMap(t =>
    Array.from({ length: K }, (_, k) => `${t.id}.take.${k}`)
  );

  assert.deepStrictEqual(
    faIds,
    expectedIds,
    `FA plan ids must be <textId>.take.<k>; got ${JSON.stringify(faIds)}`
  );
});

test('T2c: buildCellPlan with texts+steer: steer/model/cfg/pace-ref argv unchanged', () => {
  // PASSES in RED: argv flags derive from steer/model/cfg (not from texts/scenes).
  // Additive guard: must continue to pass after texts implementation.
  const tmpOut = mkdtempSync(join(tmpdir(), 'c9v2-gate-t2c-'));

  const steerTextCell = {
    id: 'gate-p1-a+2.00',
    model: '/tmp/fake-model',
    scale: { global: 1.0 },
    cfg: 2.0,
    scenes: [] as number[],
    texts: MICRO_TEXTS,
    takes: 5,
    steer: { vector: '/tmp/probe1.pt', alpha: 2.0 },
  };

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const plan: CellPlan = (buildCellPlan as any)(steerTextCell, '', tmpOut);
  const argv = plan.argv;

  assert.ok(argv.includes('--steer-vector'), 'must include --steer-vector');
  assert.equal(argAfter(argv, '--steer-vector'), '/tmp/probe1.pt', '--steer-vector value');
  assert.ok(argv.includes('--steer-alpha'), 'must include --steer-alpha');
  const alphaVal = parseFloat(argAfter(argv, '--steer-alpha') ?? 'NaN');
  assert.ok(Math.abs(alphaVal - 2.0) < 1e-9, '--steer-alpha value must be 2.0');

  assert.ok(argv.includes('--model'), 'must include --model for model cell');
  assert.ok(!argv.includes('--lora'), 'must not include --lora for model cell');

  assert.ok(argv.includes('--cfg'), 'must include --cfg for non-default cfg 2.0');

  assert.ok(argv.includes('--pace-ref'), 'must include --pace-ref');
  assert.ok(
    (argAfter(argv, '--pace-ref') ?? '').endsWith('assets/voice/narrator-pace-ref.wav'),
    '--pace-ref must end with assets/voice/narrator-pace-ref.wav'
  );
});

// ---------------------------------------------------------------------------
// T3 - buildGateGrid: exact session grid structure
//
// c9v2-gate.mts does NOT exist yet. This test FAILS in RED with
// ERR_MODULE_NOT_FOUND from the subprocess import.
//
// Spec (pinned contract for the implementation):
//
//   buildGateGrid({ probes, randomVectorPath, texts, takes=5, alphas=[2,6] })
//   -> SweepCell[]
//
//   Grid structure for N probes, alphas=[2,6]:
//     1   shared alpha=0 cell (no steer field)
//     2   random-control cells (+2, +6 using randomVectorPath)
//     N*4 per-probe cells (+2, -2, +6, -6 for each probe.vector)
//
//   All cells carry: takes=5, texts=verbatim input texts.
//   All cell ids are unique.
//   Per-probe cell id contains probe.id.
// ---------------------------------------------------------------------------

test('T3: buildGateGrid emits exact session grid (alpha0 + random-ctrl + per-probe cells)', () => {
  const prog = `
import { buildGateGrid } from ${JSON.stringify(C9V2_GATE_MJS)};
import assert from 'node:assert/strict';

const probes = [
  { id: 'p-alpha', vector: '/tmp/p-alpha.pt' },
  { id: 'p-beta',  vector: '/tmp/p-beta.pt'  },
];
const randomVectorPath = '/tmp/rnd.pt';
const texts = [
  { id: 'micro-01', text: 'Pack my box with five dozen liquor jugs on the shelf.' },
  { id: 'micro-02', text: 'How vexingly quick daft zebras jump near the pond.' },
];

const cells = buildGateGrid({ probes, randomVectorPath, texts });

// 1 alpha0 + 2 random + 2 probes * 4 (+-2, +-6) = 11
assert.equal(cells.length, 11, \`total cell count expected 11; got \${cells.length}\`);

// Exactly 1 shared alpha=0 cell (no steer)
const alpha0 = cells.filter(c => !c.steer);
assert.equal(alpha0.length, 1, 'exactly 1 shared alpha=0 cell');
assert.equal(alpha0[0].takes, 5, 'alpha=0 cell must have takes=5');
assert.ok(Array.isArray(alpha0[0].texts), 'alpha=0 cell must carry texts array');
assert.equal(alpha0[0].texts.length, texts.length, 'alpha=0 texts length matches input');
for (let i = 0; i < texts.length; i++) {
  assert.equal(alpha0[0].texts[i].id, texts[i].id, \`alpha0 texts[\${i}].id\`);
  assert.equal(alpha0[0].texts[i].text, texts[i].text, \`alpha0 texts[\${i}].text verbatim\`);
}

// 2 random-control cells at alpha +2 and +6 (positive only)
const rndCells = cells.filter(c => c.steer?.vector === randomVectorPath);
assert.equal(rndCells.length, 2, '2 random-control cells (+2, +6)');
const rndAlphas = rndCells.map(c => c.steer.alpha).sort((a, b) => a - b);
assert.deepStrictEqual(rndAlphas, [2, 6], 'random-ctrl alphas must be [2, 6]');
for (const rc of rndCells) {
  assert.ok(rc.steer.alpha > 0, 'random-ctrl must use positive alpha');
  assert.equal(rc.takes, 5, \`random-ctrl cell takes=5\`);
  assert.ok(Array.isArray(rc.texts), \`random-ctrl cell must carry texts\`);
  assert.equal(rc.texts.length, texts.length);
}

// Per-probe cells: +-2 and +-6 for each probe
for (const probe of probes) {
  const probeCells = cells.filter(c => c.steer?.vector === probe.vector);
  assert.equal(probeCells.length, 4, \`probe \${probe.id} must have 4 cells (+-2, +-6)\`);

  const probeAlphas = probeCells.map(c => c.steer.alpha).sort((a, b) => a - b);
  assert.deepStrictEqual(probeAlphas, [-6, -2, 2, 6],
    \`probe \${probe.id} alphas must be [-6,-2,+2,+6]\`);

  for (const pc of probeCells) {
    assert.equal(pc.takes, 5, \`probe cell takes=5\`);
    assert.ok(Array.isArray(pc.texts), \`probe cell must carry texts\`);
    assert.equal(pc.texts.length, texts.length);
    assert.ok(
      pc.id.includes(probe.id),
      \`cell id "\${pc.id}" must contain probe id "\${probe.id}"\`
    );
  }
}

// All cell ids unique
const ids = cells.map(c => c.id);
assert.equal(new Set(ids).size, cells.length, 'all cell ids must be distinct');

console.log('OK');
`;

  const r = spawnSync(
    'node',
    ['--input-type=module'],
    {
      input: prog,
      encoding: 'utf8',
      timeout: 30_000,
      cwd: ROOT,
    }
  );

  assert.equal(
    r.status,
    0,
    `T3 expected exit 0; stderr:\n${r.stderr.slice(0, 600)}`
  );
  assert.equal(
    r.stdout.trim(),
    'OK',
    `T3 expected stdout 'OK'; got: ${r.stdout.slice(0, 400)}`
  );
});

// ---------------------------------------------------------------------------
// T4 - additive guard
//
// Re-runs key assertions from c7-sweep.test.mts and c9-sweep-axes.test.mts inline.
// PASSES in RED (existing behavior is unchanged).
// Must continue to pass after the texts extension is applied.
// ---------------------------------------------------------------------------

test('T4a additive-guard: c7-sweep 2x2x2 grid (8 cells, ids unchanged)', () => {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const cells = (expandGrid as any)({
    steps: [400, 450],
    scales: [{ global: 1.0 }, { lm: 0.5, dit: 1.0 }],
    cfgs: [1.5, 2.0],
    scenes: [3, 5],
    takes: 3,
  });

  assert.equal(cells.length, 8, '2 steps x 2 scales x 2 cfgs = 8 cells');
  assert.equal(new Set(cells.map((c: SweepCell) => c.id)).size, 8, 'all ids distinct');

  assert.ok(cells.find((c: SweepCell) => c.id === 's0400-g1.00-cfg1.5'), 's0400-g1.00-cfg1.5');
  assert.ok(cells.find((c: SweepCell) => c.id === 's0400-lm0.50-dit1.00-cfg2.0'), 'asym cfg2.0');
  assert.ok(cells.find((c: SweepCell) => c.id === 's0450-g1.00-cfg1.5'), 's0450-g1.00-cfg1.5');
  assert.ok(cells.find((c: SweepCell) => c.id === 's0450-lm0.50-dit1.00-cfg2.0'), 's0450 asym');

  const cell = cells.find((c: SweepCell) => c.id === 's0400-g1.00-cfg1.5') as SweepCell;
  assert.deepStrictEqual(cell.scale, { global: 1.0 });
  assert.equal(cell.step, 400);
  assert.equal(cell.cfg, 1.5);
  assert.deepStrictEqual(cell.scenes, [3, 5]);
  assert.equal(cell.takes, 3);
});

test('T4b additive-guard: c9-sweep-axes steers axis crosses correctly (unchanged)', () => {
  const vectorPath = '/tmp/steer-v.pt';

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

  assert.equal(cells.length, 2, '1 base x 2 steers = 2 cells');

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const pos = cells.find((c: any) => c.id === 's0400-g1.00-cfg1.5-a+0.50');
  assert.ok(pos, 'expected cell id s0400-g1.00-cfg1.5-a+0.50');
  assert.equal((pos as any).steer?.alpha, 0.5);
  assert.equal((pos as any).steer?.vector, vectorPath);

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const neg = cells.find((c: any) => c.id === 's0400-g1.00-cfg1.5-a-1.50');
  assert.ok(neg, 'expected cell id s0400-g1.00-cfg1.5-a-1.50');
  assert.equal((neg as any).steer?.alpha, -1.5);
  assert.equal((neg as any).steer?.renorm, true);
});

test('T4c additive-guard: c9-sweep-axes regression lock still holds (no extra fields)', () => {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const cells = (expandGrid as any)({
    steps: [400],
    scales: [{ global: 1.0 }],
    cfgs: [1.5],
    scenes: [3, 5],
    takes: 3,
  });

  assert.deepStrictEqual(
    cells,
    [
      {
        id: 's0400-g1.00-cfg1.5',
        step: 400,
        scale: { global: 1.0 },
        cfg: 1.5,
        scenes: [3, 5],
        takes: 3,
      },
    ],
    'scenes-only grid must expand to exact fixture (no extra fields added by texts extension)'
  );
});
