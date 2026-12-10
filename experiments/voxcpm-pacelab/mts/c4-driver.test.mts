// TDD RED - c4 angle a3-driver.
// Tests for voxcpm-batch.py --print-manifest-plan flag.
//
// What this pins:
//   T1: --print-manifest-plan on a 3-item fixture -> JSON array of 3 items,
//       each with item_idx, label, text, out, seeds=[]. "Segment-for-segment"
//       means the plan array length == fixture length and each item's
//       label/text/out matches the corresponding fixture item verbatim.
//   T2: --print-manifest-plan --takes 3 -> seeds=[1234,7,42] on every item
//       (TAKE_SEEDS[:3] from the driver constant at voxcpm-batch.py:27).
//   T3-T5: --print-config regression guards for c7/c9 flags. These must
//       remain GREEN after the c4 --print-manifest-plan implementation is
//       added. They guard:
//         T3 - basic --model form: all top-level keys present, gen shape stable.
//         T4 - c7 flag --lora-scale: lora_scales dict non-empty, values numeric.
//         T5 - c9a flag --steer-vector + --steer-alpha: steer block populated.
//
// RED state: T1 and T2 fail because --print-manifest-plan is not yet
// registered in voxcpm-batch.py (argparse exits 2 with "unrecognized
// arguments"). T3-T5 already pass and must remain passing.
//
// Self-skip: all tests skip when stock python3 is not available.
//
// Run: npx tsc && node --test scripts/c4-driver.test.mjs

import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { tmpdir } from 'node:os';

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = join(__dirname, '..');
const VOXCPM_BATCH_PY = join(REPO_ROOT, 'scripts', 'lib', 'voxcpm-batch.py');

// Self-skip guard: probe stock python3 (no venv required).
function python3Available(): boolean {
  const r = spawnSync('python3', ['--version'], { encoding: 'utf8', timeout: 5_000 });
  return r.status === 0;
}
const HAS_PYTHON3 = python3Available();

// TAKE_SEEDS[:3] as defined in voxcpm-batch.py:27 - pinned here as a literal
// regression value so the test fails if the driver constant changes.
const EXPECTED_SEEDS_3 = [1234, 7, 42];

// ---------------------------------------------------------------------------
// Fixture helpers
// ---------------------------------------------------------------------------

/** Write a minimal manifest JSON to dir and return the path. */
function writeFixtureManifest(dir: string): { path: string; items: {label:string; text:string; out:string}[] } {
  const items = [
    { label: 'seg-01', text: 'Hello world.', out: join(dir, 'seg-01.raw.wav') },
    { label: 'seg-02', text: 'Second segment here.', out: join(dir, 'seg-02.raw.wav') },
    { label: 'seg-03', text: 'Third and final.', out: join(dir, 'seg-03.raw.wav') },
  ];
  const path = join(dir, 'manifest.json');
  writeFileSync(path, JSON.stringify(items));
  return { path, items };
}

/** Run voxcpm-batch.py with the given args; returns spawnSync result. */
function runDriver(args: string[]): { status: number | null; stdout: string; stderr: string } {
  return spawnSync('python3', [VOXCPM_BATCH_PY, ...args], {
    encoding: 'utf8',
    timeout: 15_000,
    cwd: REPO_ROOT,
  });
}

// ---------------------------------------------------------------------------
// T1: --print-manifest-plan produces a plan JSON matching the fixture
// segment-for-segment. FAILS (RED): flag not yet in driver.
// ---------------------------------------------------------------------------

test('T1.1: --print-manifest-plan exits 0 and outputs valid JSON',
  { skip: !HAS_PYTHON3 },
  () => {
    const dir = mkdtempSync(join(tmpdir(), 'c4-drv-t1-'));
    const { path: manifestPath } = writeFixtureManifest(dir);

    const r = runDriver([
      '--model', '/tmp/fake',
      '--manifest', manifestPath,
      '--print-manifest-plan',
    ]);

    assert.equal(
      r.status, 0,
      `T1.1 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`,
    );

    let plan: unknown;
    try {
      plan = JSON.parse(r.stdout.trim());
    } catch {
      assert.fail(`T1.1 stdout not valid JSON; stdout: ${r.stdout.slice(0, 400)}`);
    }
    assert.ok(Array.isArray(plan), `T1.1 plan must be a JSON array; got ${typeof plan}`);
  },
);

test('T1.2: plan length == fixture manifest length (segment-for-segment count)',
  { skip: !HAS_PYTHON3 },
  () => {
    const dir = mkdtempSync(join(tmpdir(), 'c4-drv-t12-'));
    const { path: manifestPath, items } = writeFixtureManifest(dir);

    const r = runDriver([
      '--model', '/tmp/fake',
      '--manifest', manifestPath,
      '--print-manifest-plan',
    ]);
    assert.equal(r.status, 0, `T1.2 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);

    const plan = JSON.parse(r.stdout.trim()) as unknown[];
    assert.equal(
      plan.length, items.length,
      `T1.2 plan.length ${plan.length} != fixture.length ${items.length}`,
    );
  },
);

test('T1.3: each plan item has item_idx, label, text, out, seeds fields',
  { skip: !HAS_PYTHON3 },
  () => {
    const dir = mkdtempSync(join(tmpdir(), 'c4-drv-t13-'));
    const { path: manifestPath } = writeFixtureManifest(dir);

    const r = runDriver([
      '--model', '/tmp/fake',
      '--manifest', manifestPath,
      '--print-manifest-plan',
    ]);
    assert.equal(r.status, 0, `T1.3 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);

    const plan = JSON.parse(r.stdout.trim()) as Record<string, unknown>[];
    for (let i = 0; i < plan.length; i++) {
      const item = plan[i];
      assert.ok('item_idx' in item, `T1.3 plan[${i}] missing item_idx`);
      assert.ok('label' in item, `T1.3 plan[${i}] missing label`);
      assert.ok('text' in item, `T1.3 plan[${i}] missing text`);
      assert.ok('out' in item, `T1.3 plan[${i}] missing out`);
      assert.ok('seeds' in item, `T1.3 plan[${i}] missing seeds`);
    }
  },
);

test('T1.4: plan items carry correct item_idx, label, text, out (segment-for-segment match)',
  { skip: !HAS_PYTHON3 },
  () => {
    const dir = mkdtempSync(join(tmpdir(), 'c4-drv-t14-'));
    const { path: manifestPath, items } = writeFixtureManifest(dir);

    const r = runDriver([
      '--model', '/tmp/fake',
      '--manifest', manifestPath,
      '--print-manifest-plan',
    ]);
    assert.equal(r.status, 0, `T1.4 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);

    const plan = JSON.parse(r.stdout.trim()) as Record<string, unknown>[];
    for (let i = 0; i < items.length; i++) {
      const item = plan[i];
      assert.equal(item['item_idx'], i, `T1.4 plan[${i}].item_idx`);
      assert.equal(item['label'], items[i].label, `T1.4 plan[${i}].label`);
      assert.equal(item['text'], items[i].text, `T1.4 plan[${i}].text`);
      assert.equal(item['out'], items[i].out, `T1.4 plan[${i}].out`);
    }
  },
);

test('T1.5: --takes 1 (default) -> seeds=[] on every item',
  { skip: !HAS_PYTHON3 },
  () => {
    const dir = mkdtempSync(join(tmpdir(), 'c4-drv-t15-'));
    const { path: manifestPath } = writeFixtureManifest(dir);

    const r = runDriver([
      '--model', '/tmp/fake',
      '--manifest', manifestPath,
      '--print-manifest-plan',
    ]);
    assert.equal(r.status, 0, `T1.5 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);

    const plan = JSON.parse(r.stdout.trim()) as Record<string, unknown>[];
    for (let i = 0; i < plan.length; i++) {
      const seeds = plan[i]['seeds'];
      assert.deepEqual(seeds, [], `T1.5 plan[${i}].seeds should be [] for --takes 1; got ${JSON.stringify(seeds)}`);
    }
  },
);

// ---------------------------------------------------------------------------
// T2: --print-manifest-plan --takes 3 reports TAKE_SEEDS[:3] per item.
// FAILS (RED): flag not yet in driver.
// ---------------------------------------------------------------------------

test('T2.1: --print-manifest-plan --takes 3 -> seeds=[1234,7,42] on every item',
  { skip: !HAS_PYTHON3 },
  () => {
    const dir = mkdtempSync(join(tmpdir(), 'c4-drv-t21-'));
    const { path: manifestPath, items } = writeFixtureManifest(dir);

    const r = runDriver([
      '--model', '/tmp/fake',
      '--manifest', manifestPath,
      '--print-manifest-plan',
      '--takes', '3',
    ]);
    assert.equal(r.status, 0, `T2.1 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);

    const plan = JSON.parse(r.stdout.trim()) as Record<string, unknown>[];
    assert.equal(plan.length, items.length, `T2.1 plan length ${plan.length} != ${items.length}`);
    for (let i = 0; i < plan.length; i++) {
      const seeds = plan[i]['seeds'];
      assert.deepEqual(
        seeds,
        EXPECTED_SEEDS_3,
        `T2.1 plan[${i}].seeds: expected ${JSON.stringify(EXPECTED_SEEDS_3)}, got ${JSON.stringify(seeds)}`,
      );
    }
  },
);

test('T2.2: --print-manifest-plan --takes 3 -> plan still matches fixture segment-for-segment',
  { skip: !HAS_PYTHON3 },
  () => {
    const dir = mkdtempSync(join(tmpdir(), 'c4-drv-t22-'));
    const { path: manifestPath, items } = writeFixtureManifest(dir);

    const r = runDriver([
      '--model', '/tmp/fake',
      '--manifest', manifestPath,
      '--print-manifest-plan',
      '--takes', '3',
    ]);
    assert.equal(r.status, 0, `T2.2 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);

    const plan = JSON.parse(r.stdout.trim()) as Record<string, unknown>[];
    for (let i = 0; i < items.length; i++) {
      assert.equal(plan[i]['label'], items[i].label, `T2.2 plan[${i}].label`);
      assert.equal(plan[i]['text'], items[i].text, `T2.2 plan[${i}].text`);
    }
  },
);

// ---------------------------------------------------------------------------
// T3: --print-config basic form regression guard.
// Guards that the existing --print-config output is unchanged after c4
// adds --print-manifest-plan. CURRENTLY PASSES; must stay GREEN.
// ---------------------------------------------------------------------------

test('T3: --print-config --model exits 0 with all expected top-level keys',
  { skip: !HAS_PYTHON3 },
  () => {
    const dir = mkdtempSync(join(tmpdir(), 'c4-drv-t3-'));
    const manifestPath = join(dir, 'm.json');
    writeFileSync(manifestPath, JSON.stringify([]));

    const r = runDriver([
      '--model', '/tmp/fake',
      '--manifest', manifestPath,
      '--print-config',
    ]);
    assert.equal(r.status, 0, `T3 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);

    let cfg: Record<string, unknown>;
    try {
      cfg = JSON.parse(r.stdout.trim()) as Record<string, unknown>;
    } catch {
      assert.fail(`T3 stdout not valid JSON; stdout: ${r.stdout.slice(0, 400)}`);
    }
    for (const key of ['mode', 'gen', 'steer', 'lora_scales', 'scale_map', 'takes'] as const) {
      assert.ok(key in cfg, `T3 --print-config output missing key '${key}'; got: ${Object.keys(cfg)}`);
    }
    assert.equal(cfg['mode'], 'model', `T3 mode should be 'model'; got ${cfg['mode']}`);
    const gen = cfg['gen'] as Record<string, unknown>;
    assert.ok('cfg_value' in gen, `T3 gen missing cfg_value`);
    assert.ok('inference_timesteps' in gen, `T3 gen missing inference_timesteps`);
    assert.equal(cfg['takes'], 1, `T3 takes should default to 1`);
  },
);

// ---------------------------------------------------------------------------
// T4: --print-config c7 flag guard: --lora-scale populates lora_scales.
// CURRENTLY PASSES; must stay GREEN after c4 changes.
// ---------------------------------------------------------------------------

test('T4: --print-config --lora --lora-scale 0.8 -> lora_scales dict non-empty with numeric values',
  { skip: !HAS_PYTHON3 },
  () => {
    const dir = mkdtempSync(join(tmpdir(), 'c4-drv-t4-'));
    const manifestPath = join(dir, 'm.json');
    writeFileSync(manifestPath, JSON.stringify([]));

    const r = runDriver([
      '--lora', '/tmp/fake_lora',
      '--manifest', manifestPath,
      '--lora-scale', '0.8',
      '--print-config',
    ]);
    assert.equal(r.status, 0, `T4 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);

    const cfg = JSON.parse(r.stdout.trim()) as Record<string, unknown>;
    const loraScales = cfg['lora_scales'] as Record<string, unknown>;
    assert.ok(
      typeof loraScales === 'object' && loraScales !== null && Object.keys(loraScales).length > 0,
      `T4 lora_scales must be a non-empty object; got ${JSON.stringify(loraScales)}`,
    );
    for (const [key, val] of Object.entries(loraScales)) {
      assert.equal(typeof val, 'number', `T4 lora_scales[${key}] must be numeric; got ${typeof val}`);
    }
    // All three prefix keys must be present (resolve_scales always returns all three).
    assert.ok('base_lm.' in loraScales, `T4 lora_scales missing 'base_lm.' prefix`);
    assert.ok('residual_lm.' in loraScales, `T4 lora_scales missing 'residual_lm.' prefix`);
    assert.ok('feat_decoder.' in loraScales, `T4 lora_scales missing 'feat_decoder.' prefix`);
    // Global scale 0.8 -> all three entries equal 0.8.
    for (const val of Object.values(loraScales)) {
      assert.equal(val, 0.8, `T4 all lora_scales should be 0.8 for global --lora-scale 0.8`);
    }
  },
);

// ---------------------------------------------------------------------------
// T5: --print-config c9a flag guard: --steer-vector + --steer-alpha populates
// steer block. Creates minimal .npz + .meta.json stubs (existence check only).
// CURRENTLY PASSES; must stay GREEN after c4 changes.
// ---------------------------------------------------------------------------

test('T5: --print-config --steer-vector + --steer-alpha -> steer block has correct fields',
  { skip: !HAS_PYTHON3 },
  () => {
    const dir = mkdtempSync(join(tmpdir(), 'c4-drv-t5-'));
    const manifestPath = join(dir, 'm.json');
    const steerBase = join(dir, 'v');
    // The driver checks existence of <steer-vector>.npz and <steer-vector>.meta.json
    // before the --print-config block; create stubs to satisfy the check.
    writeFileSync(manifestPath, JSON.stringify([]));
    writeFileSync(steerBase + '.npz', '');
    writeFileSync(steerBase + '.meta.json', '{}');

    const r = runDriver([
      '--model', '/tmp/fake',
      '--manifest', manifestPath,
      '--steer-vector', steerBase,
      '--steer-alpha', '1.5',
      '--steer-renorm',
      '--print-config',
    ]);
    assert.equal(r.status, 0, `T5 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);

    const cfg = JSON.parse(r.stdout.trim()) as Record<string, unknown>;
    const steer = cfg['steer'] as Record<string, unknown>;
    assert.ok(typeof steer === 'object' && steer !== null, `T5 steer must be an object`);
    assert.equal(steer['vector'], steerBase, `T5 steer.vector mismatch`);
    assert.equal(steer['alpha'], 1.5, `T5 steer.alpha must be 1.5`);
    assert.equal(steer['renorm'], true, `T5 steer.renorm must be true`);
    assert.equal(steer['prefill'], false, `T5 steer.prefill must be false (not passed)`);
  },
);
