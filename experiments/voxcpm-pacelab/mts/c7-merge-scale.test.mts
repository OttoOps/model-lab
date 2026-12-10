/**
 * TDD RED step - candidate c7, angle c7-a5: repo-local LoRA merge script with
 * per-prefix scale support.
 *
 * Tests: scripts/lib/merge-voxcpm-lora.py
 * All tests MUST FAIL against the current tree (script absent).
 *
 * Run: npx tsc && node --test scripts/c7-merge-scale.test.mjs
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import {
  existsSync,
  mkdtempSync,
  mkdirSync,
  readFileSync,
  statSync,
} from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { tmpdir } from 'node:os';

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = join(__dirname, '..');
const MERGE_SCRIPT = join(REPO_ROOT, 'scripts', 'lib', 'merge-voxcpm-lora.py');
const VENV_PYTHON = '/srv/src/voxcpm/.venv/bin/python';
const HAS_VENV = existsSync(VENV_PYTHON);

// ---------------------------------------------------------------------------
// Fixture: build once (module-level, synchronous) when venv is present.
// base/model.safetensors: float32 4x4 weights for 3 lora-adapted modules + 1 untouched.
// base/config.json: dummy JSON.
// lora/lora_config.json: {base_model, lora_config: {r:2, alpha:4}}.
// lora/lora_weights.safetensors: lora_A (2x4) / lora_B (4x2) per module.
// ---------------------------------------------------------------------------

const FIXTURE_BUILD_PROG = (baseDir: string, loraDir: string) => `
import sys, json, torch
from safetensors.torch import save_file
from pathlib import Path

base_dir = Path(${JSON.stringify(baseDir)})
lora_dir = Path(${JSON.stringify(loraDir)})
base_dir.mkdir(parents=True, exist_ok=True)
lora_dir.mkdir(parents=True, exist_ok=True)

def make_weight(seed):
    return (torch.arange(16, dtype=torch.float32).reshape(4, 4) + 1) * (seed + 1) * 0.1

weights = {
    'base_lm.a.q_proj.weight':               make_weight(0),
    'residual_lm.b.q_proj.weight':           make_weight(1),
    'feat_decoder.estimator.c.q_proj.weight': make_weight(2),
    'other.weight':                          make_weight(3),
}
save_file(weights, base_dir / 'model.safetensors')
(base_dir / 'config.json').write_text(json.dumps({'dummy': True}))

lora_cfg = {
    'base_model': str(base_dir),
    'lora_config': {'r': 2, 'alpha': 4.0, 'target_modules': ['q_proj']},
}
(lora_dir / 'lora_config.json').write_text(json.dumps(lora_cfg))

def make_lora_pair(seed):
    A = (torch.arange(8, dtype=torch.float32).reshape(2, 4) + 1) * (seed + 1) * 0.01
    B = (torch.arange(8, dtype=torch.float32).reshape(4, 2) + 1) * (seed + 1) * 0.01
    return A, B

lora_w = {}
for i, mod in enumerate(['base_lm.a.q_proj', 'residual_lm.b.q_proj', 'feat_decoder.estimator.c.q_proj']):
    A, B = make_lora_pair(i)
    lora_w[f'{mod}.lora_A'] = A
    lora_w[f'{mod}.lora_B'] = B

save_file(lora_w, lora_dir / 'lora_weights.safetensors')
print('OK')
`;

let FIXTURE_BASE = '';
let FIXTURE_LORA = '';

if (HAS_VENV) {
  const fixtureRoot = mkdtempSync(join(tmpdir(), 'c7-a5-fixture-'));
  FIXTURE_BASE = join(fixtureRoot, 'base');
  FIXTURE_LORA = join(fixtureRoot, 'lora');
  const buildResult = spawnSync(
    VENV_PYTHON,
    ['-c', FIXTURE_BUILD_PROG(FIXTURE_BASE, FIXTURE_LORA)],
    { encoding: 'utf8', timeout: 30_000, cwd: REPO_ROOT }
  );
  if (buildResult.status !== 0 || buildResult.stdout.trim() !== 'OK') {
    throw new Error(
      `Fixture build failed: stdout=${buildResult.stdout.slice(0, 300)} stderr=${buildResult.stderr.slice(0, 400)}`
    );
  }
}

// ---------------------------------------------------------------------------
// T1 - venv-guarded: --scale-lm 0.5 --scale-dit 1.0 produces correct deltas
// ---------------------------------------------------------------------------
test(
  'T1: merge --scale-lm 0.5 --scale-dit 1.0 produces correct per-prefix deltas',
  { skip: !HAS_VENV },
  () => {
    const outDir = mkdtempSync(join(tmpdir(), 'c7-a5-t1-out-'));

    const merge = spawnSync(
      VENV_PYTHON,
      [MERGE_SCRIPT, '--lora', FIXTURE_LORA, '--out', outDir, '--scale-lm', '0.5', '--scale-dit', '1.0'],
      { encoding: 'utf8', timeout: 60_000, cwd: REPO_ROOT }
    );
    assert.equal(
      merge.status, 0,
      `T1: merge exited nonzero; stdout=${merge.stdout.slice(0, 200)}; stderr=${merge.stderr.slice(0, 400)}`
    );

    const verifyProg = `
import sys, json, torch
from safetensors.torch import load_file
from pathlib import Path

base_f = load_file(${JSON.stringify(join(FIXTURE_BASE, 'model.safetensors'))})
merged_f = load_file(${JSON.stringify(join(outDir, 'model.safetensors'))})
lora_f  = load_file(${JSON.stringify(join(FIXTURE_LORA, 'lora_weights.safetensors'))})

alpha, r = 4.0, 2

# prefix -> scale
scales = {
    'base_lm.': 0.5,
    'residual_lm.': 0.5,
    'feat_decoder.': 1.0,
}

def prefix_scale(mod_key):
    for pfx, s in scales.items():
        if mod_key.startswith(pfx):
            return s
    return 1.0

modules = ['base_lm.a.q_proj', 'residual_lm.b.q_proj', 'feat_decoder.estimator.c.q_proj']
for mod in modules:
    wk = f'{mod}.weight'
    base_w  = base_f[wk].float()
    merged_w = merged_f[wk].float()
    A = lora_f[f'{mod}.lora_A'].float()
    B = lora_f[f'{mod}.lora_B'].float()
    s = prefix_scale(wk)
    expected = base_w + (B @ A) * (alpha / r) * s
    diff = (merged_w - expected).abs().max().item()
    assert diff < 1e-5, f'{wk}: max diff {diff}; s={s}'

# other.weight must be untouched
diff_other = (base_f['other.weight'].float() - merged_f['other.weight'].float()).abs().max().item()
assert diff_other < 1e-8, f'other.weight was modified: diff={diff_other}'

# config.json must be copied verbatim
import json as _json
merged_cfg = _json.loads(Path(${JSON.stringify(join(outDir, 'config.json'))}).read_text())
assert merged_cfg == {'dummy': True}, f'config.json mismatch: {merged_cfg}'

print('OK')
`;

    const verify = spawnSync(VENV_PYTHON, ['-c', verifyProg], {
      encoding: 'utf8',
      timeout: 30_000,
      cwd: REPO_ROOT,
    });
    assert.ok(
      verify.stdout.trim() === 'OK',
      `T1 verifier: got stdout=${verify.stdout.slice(0, 300)}; stderr=${verify.stderr.slice(0, 400)}`
    );
    assert.equal(verify.status, 0, `T1 verifier exited nonzero: ${verify.stderr.slice(0, 400)}`);
  }
);

// ---------------------------------------------------------------------------
// T2 - venv-guarded: MERGE_PROVENANCE.json contains required keys
// ---------------------------------------------------------------------------
test(
  'T2: MERGE_PROVENANCE.json contains lora_scale, per_prefix_modules, merged_modules',
  { skip: !HAS_VENV },
  () => {
    const outDir = mkdtempSync(join(tmpdir(), 'c7-a5-t2-out-'));

    const merge = spawnSync(
      VENV_PYTHON,
      [MERGE_SCRIPT, '--lora', FIXTURE_LORA, '--out', outDir, '--scale-lm', '0.5', '--scale-dit', '1.0'],
      { encoding: 'utf8', timeout: 60_000, cwd: REPO_ROOT }
    );
    assert.equal(
      merge.status, 0,
      `T2: merge exited nonzero; stderr=${merge.stderr.slice(0, 400)}`
    );

    const provPath = join(outDir, 'MERGE_PROVENANCE.json');
    assert.ok(existsSync(provPath), 'T2: MERGE_PROVENANCE.json not found');

    const prov = JSON.parse(readFileSync(provPath, 'utf8'));

    // lora_scale mapping
    assert.ok(prov.lora_scale, 'T2: lora_scale key missing');
    assert.equal(prov.lora_scale['base_lm.'], 0.5, 'T2: lora_scale[base_lm.] must be 0.5');
    assert.equal(prov.lora_scale['residual_lm.'], 0.5, 'T2: lora_scale[residual_lm.] must be 0.5');
    assert.equal(prov.lora_scale['feat_decoder.'], 1.0, 'T2: lora_scale[feat_decoder.] must be 1.0');

    // per_prefix_modules counts
    assert.ok(prov.per_prefix_modules, 'T2: per_prefix_modules key missing');
    assert.equal(prov.per_prefix_modules['base_lm.'], 1, 'T2: per_prefix_modules[base_lm.] must be 1');
    assert.equal(prov.per_prefix_modules['residual_lm.'], 1, 'T2: per_prefix_modules[residual_lm.] must be 1');
    assert.equal(prov.per_prefix_modules['feat_decoder.'], 1, 'T2: per_prefix_modules[feat_decoder.] must be 1');

    // merged_modules total
    assert.equal(prov.merged_modules, 3, 'T2: merged_modules must be 3');

    // base keys inherited from original provenance
    assert.ok(typeof prov.base_model === 'string', 'T2: base_model must be string');
    assert.ok(typeof prov.lora_checkpoint === 'string', 'T2: lora_checkpoint must be string');
    assert.ok(typeof prov.scale === 'number', 'T2: scale (alpha/r) must be number');
  }
);

// ---------------------------------------------------------------------------
// T3 - venv-guarded: no scale flags -> byte-level equivalence with alpha/r formula
// ---------------------------------------------------------------------------
test(
  'T3: no --scale flags -> delta matches plain (alpha/r) * 1.0 formula',
  { skip: !HAS_VENV },
  () => {
    const outDir = mkdtempSync(join(tmpdir(), 'c7-a5-t3-out-'));

    const merge = spawnSync(
      VENV_PYTHON,
      [MERGE_SCRIPT, '--lora', FIXTURE_LORA, '--out', outDir],
      { encoding: 'utf8', timeout: 60_000, cwd: REPO_ROOT }
    );
    assert.equal(
      merge.status, 0,
      `T3: merge exited nonzero; stderr=${merge.stderr.slice(0, 400)}`
    );

    const verifyProg = `
import sys
from safetensors.torch import load_file

base_f   = load_file(${JSON.stringify(join(FIXTURE_BASE, 'model.safetensors'))})
merged_f = load_file(${JSON.stringify(join(outDir, 'model.safetensors'))})
lora_f   = load_file(${JSON.stringify(join(FIXTURE_LORA, 'lora_weights.safetensors'))})

alpha, r = 4.0, 2

for mod in ['base_lm.a.q_proj', 'residual_lm.b.q_proj', 'feat_decoder.estimator.c.q_proj']:
    wk = f'{mod}.weight'
    base_w   = base_f[wk].float()
    merged_w = merged_f[wk].float()
    A = lora_f[f'{mod}.lora_A'].float()
    B = lora_f[f'{mod}.lora_B'].float()
    expected = base_w + (B @ A) * (alpha / r)  # s=1.0 everywhere
    diff = (merged_w - expected).abs().max().item()
    assert diff < 1e-5, f'{wk}: max diff {diff} with no-scale merge'

# other.weight untouched
diff_o = (base_f['other.weight'].float() - merged_f['other.weight'].float()).abs().max().item()
assert diff_o < 1e-8, f'other.weight modified in no-scale run: {diff_o}'

print('OK')
`;

    const verify = spawnSync(VENV_PYTHON, ['-c', verifyProg], {
      encoding: 'utf8',
      timeout: 30_000,
      cwd: REPO_ROOT,
    });
    assert.ok(
      verify.stdout.trim() === 'OK',
      `T3 verifier: got stdout=${verify.stdout.slice(0, 300)}; stderr=${verify.stderr.slice(0, 400)}`
    );
    assert.equal(verify.status, 0, `T3 verifier exited nonzero: ${verify.stderr.slice(0, 400)}`);
  }
);

// ---------------------------------------------------------------------------
// T4 - venv-guarded: overwrite protection - no --force exits nonzero; --force succeeds
// ---------------------------------------------------------------------------
test(
  'T4: rerun without --force exits nonzero, leaves model.safetensors unchanged; with --force succeeds',
  { skip: !HAS_VENV },
  () => {
    const outDir = mkdtempSync(join(tmpdir(), 'c7-a5-t4-out-'));

    // First run: should succeed
    const run1 = spawnSync(
      VENV_PYTHON,
      [MERGE_SCRIPT, '--lora', FIXTURE_LORA, '--out', outDir],
      { encoding: 'utf8', timeout: 60_000, cwd: REPO_ROOT }
    );
    assert.equal(
      run1.status, 0,
      `T4: first merge failed; stderr=${run1.stderr.slice(0, 400)}`
    );

    const modelPath = join(outDir, 'model.safetensors');
    assert.ok(existsSync(modelPath), 'T4: model.safetensors not written after first run');
    const originalMtime = statSync(modelPath).mtimeMs;
    const originalBytes = readFileSync(modelPath);

    // Second run without --force: must exit nonzero
    const run2 = spawnSync(
      VENV_PYTHON,
      [MERGE_SCRIPT, '--lora', FIXTURE_LORA, '--out', outDir],
      { encoding: 'utf8', timeout: 60_000, cwd: REPO_ROOT }
    );
    assert.notEqual(
      run2.status, 0,
      `T4: second run without --force must exit nonzero; stdout=${run2.stdout.slice(0, 200)}`
    );
    const msg2 = run2.stdout + run2.stderr;
    assert.ok(
      msg2.includes('model.safetensors') || msg2.toLowerCase().includes('exist') || msg2.toLowerCase().includes('force'),
      `T4: error message must mention the file or --force; got: ${msg2.slice(0, 400)}`
    );

    // model.safetensors must be unchanged (same bytes)
    const afterBytes = readFileSync(modelPath);
    assert.deepEqual(afterBytes, originalBytes, 'T4: model.safetensors modified by failed no-force rerun');

    // Third run with --force: must succeed
    const run3 = spawnSync(
      VENV_PYTHON,
      [MERGE_SCRIPT, '--lora', FIXTURE_LORA, '--out', outDir, '--force'],
      { encoding: 'utf8', timeout: 60_000, cwd: REPO_ROOT }
    );
    assert.equal(
      run3.status, 0,
      `T4: run with --force failed; stderr=${run3.stderr.slice(0, 400)}`
    );
  }
);

// ---------------------------------------------------------------------------
// T5 - stock python3: invalid scale value exits nonzero; no ModuleNotFoundError
// ---------------------------------------------------------------------------
test('T5: --scale 2.5 exits nonzero mentioning valid range (stock python3)', () => {
  // T5 uses stock python3 - validation must fire before any torch import
  const r = spawnSync(
    'python3',
    [MERGE_SCRIPT, '--lora', '/nonexistent', '--out', '/nonexistent', '--scale', '2.5'],
    { encoding: 'utf8', timeout: 15_000, cwd: REPO_ROOT }
  );

  assert.notEqual(r.status, 0, 'T5: expected nonzero exit for --scale 2.5');

  const combined = r.stdout + r.stderr;
  // Must mention the valid range in some form
  const mentionsRange =
    combined.includes('2.0') ||
    combined.includes('[0') ||
    combined.includes('range') ||
    combined.includes('valid') ||
    combined.includes('2.5');
  assert.ok(
    mentionsRange,
    `T5: error output must mention the valid range or the invalid value; got: ${combined.slice(0, 400)}`
  );

  // Must NOT contain ModuleNotFoundError (heavy imports must be deferred)
  assert.ok(
    !r.stderr.includes('ModuleNotFoundError'),
    `T5: stderr must NOT contain ModuleNotFoundError; got: ${r.stderr.slice(0, 400)}`
  );
});

// ---------------------------------------------------------------------------
// T5b - stock python3: --scale -0.1 also exits nonzero and mentions the value/range
// ---------------------------------------------------------------------------
test('T5b: --scale -0.1 exits nonzero mentioning value or range (stock python3)', () => {
  const r = spawnSync(
    'python3',
    [MERGE_SCRIPT, '--lora', '/nonexistent', '--out', '/nonexistent', '--scale', '-0.1'],
    { encoding: 'utf8', timeout: 15_000, cwd: REPO_ROOT }
  );
  assert.notEqual(r.status, 0, 'T5b: expected nonzero exit for --scale -0.1');
  const combined = r.stdout + r.stderr;
  const mentionsInvalid =
    combined.includes('-0.1') ||
    combined.includes('range') ||
    combined.includes('valid') ||
    combined.includes('[0');
  assert.ok(
    mentionsInvalid,
    `T5b: error must mention the invalid value or valid range; got: ${combined.slice(0, 400)}`
  );
  assert.ok(
    !r.stderr.includes('ModuleNotFoundError'),
    `T5b: stderr must NOT contain ModuleNotFoundError; got: ${r.stderr.slice(0, 400)}`
  );
});

// ---------------------------------------------------------------------------
// T6 - stock python3 (always runs in CI): AST-parse merge script for required API
// ---------------------------------------------------------------------------
test('T6: AST-parse merge-voxcpm-lora.py for required flags and resolve_scales import', () => {
  const prog = `
import ast, sys

with open(${JSON.stringify(MERGE_SCRIPT)}) as f:
    src = f.read()

tree = ast.parse(src)

# Collect all add_argument string-literal first args
add_arg_names = set()
for node in ast.walk(tree):
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == 'add_argument':
            for a in node.args:
                if isinstance(a, ast.Constant) and isinstance(a.value, str):
                    add_arg_names.add(a.value)

required_flags = ['--scale', '--scale-lm', '--scale-dit', '--force']
missing = [f for f in required_flags if f not in add_arg_names]
assert not missing, f"Missing add_argument calls for: {missing}"

# Check source references resolve_scales from lora_scale
assert 'resolve_scales' in src, "Source does not reference resolve_scales"
assert 'lora_scale' in src, "Source does not import from lora_scale"

print('OK')
`;

  const r = spawnSync('python3', ['-c', prog], {
    encoding: 'utf8',
    timeout: 15_000,
    cwd: REPO_ROOT,
  });
  assert.ok(
    r.stdout.trim() === 'OK',
    `T6 expected stdout 'OK'; got: ${r.stdout.slice(0, 200)}; stderr: ${r.stderr.slice(0, 400)}`
  );
  assert.equal(r.status, 0, `T6 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);
});
