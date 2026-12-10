/**
 * TDD RED step - candidate c9, angle c9-a4-c9b-selection.
 *
 * Tests:
 *   T1 - stock/numpy-guarded: steer_select.score_module dispatch + hand-computed value
 *   T2 - stock/numpy-guarded: steer_select.build_scale_map shape + error cases
 *   T3 - stock python3: lora_scale.load_scale_map validation
 *   T4 - stock python3 driver: voxcpm-batch.py --scale-map flag validation
 *   T5 - venv-guarded: lora_scale.apply_lora_scale_map on synthetic LoRALinear tree
 *   T6 - node: loraScaleArgs scaleMap option (subprocess - avoids static import)
 *   T7 - node source-text: generate-tts.mts --scale-map wiring
 *
 * Run: npx tsc && node --test scripts/c9-select.test.mjs
 * RED: T1-T7 fail at runtime (steer_select.py absent; lora_scale.load_scale_map /
 *      apply_lora_scale_map absent; --scale-map not registered in voxcpm-batch.py;
 *      scaleMap not handled in loraScaleArgs; flagVal('scale-map') absent from
 *      generate-tts.mts).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, writeFileSync, readFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { tmpdir } from 'node:os';

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = join(__dirname, '..');
const STEER_SELECT_PY = join(REPO_ROOT, 'scripts', 'lib', 'steer_select.py');
const LIB_DIR = join(REPO_ROOT, 'scripts', 'lib');
const VOXCPM_BATCH_PY = join(REPO_ROOT, 'scripts', 'lib', 'voxcpm-batch.py');
const GENERATE_TTS = join(REPO_ROOT, 'scripts', 'generate-tts.mts');
const LORA_SCALE_ARGS_MJS = join(REPO_ROOT, 'scripts', 'lib', 'lora-scale-args.mjs');
const VENV_PYTHON = '/srv/src/voxcpm/.venv/bin/python';
const HAS_VENV = existsSync(VENV_PYTHON);

// Probe numpy availability: prefer venv when present, fall back to system python3.
function probeNumpyPython(): string | null {
  if (existsSync(VENV_PYTHON)) {
    const r = spawnSync(VENV_PYTHON, ['-c', 'import numpy'], { encoding: 'utf8', timeout: 10_000 });
    if (r.status === 0) return VENV_PYTHON;
  }
  const r = spawnSync('python3', ['-c', 'import numpy'], { encoding: 'utf8', timeout: 10_000 });
  if (r.status === 0) return 'python3';
  return null;
}

const NUMPY_PYTHON = probeNumpyPython();
const HAS_NUMPY = NUMPY_PYTHON !== null;

// Write a valid c9-scale-map/1 JSON file into dir; return its path.
function writeScaleMap(dir: string, overrides: Record<string, unknown> = {}): string {
  const p = join(dir, 'scale_map.json');
  writeFileSync(p, JSON.stringify({
    schema: 'c9-scale-map/1',
    scales: {
      'base_lm.layers.0.self_attn.q_proj': 1.5,
      'residual_lm.layers.0.self_attn.q_proj': 1.3,
    },
    provenance: { top_k: 2, amp: 1.5 },
    ...overrides,
  }));
  return p;
}

// Run a node ESM snippet that imports loraScaleArgs from the compiled .mjs.
// In RED the import succeeds (the file exists) but the scaleMap behaviour is absent,
// so the assertions inside the snippet fail -> test fails for the right reason.
function runLoraScaleArgsSnippet(
  code: string,
): { status: number | null; stdout: string; stderr: string } {
  const script = `
import { loraScaleArgs } from ${JSON.stringify(LORA_SCALE_ARGS_MJS)};

(async () => {
  ${code}
})().catch(e => { console.error(e.message); process.exit(1); });
`;
  const tmp = join(tmpdir(), `c9-select-t6-${process.pid}-${Date.now()}.mjs`);
  writeFileSync(tmp, script);
  return spawnSync('node', [tmp], { encoding: 'utf8', timeout: 15_000, cwd: REPO_ROOT });
}

// ---------------------------------------------------------------------------
// T1 - score_module: in/out/none dispatch + hand-computed numeric case
// ---------------------------------------------------------------------------
test('T1: steer_select.score_module in/out/none dispatch + hand-computed value',
  { skip: !HAS_NUMPY },
  () => {
    const prog = `
import sys
sys.path.insert(0, ${JSON.stringify(LIB_DIR)})
import numpy as np
from steer_select import score_module

# -----------------------------------------------------------------------
# T1a: A in-dim == len(v) -> (score, 'in'),  score = ||delta@v||
#
#  A = ones(2,4), B = ones(3,2), s = 0.5
#  delta = B@A*s  = ones(3,2)@ones(2,4)*0.5  = 2*ones(3,4)*0.5  = ones(3,4)
#  v = [1,0,0,0]   len=4 == A.shape[1]=4
#  delta@v = ones(3,4)@[1,0,0,0] = [1,1,1];  ||[1,1,1]|| = sqrt(3)
# -----------------------------------------------------------------------
A = np.ones((2, 4), dtype=np.float32)
B = np.ones((3, 2), dtype=np.float32)
s = np.float32(0.5)
v_in = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

score_in, label_in = score_module(A, B, float(s), v_in)
assert label_in == 'in', f"T1a label: expected 'in', got {label_in!r}"
expected_in = float(np.sqrt(3))
assert abs(score_in - expected_in) < 1e-5, (
    f"T1a score: expected {expected_in:.7f}, got {score_in:.7f}"
)

# -----------------------------------------------------------------------
# T1b: only B out-dim == len(v), A in-dim != len(v) -> (score, 'out'),
#      score = ||v@delta||
#
#  v = [1,0,0]  len=3 == B.shape[0]=3,  A.shape[1]=4 != 3
#  v@delta = [1,0,0]@ones(3,4) = ones(4);  ||ones(4)|| = sqrt(4) = 2.0
# -----------------------------------------------------------------------
v_out = np.array([1.0, 0.0, 0.0], dtype=np.float32)
score_out, label_out = score_module(A, B, float(s), v_out)
assert label_out == 'out', f"T1b label: expected 'out', got {label_out!r}"
expected_out = 2.0
assert abs(score_out - expected_out) < 1e-5, (
    f"T1b score: expected {expected_out:.7f}, got {score_out:.7f}"
)

# -----------------------------------------------------------------------
# T1c: len(v) matches neither dim -> (0.0, 'none')
# -----------------------------------------------------------------------
v_none = np.ones(5, dtype=np.float32)
score_none, label_none = score_module(A, B, float(s), v_none)
assert label_none == 'none', f"T1c label: expected 'none', got {label_none!r}"
assert score_none == 0.0, f"T1c score: expected 0.0, got {score_none}"

# -----------------------------------------------------------------------
# T1d: A in-dim == B out-dim == len(v) -> 'in' takes priority
# -----------------------------------------------------------------------
A3 = np.ones((2, 3), dtype=np.float32)   # in-dim = 3
B3 = np.ones((3, 2), dtype=np.float32)   # out-dim = 3
v_both = np.array([1.0, 0.0, 0.0], dtype=np.float32)  # len = 3
_, prio_label = score_module(A3, B3, 1.0, v_both)
assert prio_label == 'in', f"T1d priority: expected 'in' over 'out', got {prio_label!r}"

print('OK')
`;

    const r = spawnSync(NUMPY_PYTHON as string, ['-c', prog], {
      encoding: 'utf8',
      timeout: 20_000,
      cwd: REPO_ROOT,
    });
    assert.ok(
      r.stdout.trim() === 'OK',
      `T1 expected stdout 'OK'; got: ${r.stdout.slice(0, 200)}; stderr: ${r.stderr.slice(0, 400)}`,
    );
    assert.equal(r.status, 0, `T1 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);
  },
);

// ---------------------------------------------------------------------------
// T2 - build_scale_map: schema/scales/provenance shape + error cases
// ---------------------------------------------------------------------------
test('T2: steer_select.build_scale_map output shape, top-k LM filtering, error cases',
  { skip: !HAS_NUMPY },
  () => {
    const prog = `
import sys
sys.path.insert(0, ${JSON.stringify(LIB_DIR)})
from steer_select import build_scale_map

# Scores: 2 base_lm, 1 residual_lm, 1 feat_decoder (must be excluded by build_scale_map)
scores = {
    'base_lm.layers.0.self_attn.q_proj':     3.0,
    'base_lm.layers.0.self_attn.v_proj':     1.0,
    'residual_lm.layers.0.self_attn.q_proj': 2.5,
    'feat_decoder.estimator.layers.0.q_proj': 9.9,
}
result = build_scale_map(scores, top_k=2, amp=1.5)

# schema
assert result.get('schema') == 'c9-scale-map/1', (
    f"schema: expected 'c9-scale-map/1', got {result.get('schema')!r}"
)

# scales: exactly top_k=2 entries, no feat_decoder
scales = result.get('scales', {})
assert len(scales) == 2, (
    f"scales must have exactly 2 entries (top_k=2); got {len(scales)}: {list(scales)}"
)
for mod in scales:
    assert not mod.startswith('feat_decoder'), (
        f"feat_decoder module must never appear in scales; got {mod!r}"
    )

# All values equal amp
for mod, val in scales.items():
    assert val == 1.5, f"scales[{mod!r}] expected amp=1.5, got {val!r}"

# Top-2 from LM+residual: q_proj (3.0) and residual (2.5); v_proj (1.0) excluded
assert 'base_lm.layers.0.self_attn.q_proj' in scales, (
    f"highest-scoring base_lm module missing; got {list(scales)}"
)
assert 'residual_lm.layers.0.self_attn.q_proj' in scales, (
    f"residual_lm module missing; got {list(scales)}"
)
assert 'base_lm.layers.0.self_attn.v_proj' not in scales, (
    f"lower-scoring v_proj should NOT be in top-2"
)

# provenance: dict with at least top_k and amp
prov = result.get('provenance')
assert isinstance(prov, dict), f"provenance must be a dict; got {type(prov)}"
assert 'top_k' in prov, "provenance missing 'top_k'"
assert 'amp' in prov, "provenance missing 'amp'"

# Error: amp outside [1.0, 2.0]
for bad_amp in [0.9, 0.0, 2.1]:
    try:
        build_scale_map(scores, top_k=1, amp=bad_amp)
        assert False, f"Expected error for amp={bad_amp}"
    except (ValueError, AssertionError):
        pass

# Error: top_k > available LM+residual modules (3 available: q_proj, v_proj, residual_q)
try:
    build_scale_map(scores, top_k=4, amp=1.5)
    assert False, "Expected error for top_k=4 > 3 available LM/residual modules"
except (ValueError, AssertionError):
    pass

print('OK')
`;

    const r = spawnSync(NUMPY_PYTHON as string, ['-c', prog], {
      encoding: 'utf8',
      timeout: 20_000,
      cwd: REPO_ROOT,
    });
    assert.ok(
      r.stdout.trim() === 'OK',
      `T2 expected stdout 'OK'; got: ${r.stdout.slice(0, 300)}; stderr: ${r.stderr.slice(0, 400)}`,
    );
    assert.equal(r.status, 0, `T2 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);
  },
);

// ---------------------------------------------------------------------------
// T3 - lora_scale.load_scale_map (stock python3)
// ---------------------------------------------------------------------------

test('T3.1: load_scale_map valid map loads; schema + scales accessible', () => {
  const tmpDir = mkdtempSync(join(tmpdir(), 'c9-t31-'));
  const mapPath = writeScaleMap(tmpDir);

  const prog = `
import sys
sys.path.insert(0, ${JSON.stringify(LIB_DIR)})
from lora_scale import load_scale_map
result = load_scale_map(${JSON.stringify(mapPath)})
assert result['schema'] == 'c9-scale-map/1', f"schema: {result.get('schema')!r}"
assert 'scales' in result, "missing 'scales' key"
assert len(result['scales']) == 2, f"expected 2 entries, got {len(result['scales'])}"
print('OK')
`;
  const r = spawnSync('python3', ['-c', prog], { encoding: 'utf8', timeout: 15_000, cwd: REPO_ROOT });
  assert.ok(
    r.stdout.trim() === 'OK',
    `T3.1 expected 'OK'; got: ${r.stdout.slice(0, 200)}; stderr: ${r.stderr.slice(0, 300)}`,
  );
  assert.equal(r.status, 0, `T3.1 expected exit 0; stderr: ${r.stderr.slice(0, 300)}`);
});

test('T3.2: load_scale_map scale outside [0,2] raises ValueError', () => {
  const tmpDir = mkdtempSync(join(tmpdir(), 'c9-t32-'));
  const mapPath = join(tmpDir, 'bad.json');
  writeFileSync(mapPath, JSON.stringify({
    schema: 'c9-scale-map/1',
    scales: { 'base_lm.layers.0.self_attn.q_proj': 2.5 },
    provenance: {},
  }));

  const prog = `
import sys
sys.path.insert(0, ${JSON.stringify(LIB_DIR)})
from lora_scale import load_scale_map
try:
    load_scale_map(${JSON.stringify(mapPath)})
    assert False, "Expected ValueError for scale=2.5"
except ValueError:
    pass
print('OK')
`;
  const r = spawnSync('python3', ['-c', prog], { encoding: 'utf8', timeout: 15_000, cwd: REPO_ROOT });
  assert.ok(
    r.stdout.trim() === 'OK',
    `T3.2 expected 'OK'; got: ${r.stdout.slice(0, 200)}; stderr: ${r.stderr.slice(0, 300)}`,
  );
  assert.equal(r.status, 0, `T3.2 expected exit 0; stderr: ${r.stderr.slice(0, 300)}`);
});

test('T3.3: load_scale_map feat_decoder.* raises without allow_dit; passes with allow_dit=True', () => {
  const tmpDir = mkdtempSync(join(tmpdir(), 'c9-t33-'));
  const mapPath = join(tmpDir, 'feat.json');
  writeFileSync(mapPath, JSON.stringify({
    schema: 'c9-scale-map/1',
    scales: {
      'base_lm.layers.0.self_attn.q_proj': 1.5,
      'feat_decoder.estimator.layers.0.q_proj': 1.2,
    },
    provenance: {},
  }));

  const prog = `
import sys
sys.path.insert(0, ${JSON.stringify(LIB_DIR)})
from lora_scale import load_scale_map

# Without allow_dit: must raise
try:
    load_scale_map(${JSON.stringify(mapPath)})
    assert False, "Expected error for feat_decoder.* key without allow_dit"
except (ValueError, RuntimeError):
    pass

# With allow_dit=True: must succeed and preserve feat_decoder key
result = load_scale_map(${JSON.stringify(mapPath)}, allow_dit=True)
assert 'feat_decoder.estimator.layers.0.q_proj' in result['scales'], (
    "allow_dit=True must preserve feat_decoder keys"
)

print('OK')
`;
  const r = spawnSync('python3', ['-c', prog], { encoding: 'utf8', timeout: 15_000, cwd: REPO_ROOT });
  assert.ok(
    r.stdout.trim() === 'OK',
    `T3.3 expected 'OK'; got: ${r.stdout.slice(0, 200)}; stderr: ${r.stderr.slice(0, 300)}`,
  );
  assert.equal(r.status, 0, `T3.3 expected exit 0; stderr: ${r.stderr.slice(0, 300)}`);
});

test('T3.4: load_scale_map missing scales key raises', () => {
  const tmpDir = mkdtempSync(join(tmpdir(), 'c9-t34-'));
  const mapPath = join(tmpDir, 'no_scales.json');
  writeFileSync(mapPath, JSON.stringify({ schema: 'c9-scale-map/1', provenance: {} }));

  const prog = `
import sys
sys.path.insert(0, ${JSON.stringify(LIB_DIR)})
from lora_scale import load_scale_map
try:
    load_scale_map(${JSON.stringify(mapPath)})
    assert False, "Expected error for missing 'scales' key"
except (KeyError, ValueError):
    pass
print('OK')
`;
  const r = spawnSync('python3', ['-c', prog], { encoding: 'utf8', timeout: 15_000, cwd: REPO_ROOT });
  assert.ok(
    r.stdout.trim() === 'OK',
    `T3.4 expected 'OK'; got: ${r.stdout.slice(0, 200)}; stderr: ${r.stderr.slice(0, 300)}`,
  );
  assert.equal(r.status, 0, `T3.4 expected exit 0; stderr: ${r.stderr.slice(0, 300)}`);
});

test('T3.5: load_scale_map schema mismatch raises', () => {
  const tmpDir = mkdtempSync(join(tmpdir(), 'c9-t35-'));
  const mapPath = join(tmpDir, 'bad_schema.json');
  writeFileSync(mapPath, JSON.stringify({
    schema: 'wrong-schema/99',
    scales: { 'base_lm.layers.0.q_proj': 1.5 },
    provenance: {},
  }));

  const prog = `
import sys
sys.path.insert(0, ${JSON.stringify(LIB_DIR)})
from lora_scale import load_scale_map
try:
    load_scale_map(${JSON.stringify(mapPath)})
    assert False, "Expected error for schema mismatch"
except (ValueError, KeyError):
    pass
print('OK')
`;
  const r = spawnSync('python3', ['-c', prog], { encoding: 'utf8', timeout: 15_000, cwd: REPO_ROOT });
  assert.ok(
    r.stdout.trim() === 'OK',
    `T3.5 expected 'OK'; got: ${r.stdout.slice(0, 200)}; stderr: ${r.stderr.slice(0, 300)}`,
  );
  assert.equal(r.status, 0, `T3.5 expected exit 0; stderr: ${r.stderr.slice(0, 300)}`);
});

// ---------------------------------------------------------------------------
// T4 - voxcpm-batch.py --scale-map flag validation (stock python3, no GPU)
// ---------------------------------------------------------------------------

test('T4.1: --scale-map without --lora errors before heavy imports; error mentions lora+require', () => {
  const tmpDir = mkdtempSync(join(tmpdir(), 'c9-t41-'));
  const mapPath = writeScaleMap(tmpDir);
  const manifestPath = join(tmpDir, 'm.json');
  writeFileSync(manifestPath, JSON.stringify([]));

  const r = spawnSync(
    'python3',
    [VOXCPM_BATCH_PY, '--model', '/tmp/fake', '--manifest', manifestPath, '--scale-map', mapPath],
    { encoding: 'utf8', timeout: 15_000, cwd: REPO_ROOT },
  );
  assert.notEqual(r.status, 0, 'T4.1 expected nonzero exit');
  const combined = r.stdout + r.stderr;
  assert.ok(
    combined.includes('lora') && (combined.includes('require') || combined.includes('exclusive')),
    `T4.1 expected error mentioning lora+require/exclusive; combined: ${combined.slice(0, 400)}`,
  );
  assert.ok(
    !r.stderr.includes('ModuleNotFoundError'),
    `T4.1 heavy imports must not run; stderr: ${r.stderr.slice(0, 300)}`,
  );
});

test('T4.2: --scale-map + --lora-scale -> mutually exclusive error', () => {
  const tmpDir = mkdtempSync(join(tmpdir(), 'c9-t42-'));
  const mapPath = writeScaleMap(tmpDir);
  const manifestPath = join(tmpDir, 'm.json');
  writeFileSync(manifestPath, JSON.stringify([]));

  const r = spawnSync(
    'python3',
    [
      VOXCPM_BATCH_PY, '--lora', '/tmp/lora', '--manifest', manifestPath,
      '--scale-map', mapPath, '--lora-scale', '0.8',
    ],
    { encoding: 'utf8', timeout: 15_000, cwd: REPO_ROOT },
  );
  assert.notEqual(r.status, 0, 'T4.2 expected nonzero exit');
  const combined = r.stdout + r.stderr;
  assert.ok(
    combined.toLowerCase().includes('exclusive') ||
    combined.includes('mutually') ||
    combined.includes('cannot combine') ||
    combined.includes('cannot use'),
    `T4.2 expected mutually exclusive error; combined: ${combined.slice(0, 400)}`,
  );
});

test('T4.3: --print-config with --lora + valid --scale-map -> JSON has scale_map:{path,n_modules}', () => {
  const tmpDir = mkdtempSync(join(tmpdir(), 'c9-t43-'));
  const mapPath = writeScaleMap(tmpDir);
  const manifestPath = join(tmpDir, 'm.json');
  writeFileSync(manifestPath, JSON.stringify([]));

  const r = spawnSync(
    'python3',
    [
      VOXCPM_BATCH_PY, '--lora', '/tmp/lora', '--manifest', manifestPath,
      '--scale-map', mapPath, '--print-config',
    ],
    { encoding: 'utf8', timeout: 15_000, cwd: REPO_ROOT },
  );
  assert.equal(r.status, 0, `T4.3 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);

  let cfg: Record<string, unknown>;
  try {
    cfg = JSON.parse(r.stdout.trim()) as Record<string, unknown>;
  } catch {
    assert.fail(`T4.3 stdout not valid JSON; stdout: ${r.stdout.slice(0, 400)}`);
  }
  assert.ok('scale_map' in cfg, `T4.3 JSON missing 'scale_map'; keys: ${Object.keys(cfg)}`);
  const sm = cfg['scale_map'] as Record<string, unknown>;
  assert.ok(typeof sm === 'object' && sm !== null, 'T4.3 scale_map must be an object');
  assert.ok('path' in sm, `T4.3 scale_map missing 'path'; got ${JSON.stringify(sm)}`);
  assert.ok('n_modules' in sm, `T4.3 scale_map missing 'n_modules'; got ${JSON.stringify(sm)}`);
  assert.equal(
    sm['n_modules'], 2,
    `T4.3 n_modules expected 2 (map has 2 scales); got ${sm['n_modules']}`,
  );
});

// ---------------------------------------------------------------------------
// T5 - venv-guarded: apply_lora_scale_map on real LoRALinear tree
// ---------------------------------------------------------------------------
test(
  'T5: apply_lora_scale_map: mapped scaled, unmapped untouched, unmatched RuntimeError, returns count',
  { skip: !HAS_VENV },
  () => {
    const prog = `
import sys
sys.path.insert(0, ${JSON.stringify(LIB_DIR)})
import torch
import torch.nn as nn
from voxcpm.modules.layers.lora import LoRALinear

def make_lora(r=2, alpha=4.0):
    base = nn.Linear(4, 4, bias=False)
    return LoRALinear(base, r=r, alpha=alpha)

# Build tree matching the real adapter module structure.
root = nn.Module()

# base_lm.layers.0.self_attn.q_proj
blm = nn.Module()
blm_inner = nn.Module()
blm_attn = nn.Module()
blm_q = make_lora()
blm_attn.q_proj = blm_q
blm_inner.self_attn = blm_attn
blm.layers = nn.ModuleList([blm_inner])
root.base_lm = blm

# residual_lm.layers.0.self_attn.q_proj
rlm = nn.Module()
rlm_inner = nn.Module()
rlm_attn = nn.Module()
rlm_q = make_lora()
rlm_attn.q_proj = rlm_q
rlm_inner.self_attn = rlm_attn
rlm.layers = nn.ModuleList([rlm_inner])
root.residual_lm = rlm

# feat_decoder.estimator.layers.0.q_proj  (NOT in scale map -> must be untouched)
fd = nn.Module()
fd_est = nn.Module()
fd_est_inner = nn.Module()
fd_q = make_lora()
fd_est_inner.q_proj = fd_q
fd_est.layers = nn.ModuleList([fd_est_inner])
fd.estimator = fd_est
root.feat_decoder = fd

# r=2, alpha=4.0 -> _base_scaling = alpha/r = 2.0
BASE = 2.0

scales = {
    'base_lm.layers.0.self_attn.q_proj':     1.5,
    'residual_lm.layers.0.self_attn.q_proj': 1.3,
}

from lora_scale import apply_lora_scale_map
count = apply_lora_scale_map(root, scales)

# Mapped modules: scaling = _base_scaling * s
actual_blm = blm_q.scaling.item()
assert abs(actual_blm - BASE * 1.5) < 1e-6, (
    f"base_lm scaling: expected {BASE * 1.5}, got {actual_blm}"
)
actual_rlm = rlm_q.scaling.item()
assert abs(actual_rlm - BASE * 1.3) < 1e-6, (
    f"residual_lm scaling: expected {BASE * 1.3}, got {actual_rlm}"
)

# Unmapped module: stays at _base_scaling
actual_fd = fd_q.scaling.item()
assert abs(actual_fd - BASE) < 1e-6, (
    f"feat_decoder scaling: expected {BASE} (untouched), got {actual_fd}"
)

# Returns matched count
assert count == 2, f"expected matched count=2, got {count}"

# Unmatched key -> RuntimeError naming the key
try:
    apply_lora_scale_map(root, {'base_lm.nonexistent_module': 1.5})
    assert False, "Expected RuntimeError for unmatched key"
except RuntimeError as e:
    assert 'base_lm.nonexistent_module' in str(e), (
        f"RuntimeError must name the unmatched key; got: {e}"
    )

print('OK')
`;

    const r = spawnSync(VENV_PYTHON, ['-c', prog], {
      encoding: 'utf8',
      timeout: 30_000,
      cwd: REPO_ROOT,
    });
    assert.ok(
      r.stdout.trim() === 'OK',
      `T5 expected stdout 'OK'; got: ${r.stdout.slice(0, 300)}; stderr: ${r.stderr.slice(0, 400)}`,
    );
    assert.equal(r.status, 0, `T5 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);
  },
);

// ---------------------------------------------------------------------------
// T6 - loraScaleArgs scaleMap option (node subprocess)
//
// The .mjs already exists so the import succeeds; scaleMap is not yet
// implemented so behavior assertions fail -> correct RED state.
// ---------------------------------------------------------------------------

test('T6.1: loraScaleArgs({scaleMap:p, useLora:true}) -> ["--scale-map", p]', () => {
  const r = runLoraScaleArgsSnippet(`
    const p = '/tmp/test_scale_map.json';
    const result = loraScaleArgs({ scaleMap: p, useLora: true });
    const expected = ['--scale-map', p];
    if (JSON.stringify(result) !== JSON.stringify(expected))
      throw new Error('Expected ' + JSON.stringify(expected) + ', got ' + JSON.stringify(result));
    console.log('OK');
  `);
  assert.ok(r.stdout.trim() === 'OK', `T6.1 expected OK; stderr: ${r.stderr.slice(0, 300)}`);
});

test('T6.2: loraScaleArgs({scaleMap:p, scale:"0.8", useLora:true}) throws (mutually exclusive)', () => {
  const r = runLoraScaleArgsSnippet(`
    let threw = false;
    try {
      loraScaleArgs({ scaleMap: '/tmp/m.json', scale: '0.8', useLora: true });
    } catch(e) {
      threw = true;
      const msg = e.message || '';
      if (!msg.includes('exclusive') && !msg.includes('mutually') && !msg.includes('cannot combine'))
        throw new Error('Error must mention exclusivity; got: ' + msg);
    }
    if (!threw) throw new Error('Expected throw for scaleMap + scale combination');
    console.log('OK');
  `);
  assert.ok(r.stdout.trim() === 'OK', `T6.2 expected OK; stderr: ${r.stderr.slice(0, 300)}`);
});

test('T6.3: loraScaleArgs({scaleMap:p, scaleLm:"0.5", useLora:true}) throws (mutually exclusive)', () => {
  const r = runLoraScaleArgsSnippet(`
    let threw = false;
    try {
      loraScaleArgs({ scaleMap: '/tmp/m.json', scaleLm: '0.5', useLora: true });
    } catch(e) { threw = true; }
    if (!threw) throw new Error('Expected throw for scaleMap + scaleLm combination');
    console.log('OK');
  `);
  assert.ok(r.stdout.trim() === 'OK', `T6.3 expected OK; stderr: ${r.stderr.slice(0, 300)}`);
});

test('T6.4: loraScaleArgs({scaleMap:p, useLora:false}) throws mentioning --lora', () => {
  const r = runLoraScaleArgsSnippet(`
    let threw = false;
    try {
      loraScaleArgs({ scaleMap: '/tmp/m.json', useLora: false });
    } catch(e) {
      threw = true;
      const msg = e.message || '';
      if (!msg.toLowerCase().includes('lora'))
        throw new Error('Error must mention lora; got: ' + msg);
    }
    if (!threw) throw new Error('Expected throw for scaleMap with useLora=false');
    console.log('OK');
  `);
  assert.ok(r.stdout.trim() === 'OK', `T6.4 expected OK; stderr: ${r.stderr.slice(0, 300)}`);
});

// ---------------------------------------------------------------------------
// T7 - generate-tts.mts source-text: --scale-map reads and lora-branch wiring
// ---------------------------------------------------------------------------

test("T7.1: generate-tts.mts contains flagVal('scale-map')", () => {
  const src = readFileSync(GENERATE_TTS, 'utf8');
  assert.ok(
    src.includes("flagVal('scale-map')"),
    "generate-tts.mts must contain flagVal('scale-map')",
  );
});

test('T7.2: generate-tts.mts spreads scaleMap args into the lora modelArgs branch', () => {
  const src = readFileSync(GENERATE_TTS, 'utf8');
  // After implementation the lora branch spreads scaleMapArgs (or similar).
  const hasLoraBranchWiring =
    src.includes('scaleMapArgs') ||
    (src.includes("'--scale-map'") && src.includes('useLora'));
  assert.ok(
    hasLoraBranchWiring,
    "generate-tts.mts must wire --scale-map on the lora branch " +
    "(expected 'scaleMapArgs' spread or '--scale-map' near useLora)",
  );
});

test('T7.3: generate-tts.mts --scale-map NOT passed on the merged-model branch', () => {
  const src = readFileSync(GENERATE_TTS, 'utf8');
  // Safety: the merged-model modelArgs must not include scale-map.
  // In RED this passes (scale-map is absent everywhere); in GREEN the lora branch
  // has it but the merged branch must not.
  const useMergedIdx = src.indexOf('if (useMerged)');
  const useLoraIdx = src.indexOf('else if (useLora)');
  if (useMergedIdx !== -1 && useLoraIdx !== -1 && useLoraIdx > useMergedIdx) {
    const mergedBlock = src.slice(useMergedIdx, useLoraIdx);
    assert.ok(
      !mergedBlock.includes('--scale-map') && !mergedBlock.includes('scaleMapArgs'),
      `T7.3 merged branch must not include scale-map args; block: ${mergedBlock.slice(0, 400)}`,
    );
  }
  // If block markers not found, the test is vacuously satisfied (T7.1/T7.2 cover the RED case).
});
