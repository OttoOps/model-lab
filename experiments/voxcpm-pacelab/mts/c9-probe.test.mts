/**
 * TDD RED step - candidate c9, angle c9-a1-probe-math.
 *
 * Tests: scripts/lib/steer_probe.py (T1-T3) and module-level torch absence (T4).
 * All tests MUST FAIL against the current tree (steer_probe.py absent).
 *
 * Run: npx tsc && node --test scripts/c9-probe.test.mjs
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { tmpdir } from 'node:os';

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = join(__dirname, '..');
const STEER_PROBE_PY = join(REPO_ROOT, 'scripts', 'lib', 'steer_probe.py');
const VENV_PYTHON = '/srv/src/voxcpm/.venv/bin/python';

// ---------------------------------------------------------------------------
// Probe numpy availability: prefer venv python when present, else system python3.
// ---------------------------------------------------------------------------
function probeNumpyPython(): string | null {
  if (existsSync(VENV_PYTHON)) {
    const r = spawnSync(VENV_PYTHON, ['-c', 'import numpy'], {
      encoding: 'utf8',
      timeout: 10_000,
    });
    if (r.status === 0) return VENV_PYTHON;
  }
  const r = spawnSync('python3', ['-c', 'import numpy'], {
    encoding: 'utf8',
    timeout: 10_000,
  });
  if (r.status === 0) return 'python3';
  return null;
}

const NUMPY_PYTHON = probeNumpyPython();
const HAS_NUMPY = NUMPY_PYTHON !== null;

// ---------------------------------------------------------------------------
// T1 - MeanAccumulator: add([N,H]) batches, mean() = arithmetic mean over all
//      frames, count correct, H mismatch raises, empty mean() raises.
// ---------------------------------------------------------------------------
test('T1: MeanAccumulator add/mean/count', { skip: !HAS_NUMPY }, () => {
  const prog = `
import sys
sys.path.insert(0, ${JSON.stringify(join(REPO_ROOT, 'scripts', 'lib'))})
import numpy as np
from steer_probe import MeanAccumulator

# Two batches of [N, H]; arithmetic mean across all frames
acc = MeanAccumulator()
b1 = np.ones((3, 8), dtype=np.float32)            # 3 frames, all 1.0
b2 = np.ones((5, 8), dtype=np.float32) * 3.0      # 5 frames, all 3.0
acc.add(b1)
acc.add(b2)

assert acc.count == 8, f"count: expected 8, got {acc.count}"
m = acc.mean()
expected = (3 * 1.0 + 5 * 3.0) / 8               # 2.25
assert abs(float(m[0]) - expected) < 1e-5, f"mean value: expected {expected}, got {m[0]}"
assert m.shape == (8,), f"mean shape: expected (8,), got {m.shape}"
assert m.dtype == np.float32, f"mean dtype: expected float32, got {m.dtype}"

# H mismatch: second add has different hidden dim -> must raise
acc2 = MeanAccumulator()
acc2.add(np.ones((2, 8), dtype=np.float32))
try:
    acc2.add(np.ones((2, 16), dtype=np.float32))
    assert False, "Expected error for H mismatch"
except (ValueError, AssertionError):
    pass

# Empty mean() must raise
acc3 = MeanAccumulator()
try:
    acc3.mean()
    assert False, "Expected error for empty mean()"
except (ValueError, RuntimeError):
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
    `T1 expected stdout 'OK'; got: ${r.stdout.slice(0, 200)}; stderr: ${r.stderr.slice(0, 400)}`
  );
  assert.equal(r.status, 0, `T1 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);
});

// ---------------------------------------------------------------------------
// T2 - mean_difference_direction: unit-norm float32 along slow-fast when
//      normalize=True; raw diff + norm when normalize=False; zero diff raises;
//      dim mismatch raises.
// ---------------------------------------------------------------------------
test('T2: mean_difference_direction normalize/raw/errors', { skip: !HAS_NUMPY }, () => {
  const prog = `
import sys
sys.path.insert(0, ${JSON.stringify(join(REPO_ROOT, 'scripts', 'lib'))})
import numpy as np
from steer_probe import mean_difference_direction

H = 16
slow_mean = np.array([2.0] * H, dtype=np.float32)
fast_mean = np.array([1.0] * H, dtype=np.float32)

# normalize=True: unit-norm float32 along slow-fast direction
v, norm = mean_difference_direction(slow_mean, fast_mean, normalize=True)
assert v.dtype == np.float32, f"dtype: expected float32, got {v.dtype}"
assert v.shape == (H,), f"shape: expected ({H},), got {v.shape}"
assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-5, f"not unit norm: {np.linalg.norm(v)}"
# slow - fast = [1]*H; normalized v must point in the same direction
assert float(np.dot(v, np.ones(H, dtype=np.float32))) > 0.0, "direction sign wrong (expected slow-fast)"

# normalize=False: raw diff + its norm
v_raw, norm_raw = mean_difference_direction(slow_mean, fast_mean, normalize=False)
assert v_raw.dtype == np.float32, f"raw dtype: expected float32, got {v_raw.dtype}"
expected_diff = (slow_mean - fast_mean).astype(np.float32)
assert np.allclose(v_raw, expected_diff, atol=1e-6), f"raw diff mismatch: {v_raw}"
assert abs(float(norm_raw) - float(np.linalg.norm(expected_diff))) < 1e-5, \
    f"raw norm mismatch: {norm_raw} vs {np.linalg.norm(expected_diff)}"

# Zero diff raises
same = np.ones(H, dtype=np.float32)
try:
    mean_difference_direction(same, same, normalize=True)
    assert False, "Expected error for zero diff"
except (ValueError, ZeroDivisionError):
    pass

# Dim mismatch raises
try:
    mean_difference_direction(np.ones(8, dtype=np.float32), np.ones(16, dtype=np.float32))
    assert False, "Expected error for dim mismatch"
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
    `T2 expected stdout 'OK'; got: ${r.stdout.slice(0, 200)}; stderr: ${r.stderr.slice(0, 400)}`
  );
  assert.equal(r.status, 0, `T2 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);
});

// ---------------------------------------------------------------------------
// T3 - save_direction / load_direction round-trip in a mkdtempSync dir.
//      Verifies: <base>.npz has {v, mean_slow, mean_fast, n_slow, n_fast};
//      <base>.meta.json has provenance keys {model, capture_site, pairs_sha256,
//      n_slow, n_fast, hidden_size, created}; tampered hidden_size raises;
//      missing sidecar raises.
// ---------------------------------------------------------------------------
test('T3: save_direction/load_direction round-trip, tamper, missing sidecar', { skip: !HAS_NUMPY }, () => {
  const tmpDir = mkdtempSync(join(tmpdir(), 'c9-t3-'));
  const basePath = join(tmpDir, 'probe');

  const prog = `
import sys, json, os, copy
sys.path.insert(0, ${JSON.stringify(join(REPO_ROOT, 'scripts', 'lib'))})
import numpy as np
from steer_probe import save_direction, load_direction

base = ${JSON.stringify(basePath)}
H = 32

rng = np.random.default_rng(42)
v         = rng.standard_normal(H).astype(np.float32)
v        /= np.linalg.norm(v)
mean_slow = rng.standard_normal(H).astype(np.float32)
mean_fast = rng.standard_normal(H).astype(np.float32)
n_slow, n_fast = 40, 45

provenance = {
    "model": "voxcpm2-narrator",
    "capture_site": "lm_hidden",
    "pairs_sha256": "deadbeef01",
}

save_direction(base, v, mean_slow, mean_fast, n_slow, n_fast, provenance)

npz_path  = base + ".npz"
meta_path = base + ".meta.json"

# Both files must exist
assert os.path.exists(npz_path),  f"npz missing: {npz_path}"
assert os.path.exists(meta_path), f"meta.json missing: {meta_path}"

# .npz must contain the five required arrays
data = np.load(npz_path)
for key in ("v", "mean_slow", "mean_fast", "n_slow", "n_fast"):
    assert key in data, f"missing key in npz: {key}"

# .meta.json must have all seven provenance keys
with open(meta_path) as f:
    meta = json.load(f)
for key in ("model", "capture_site", "pairs_sha256", "n_slow", "n_fast", "hidden_size", "created"):
    assert key in meta, f"missing key in meta.json: {key}"
assert meta["hidden_size"] == H,       f"hidden_size: expected {H}, got {meta['hidden_size']}"
assert meta["n_slow"]      == n_slow,  f"n_slow mismatch"
assert meta["n_fast"]      == n_fast,  f"n_fast mismatch"

# Round-trip load
result = load_direction(base)
assert np.allclose(result["v"],         v,         atol=1e-6), "v round-trip mismatch"
assert np.allclose(result["mean_slow"], mean_slow, atol=1e-6), "mean_slow round-trip mismatch"
assert np.allclose(result["mean_fast"], mean_fast, atol=1e-6), "mean_fast round-trip mismatch"
assert result["n_slow"] == n_slow, "n_slow round-trip mismatch"
assert result["n_fast"] == n_fast, "n_fast round-trip mismatch"

# Tampered hidden_size raises on load
meta_bad = copy.deepcopy(meta)
meta_bad["hidden_size"] = H + 1
with open(meta_path, "w") as f:
    json.dump(meta_bad, f)
try:
    load_direction(base)
    assert False, "Expected error for tampered hidden_size"
except (ValueError, AssertionError):
    pass

# Restore meta, then remove it -> missing sidecar raises
with open(meta_path, "w") as f:
    json.dump(meta, f)
os.remove(meta_path)
try:
    load_direction(base)
    assert False, "Expected error for missing sidecar"
except (FileNotFoundError, OSError, ValueError):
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
    `T3 expected stdout 'OK'; got: ${r.stdout.slice(0, 200)}; stderr: ${r.stderr.slice(0, 400)}`
  );
  assert.equal(r.status, 0, `T3 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);
});

// ---------------------------------------------------------------------------
// T4 - AST check via python3: no module-level 'import torch' in steer_probe.py.
//      numpy is allowed; torch must never appear at module level.
// ---------------------------------------------------------------------------
test('T4: steer_probe.py has no module-level import torch (numpy allowed, torch never)', () => {
  const prog = `
import ast, sys

with open(${JSON.stringify(STEER_PROBE_PY)}) as f:
    src = f.read()

tree = ast.parse(src)

# Walk only the top-level statements (not inside functions or classes)
for node in tree.body:
    if isinstance(node, ast.Import):
        for alias in node.names:
            assert alias.name != 'torch' and not alias.name.startswith('torch.'), \
                f"module-level torch import found: import {alias.name}"
    elif isinstance(node, ast.ImportFrom):
        mod = node.module or ""
        assert mod != 'torch' and not mod.startswith('torch.'), \
            f"module-level torch import found: from {mod} import ..."

print('OK')
`;

  const r = spawnSync('python3', ['-c', prog], {
    encoding: 'utf8',
    timeout: 15_000,
    cwd: REPO_ROOT,
  });
  assert.ok(
    r.stdout.trim() === 'OK',
    `T4 expected stdout 'OK'; got: ${r.stdout.slice(0, 200)}; stderr: ${r.stderr.slice(0, 400)}`
  );
  assert.equal(r.status, 0, `T4 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);
});
