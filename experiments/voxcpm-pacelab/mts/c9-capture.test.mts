/**
 * TDD RED step - candidate c9, angle c9-a2-capture-driver.
 *
 * Tests: scripts/lib/steer-capture.py (T1-T4).
 * All tests MUST FAIL against the current tree (steer-capture.py absent).
 *
 * Run: npx tsc && node --test scripts/c9-capture.test.mjs
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { tmpdir } from 'node:os';

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = join(__dirname, '..');
const STEER_CAPTURE_PY = join(REPO_ROOT, 'scripts', 'lib', 'steer-capture.py');
const VENV_PYTHON = '/srv/src/voxcpm/.venv/bin/python';

// ---------------------------------------------------------------------------
// T1 - --print-plan on STOCK python3 (proves heavy imports are deferred)
//
// Creates a tmp pairs.jsonl (train.jsonl-shaped: {audio, text, duration}),
// runs steer-capture.py with --print-plan, and validates the returned JSON.
// ---------------------------------------------------------------------------
test('T1: --print-plan exits 0, returns valid JSON plan with required keys (stock python3)', () => {
  const tmpDir = mkdtempSync(join(tmpdir(), 'c9-t1-'));
  const pairsPath = join(tmpDir, 'pairs.jsonl');
  const rows = [
    { audio: '/tmp/fake-slow1.wav', text: 'One two three.', duration: 4.0 },
    { audio: '/tmp/fake-slow2.wav', text: 'Four five six.', duration: 3.5 },
    { audio: '/tmp/fake-slow3.wav', text: 'Seven eight nine.', duration: 5.0 },
  ];
  writeFileSync(pairsPath, rows.map((r) => JSON.stringify(r)).join('\n'));
  const outBase = join(tmpDir, 'probe');

  const r = spawnSync(
    'python3',
    [
      STEER_CAPTURE_PY,
      '--model', '/tmp/fake',
      '--pairs', pairsPath,
      '--out', outBase,
      '--limit', '2',
      '--print-plan',
    ],
    { encoding: 'utf8', timeout: 30_000, cwd: REPO_ROOT },
  );

  assert.equal(
    r.status,
    0,
    `T1 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`,
  );

  let plan: Record<string, unknown>;
  try {
    plan = JSON.parse(r.stdout.trim()) as Record<string, unknown>;
  } catch {
    assert.fail(
      `T1 stdout is not valid JSON; stdout: ${r.stdout.slice(0, 400)}`,
    );
  }

  // Required top-level keys
  for (const key of [
    'model', 'mode', 'capture_site', 'slow', 'fast', 'fast_flags', 'out', 'limit',
  ]) {
    assert.ok(key in plan, `T1 plan missing key: ${key}`);
  }

  // capture_site must be the canonical FSQ output hook name
  assert.equal(
    plan['capture_site'],
    'fsq_layer.output',
    `T1 capture_site expected "fsq_layer.output", got ${JSON.stringify(plan['capture_site'])}`,
  );

  // slow: array of {audio, text}, truncated to limit
  const slow = plan['slow'] as Array<Record<string, unknown>>;
  assert.ok(Array.isArray(slow), 'T1 slow must be an array');
  assert.ok(
    slow.length <= 2,
    `T1 slow must be truncated to limit=2; got ${slow.length}`,
  );
  for (const item of slow) {
    assert.ok('audio' in item, `T1 slow item missing "audio": ${JSON.stringify(item)}`);
    assert.ok('text' in item, `T1 slow item missing "text": ${JSON.stringify(item)}`);
  }

  // fast: array of {text} only (audio not needed - will be generated), truncated to limit
  const fast = plan['fast'] as Array<Record<string, unknown>>;
  assert.ok(Array.isArray(fast), 'T1 fast must be an array');
  assert.ok(
    fast.length <= 2,
    `T1 fast must be truncated to limit=2; got ${fast.length}`,
  );
  for (const item of fast) {
    assert.ok('text' in item, `T1 fast item missing "text": ${JSON.stringify(item)}`);
  }

  // out: {npz, meta} paths
  const out = plan['out'] as Record<string, unknown>;
  assert.ok(typeof out === 'object' && out !== null, 'T1 out must be an object');
  assert.ok('npz' in out, 'T1 out missing "npz"');
  assert.ok('meta' in out, 'T1 out missing "meta"');

  // limit echoed back as an integer
  assert.equal(plan['limit'], 2, `T1 limit expected 2, got ${plan['limit']}`);
});

// ---------------------------------------------------------------------------
// T2 - Validation errors BEFORE heavy imports (stock python3, no GPU)
//
// Each sub-test asserts a specific script-level error message in stderr,
// which differentiates "script loaded + validated" from "can't open file".
// ---------------------------------------------------------------------------

test('T2.1: missing --pairs file -> nonzero exit, error references pairs path', () => {
  const tmpDir = mkdtempSync(join(tmpdir(), 'c9-t2a-'));
  const missingPairs = join(tmpDir, 'does-not-exist.jsonl');

  const r = spawnSync(
    'python3',
    [
      STEER_CAPTURE_PY,
      '--model', '/tmp/fake',
      '--pairs', missingPairs,
      '--out', join(tmpDir, 'probe'),
      '--limit', '2',
    ],
    { encoding: 'utf8', timeout: 15_000, cwd: REPO_ROOT },
  );

  assert.notEqual(r.status, 0, 'T2.1 expected nonzero exit for missing --pairs file');
  // stderr must name the missing file - proves the script ran, not "can't open steer-capture.py"
  assert.ok(
    (r.stdout + r.stderr).includes(missingPairs),
    `T2.1 expected error naming the pairs path "${missingPairs}"; combined: ${(r.stdout + r.stderr).slice(0, 400)}`,
  );
});

test('T2.2: neither --model nor --lora -> argparse error', () => {
  const tmpDir = mkdtempSync(join(tmpdir(), 'c9-t2b-'));
  const pairsPath = join(tmpDir, 'pairs.jsonl');
  writeFileSync(pairsPath, JSON.stringify({ audio: '/a.wav', text: 'hi', duration: 1.0 }) + '\n');

  const r = spawnSync(
    'python3',
    [
      STEER_CAPTURE_PY,
      // Deliberately omit --model and --lora
      '--pairs', pairsPath,
      '--out', join(tmpDir, 'probe'),
      '--limit', '2',
    ],
    { encoding: 'utf8', timeout: 15_000, cwd: REPO_ROOT },
  );

  assert.notEqual(r.status, 0, 'T2.2 expected nonzero exit for missing --model/--lora');
  const combined = r.stdout + r.stderr;
  assert.ok(
    combined.includes('--model') || combined.includes('--lora') || combined.includes('required'),
    `T2.2 expected argparse error mentioning --model or --lora; combined: ${combined.slice(0, 400)}`,
  );
});

test('T2.3: --limit 0 -> validation error', () => {
  const tmpDir = mkdtempSync(join(tmpdir(), 'c9-t2c-'));
  const pairsPath = join(tmpDir, 'pairs.jsonl');
  writeFileSync(pairsPath, JSON.stringify({ audio: '/a.wav', text: 'hi', duration: 1.0 }) + '\n');

  const r = spawnSync(
    'python3',
    [
      STEER_CAPTURE_PY,
      '--model', '/tmp/fake',
      '--pairs', pairsPath,
      '--out', join(tmpDir, 'probe'),
      '--limit', '0',
    ],
    { encoding: 'utf8', timeout: 15_000, cwd: REPO_ROOT },
  );

  assert.notEqual(r.status, 0, 'T2.3 expected nonzero exit for --limit 0');
  const combined = r.stdout + r.stderr;
  assert.ok(
    combined.includes('limit') || combined.includes('--limit'),
    `T2.3 expected error mentioning limit; combined: ${combined.slice(0, 400)}`,
  );
});

// ---------------------------------------------------------------------------
// T3 - AST assertions (stock python3, no GPU)
//
// 1. torch, voxcpm, soundfile are only imported INSIDE functions (heavy
//    imports deferred so stock python3 can run --print-plan and validation).
// 2. Defines make_capture_hook and run_capture at module level.
// 3. make_capture_hook source has dim()==2 (fast-frame) AND 3-D branch
//    guarded by audio_positions.
// ---------------------------------------------------------------------------
test('T3: AST - heavy imports inside functions; defines make_capture_hook/run_capture; dim dispatch correct', () => {
  const prog = `
import ast, sys

with open(${JSON.stringify(STEER_CAPTURE_PY)}) as f:
    src = f.read()

tree = ast.parse(src)

# 1. No module-level torch/voxcpm/soundfile imports
FORBIDDEN_ROOTS = {'torch', 'voxcpm', 'soundfile'}
for node in tree.body:
    if isinstance(node, ast.Import):
        for alias in node.names:
            root = alias.name.split('.')[0]
            assert root not in FORBIDDEN_ROOTS, (
                f"Module-level 'import {alias.name}' forbidden; must be inside a function"
            )
    elif isinstance(node, ast.ImportFrom):
        mod = (node.module or '').split('.')[0]
        assert mod not in FORBIDDEN_ROOTS, (
            f"Module-level 'from {node.module} import ...' forbidden; must be inside a function"
        )

# 2. make_capture_hook and run_capture defined at module level
top_funcs = {
    n.name
    for n in tree.body
    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
}
assert 'make_capture_hook' in top_funcs, (
    f"make_capture_hook not defined at module level; found: {sorted(top_funcs)}"
)
assert 'run_capture' in top_funcs, (
    f"run_capture not defined at module level; found: {sorted(top_funcs)}"
)

# 3. make_capture_hook source has dim()==2 dispatch and audio_positions guard
hook_node = next(
    n for n in tree.body
    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    and n.name == 'make_capture_hook'
)
hook_src = ast.get_source_segment(src, hook_node) or ''

has_dim2 = (
    'dim() == 2' in hook_src
    or 'dim()==2' in hook_src
    or '.dim() == 2' in hook_src
)
assert has_dim2, (
    f"make_capture_hook must have dim()==2 fast-frame dispatch;\\n{hook_src[:600]}"
)

assert 'audio_positions' in hook_src, (
    f"make_capture_hook must reference audio_positions for 3-D branch;\\n{hook_src[:600]}"
)

print('OK')
`;

  const r = spawnSync('python3', ['-c', prog], {
    encoding: 'utf8',
    timeout: 15_000,
    cwd: REPO_ROOT,
  });
  assert.ok(
    r.stdout.trim() === 'OK',
    `T3 expected stdout 'OK'; got: ${r.stdout.slice(0, 300)}; stderr: ${r.stderr.slice(0, 400)}`,
  );
  assert.equal(r.status, 0, `T3 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);
});

// ---------------------------------------------------------------------------
// T4 - Venv-guarded: synthetic torch stub + make_capture_hook dispatch
//
// Skip unless /srv/src/voxcpm/.venv/bin/python is present.
//
// Uses a minimal torch stub (no GPU, no model load) to:
//   T4a: push [1,H] 2-D tensor -> fast accumulator receives exactly 1 frame,
//        slow accumulator receives 0 frames.
//   T4b: push [1,T,H] 3-D tensor with audio_positions=[1,3] -> slow
//        accumulator receives exactly 2 frames at those positions; values
//        are verified against the input.
// ---------------------------------------------------------------------------
const HAS_VENV = existsSync(VENV_PYTHON);

test(
  'T4: make_capture_hook dispatches [1,H] -> fast, [1,T,H]+audio_positions -> slow (venv-guarded)',
  { skip: !HAS_VENV },
  () => {
    const prog = `
import sys, types, importlib.util
import numpy as np

# -----------------------------------------------------------------------
# Minimal torch stub - Tensor backed by numpy, no GPU, no model load
# -----------------------------------------------------------------------
torch_mod = types.ModuleType('torch')

class FakeTensor:
    def __init__(self, arr):
        self._arr = np.asarray(arr, dtype=np.float32)

    def dim(self):
        return self._arr.ndim

    @property
    def shape(self):
        return self._arr.shape

    def __getitem__(self, idx):
        return FakeTensor(self._arr[idx])

    def detach(self):
        return self

    def cpu(self):
        return self

    def float(self):
        return self

    def numpy(self):
        return self._arr

    def clone(self):
        return FakeTensor(self._arr.copy())

torch_mod.Tensor = FakeTensor
torch_mod.no_grad = lambda: __import__('contextlib').nullcontext()

# Stub submodules that might be imported inside functions
for sub in ['torch.nn', 'torch.nn.functional', 'torch.cuda']:
    sys.modules[sub] = types.ModuleType(sub)
sys.modules['torch'] = torch_mod

# Stub voxcpm and soundfile so function-level imports don't fail on load
sys.modules['voxcpm'] = types.ModuleType('voxcpm')
for sub in ['voxcpm.model', 'voxcpm.model.voxcpm2']:
    sys.modules[sub] = types.ModuleType(sub)
sys.modules['soundfile'] = types.ModuleType('soundfile')

# -----------------------------------------------------------------------
# Load steer-capture.py via importlib (handles the dash in the filename)
# -----------------------------------------------------------------------
spec = importlib.util.spec_from_file_location(
    'steer_capture',
    ${JSON.stringify(STEER_CAPTURE_PY)},
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)   # must not import torch/voxcpm at module level

make_capture_hook = mod.make_capture_hook

H = 16

# -----------------------------------------------------------------------
# T4a: 2-D [1, H] tensor -> fast accumulator +1 frame, slow 0
# -----------------------------------------------------------------------
audio_positions_a = [0, 2]
hook_fn_a, fast_acc_a, slow_acc_a = make_capture_hook(audio_positions=audio_positions_a)

tensor_2d = FakeTensor(np.ones((1, H), dtype=np.float32))
hook_fn_a(None, None, tensor_2d)

assert fast_acc_a.count == 1, (
    f"T4a: fast_acc.count expected 1, got {fast_acc_a.count}"
)
assert slow_acc_a.count == 0, (
    f"T4a: slow_acc.count expected 0, got {slow_acc_a.count}"
)

# -----------------------------------------------------------------------
# T4b: 3-D [1, T, H] tensor with audio_positions=[1, 3]
#      -> slow accumulator receives exactly 2 frames (positions 1 and 3)
#      -> frame values match the input rows
# -----------------------------------------------------------------------
T = 5
audio_positions_b = [1, 3]
hook_fn_b, fast_acc_b, slow_acc_b = make_capture_hook(audio_positions=audio_positions_b)

arr_3d = np.zeros((1, T, H), dtype=np.float32)
arr_3d[0, 1, :] = 2.0   # audio position 1
arr_3d[0, 3, :] = 4.0   # audio position 3
tensor_3d = FakeTensor(arr_3d)

hook_fn_b(None, None, tensor_3d)

assert slow_acc_b.count == 2, (
    f"T4b: slow_acc.count expected 2, got {slow_acc_b.count}"
)
assert fast_acc_b.count == 0, (
    f"T4b: fast_acc.count expected 0 for 3-D input, got {fast_acc_b.count}"
)

# Verify the captured frames are the audio-position rows, not any others
mean_b = slow_acc_b.mean()
expected_mean = np.full(H, (2.0 + 4.0) / 2, dtype=np.float32)
assert np.allclose(mean_b, expected_mean, atol=1e-5), (
    f"T4b: mean value expected {expected_mean[0]:.3f}, got {mean_b[0]:.3f}"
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
      `T4 expected stdout 'OK'; got: ${r.stdout.slice(0, 300)}; stderr: ${r.stderr.slice(0, 400)}`,
    );
    assert.equal(r.status, 0, `T4 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);
  },
);
