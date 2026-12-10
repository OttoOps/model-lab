/**
 * TDD RED step - candidate c9, angle c9-a3-c9a-injection.
 *
 * Tests:
 *   T1 - AST: scripts/lib/steer_inject.py no module-level torch; exposes
 *        load_and_validate, make_offset_hook, attach at module level.
 *   T2 - stock python3 driver validation: --steer-alpha/--steer-vector errors
 *        BEFORE heavy imports (torch absent proves ordering).
 *   T3 - stock python3 --print-config: JSON shape and steer-flag reflection.
 *   T4 - venv-guarded: make_offset_hook math (2-D shift, 3-D prefill guard, renorm).
 *   T5 - node unit: steerArgs() from scripts/lib/steer-args.mts, tested via
 *        subprocess (avoids static-import breaking tsc project-wide in RED).
 *   T6 - node source-text: generate-tts.mts steer wiring + tsc --noEmit.
 *
 * Run: npx tsc && node --test scripts/c9-inject.test.mjs
 * RED: T1-T5 fail because steer_inject.py / steer-args.mjs are absent and
 *      voxcpm-batch.py / generate-tts.mts lack steer flags; T6.6 (tsc) may
 *      pass (no broken imports introduced here - c7 tests stay green).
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
const STEER_INJECT_PY = join(REPO_ROOT, 'scripts', 'lib', 'steer_inject.py');
const STEER_ARGS_MTS = join(REPO_ROOT, 'scripts', 'lib', 'steer-args.mts');
const STEER_ARGS_MJS = join(REPO_ROOT, 'scripts', 'lib', 'steer-args.mjs');
const VOXCPM_BATCH_PY = join(REPO_ROOT, 'scripts', 'lib', 'voxcpm-batch.py');
const GENERATE_TTS = join(REPO_ROOT, 'scripts', 'generate-tts.mts');
const VENV_PYTHON = '/srv/src/voxcpm/.venv/bin/python';
const HAS_VENV = existsSync(VENV_PYTHON);

// Probe for a python with numpy (for T3.2 npz/meta creation).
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

// ---------------------------------------------------------------------------
// T1 - AST: steer_inject.py has no module-level torch; exposes the three
//      public API functions at module level with correct signatures.
// ---------------------------------------------------------------------------
test('T1: steer_inject.py no module-level torch; exposes load_and_validate/make_offset_hook/attach', () => {
  const prog = `
import ast, sys

with open(${JSON.stringify(STEER_INJECT_PY)}) as f:
    src = f.read()

tree = ast.parse(src)

# 1. No module-level torch imports
FORBIDDEN = {'torch'}
for node in tree.body:
    if isinstance(node, ast.Import):
        for alias in node.names:
            root = alias.name.split('.')[0]
            assert root not in FORBIDDEN, (
                f"Module-level 'import {alias.name}' forbidden; must be inside a function"
            )
    elif isinstance(node, ast.ImportFrom):
        mod = (node.module or '').split('.')[0]
        assert mod not in FORBIDDEN, (
            f"Module-level 'from {node.module} import ...' forbidden"
        )

# 2. load_and_validate, make_offset_hook, attach defined at module level
top_funcs = {
    n.name
    for n in tree.body
    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
}
for fn in ('load_and_validate', 'make_offset_hook', 'attach'):
    assert fn in top_funcs, (
        f"'{fn}' not defined at module level; found: {sorted(top_funcs)}"
    )

# 3. load_and_validate has path_base + hidden_size params
lv = next(n for n in tree.body
          if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
          and n.name == 'load_and_validate')
lv_args = [a.arg for a in lv.args.args]
for a in ('path_base', 'hidden_size'):
    assert a in lv_args, f"load_and_validate missing arg '{a}'; got {lv_args}"

# 4. make_offset_hook has v, alpha, renorm, steer_prefill params
mo = next(n for n in tree.body
          if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
          and n.name == 'make_offset_hook')
mo_args = [a.arg for a in mo.args.args]
for a in ('v', 'alpha', 'renorm', 'steer_prefill'):
    assert a in mo_args, f"make_offset_hook missing arg '{a}'; got {mo_args}"

print('OK')
`;

  const r = spawnSync('python3', ['-c', prog], {
    encoding: 'utf8',
    timeout: 15_000,
    cwd: REPO_ROOT,
  });
  assert.ok(
    r.stdout.trim() === 'OK',
    `T1 expected stdout 'OK'; got: ${r.stdout.slice(0, 300)}; stderr: ${r.stderr.slice(0, 400)}`,
  );
  assert.equal(r.status, 0, `T1 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);
});

// ---------------------------------------------------------------------------
// T2 - Driver validation BEFORE heavy imports (stock python3, no torch).
//
// T2.1: --steer-alpha without --steer-vector -> error names the dependency
//        (not just "unrecognized arguments", which proves validation runs).
// T2.2: nonexistent --steer-vector path -> file-not-found error
//        (not "unrecognized arguments" - proves the flag is registered).
// T2.3: --steer-vector with --ref mode -> error names the incompatibility.
// ---------------------------------------------------------------------------
test('T2.1: --steer-alpha without --steer-vector -> error mentioning the dependency', () => {
  const tmpDir = mkdtempSync(join(tmpdir(), 'c9-t2a-'));
  const manifestPath = join(tmpDir, 'm.json');
  writeFileSync(manifestPath, JSON.stringify([]));

  const r = spawnSync(
    'python3',
    [VOXCPM_BATCH_PY,
     '--model', '/tmp/x',
     '--manifest', manifestPath,
     '--steer-alpha', '1.0'],
    { encoding: 'utf8', timeout: 15_000, cwd: REPO_ROOT },
  );

  assert.notEqual(r.status, 0, 'T2.1 expected nonzero exit for --steer-alpha without --steer-vector');
  const combined = r.stdout + r.stderr;
  assert.ok(
    combined.includes('--steer-alpha requires --steer-vector')
    || combined.includes('steer-alpha requires --steer-vector')
    || (combined.includes('steer-alpha') && combined.includes('requires')),
    `T2.1 expected error mentioning '--steer-alpha requires --steer-vector'; combined: ${combined.slice(0, 400)}`,
  );
});

test('T2.2: nonexistent --steer-vector path -> file-not-found error (not unrecognized-argument)', () => {
  const tmpDir = mkdtempSync(join(tmpdir(), 'c9-t2b-'));
  const manifestPath = join(tmpDir, 'm.json');
  writeFileSync(manifestPath, JSON.stringify([]));
  const missingVec = join(tmpDir, 'no-such-probe');

  const r = spawnSync(
    'python3',
    [VOXCPM_BATCH_PY,
     '--model', '/tmp/x',
     '--manifest', manifestPath,
     '--steer-vector', missingVec,
     '--steer-alpha', '1.0'],
    { encoding: 'utf8', timeout: 15_000, cwd: REPO_ROOT },
  );

  assert.notEqual(r.status, 0, 'T2.2 expected nonzero exit for nonexistent --steer-vector path');
  const combined = r.stdout + r.stderr;
  // The error must be about the missing file, not "unrecognized arguments" - that would
  // only appear if --steer-vector is not a registered flag (i.e. the RED state).
  assert.ok(
    combined.includes('not found')
    || combined.includes('does not exist')
    || combined.includes('FileNotFoundError')
    || combined.includes('.npz')
    || combined.includes('.meta.json'),
    `T2.2 expected file-not-found error (not "unrecognized arguments"); combined: ${combined.slice(0, 400)}`,
  );
});

test('T2.3: --steer-vector with --ref mode -> error naming the incompatibility', () => {
  const tmpDir = mkdtempSync(join(tmpdir(), 'c9-t2c-'));
  const manifestPath = join(tmpDir, 'm.json');
  writeFileSync(manifestPath, JSON.stringify([]));
  // Stub probe base - validation should error before loading it.
  const fakeVec = join(tmpDir, 'probe');
  writeFileSync(fakeVec + '.npz', Buffer.from(''));
  writeFileSync(fakeVec + '.meta.json', '{}');

  const r = spawnSync(
    'python3',
    [VOXCPM_BATCH_PY,
     '--ref', '/tmp/ref.wav',
     '--ref-text', '/tmp/ref.txt',
     '--manifest', manifestPath,
     '--steer-vector', fakeVec,
     '--steer-alpha', '1.0'],
    { encoding: 'utf8', timeout: 15_000, cwd: REPO_ROOT },
  );

  assert.notEqual(r.status, 0, 'T2.3 expected nonzero exit when --steer-vector used with --ref mode');
  const combined = r.stdout + r.stderr;
  // Must mention steer AND the ref/clone incompatibility - "unrecognized arguments" alone is
  // not enough (that only happens before the flag is registered).
  assert.ok(
    combined.includes('steer') && (
      combined.includes('not supported')
      || combined.includes('ref mode')
      || combined.includes('ref/clone')
      || combined.includes('clone mode')
      || combined.includes('--model or --lora')
      || combined.includes('model or lora')
    ),
    `T2.3 expected specific error about steer+ref incompatibility (not just "unrecognized"); combined: ${combined.slice(0, 400)}`,
  );
});

// ---------------------------------------------------------------------------
// T3 - --print-config on stock python3 (no torch, no GPU).
//
// T3.1: minimal invocation -> exit 0, JSON with required keys, steer defaults.
// T3.2: with --steer-vector <real npz+meta> --steer-alpha -1.5 --steer-renorm
//        -> JSON steer object reflects the flags.
// ---------------------------------------------------------------------------
test('T3.1: --print-config exits 0; JSON has {mode,gen,steer:{vector,alpha,renorm,prefill},lora_scales,takes}', () => {
  const tmpDir = mkdtempSync(join(tmpdir(), 'c9-t3a-'));
  const manifestPath = join(tmpDir, 'm.json');
  writeFileSync(manifestPath, JSON.stringify([]));

  const r = spawnSync(
    'python3',
    [VOXCPM_BATCH_PY,
     '--model', '/tmp/x',
     '--manifest', manifestPath,
     '--print-config'],
    { encoding: 'utf8', timeout: 15_000, cwd: REPO_ROOT },
  );

  assert.equal(
    r.status,
    0,
    `T3.1 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`,
  );

  let cfg: Record<string, unknown>;
  try {
    cfg = JSON.parse(r.stdout.trim()) as Record<string, unknown>;
  } catch {
    assert.fail(`T3.1 stdout not valid JSON; stdout: ${r.stdout.slice(0, 400)}`);
  }

  for (const key of ['mode', 'gen', 'steer', 'lora_scales', 'takes']) {
    assert.ok(key in cfg, `T3.1 JSON missing top-level key "${key}"`);
  }

  const steer = cfg['steer'] as Record<string, unknown>;
  assert.ok(typeof steer === 'object' && steer !== null, 'T3.1 steer must be an object');
  for (const k of ['vector', 'alpha', 'renorm', 'prefill']) {
    assert.ok(k in steer, `T3.1 steer missing key "${k}"`);
  }
  assert.equal(steer['vector'], null, `T3.1 steer.vector expected null, got ${JSON.stringify(steer['vector'])}`);
  assert.equal(steer['alpha'], 0.0, `T3.1 steer.alpha expected 0.0, got ${steer['alpha']}`);
  assert.equal(steer['renorm'], false, `T3.1 steer.renorm expected false, got ${steer['renorm']}`);
  assert.equal(steer['prefill'], false, `T3.1 steer.prefill expected false, got ${steer['prefill']}`);
});

test(
  'T3.2: --print-config with --steer-vector --steer-alpha -1.5 --steer-renorm -> JSON reflects them',
  { skip: !HAS_NUMPY },
  () => {
    const tmpDir = mkdtempSync(join(tmpdir(), 'c9-t3b-'));
    const manifestPath = join(tmpDir, 'm.json');
    writeFileSync(manifestPath, JSON.stringify([]));
    const probeBase = join(tmpDir, 'probe');

    // Create a real npz+meta via steer_probe.save_direction (already implemented).
    const createProg = `
import sys
sys.path.insert(0, ${JSON.stringify(join(REPO_ROOT, 'scripts', 'lib'))})
import numpy as np
from steer_probe import save_direction
rng = np.random.default_rng(7)
H = 32
v = rng.standard_normal(H).astype(np.float32)
v /= np.linalg.norm(v)
mean_slow = rng.standard_normal(H).astype(np.float32)
mean_fast = rng.standard_normal(H).astype(np.float32)
save_direction(${JSON.stringify(probeBase)}, v, mean_slow, mean_fast, 20, 20,
               {"model": "test", "capture_site": "lm_hidden", "pairs_sha256": "abc"})
print('OK')
`;
    const cr = spawnSync(NUMPY_PYTHON as string, ['-c', createProg], {
      encoding: 'utf8',
      timeout: 15_000,
      cwd: REPO_ROOT,
    });
    assert.equal(
      cr.status,
      0,
      `T3.2 setup: steer_probe.save_direction failed; stderr: ${cr.stderr.slice(0, 300)}`,
    );

    const r = spawnSync(
      'python3',
      [VOXCPM_BATCH_PY,
       '--model', '/tmp/x',
       '--manifest', manifestPath,
       '--steer-vector', probeBase,
       '--steer-alpha', '-1.5',
       '--steer-renorm',
       '--print-config'],
      { encoding: 'utf8', timeout: 15_000, cwd: REPO_ROOT },
    );

    assert.equal(
      r.status,
      0,
      `T3.2 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`,
    );

    let cfg: Record<string, unknown>;
    try {
      cfg = JSON.parse(r.stdout.trim()) as Record<string, unknown>;
    } catch {
      assert.fail(`T3.2 stdout not valid JSON; stdout: ${r.stdout.slice(0, 400)}`);
    }

    const steer = cfg['steer'] as Record<string, unknown>;
    assert.ok(typeof steer === 'object' && steer !== null, 'T3.2 steer must be an object');
    assert.ok(
      typeof steer['vector'] === 'string' && (steer['vector'] as string).length > 0,
      `T3.2 steer.vector expected non-empty string, got ${JSON.stringify(steer['vector'])}`,
    );
    assert.equal(
      steer['alpha'],
      -1.5,
      `T3.2 steer.alpha expected -1.5, got ${steer['alpha']}`,
    );
    assert.equal(
      steer['renorm'],
      true,
      `T3.2 steer.renorm expected true, got ${steer['renorm']}`,
    );
    assert.equal(
      steer['prefill'],
      false,
      `T3.2 steer.prefill expected false (default), got ${steer['prefill']}`,
    );
  },
);

// ---------------------------------------------------------------------------
// T4 - Venv-guarded: make_offset_hook math (no GPU, torch stub).
//
// T4a: 2-D [1,H] output shifted by exactly alpha*v.
// T4b: 3-D [B,T,H] output UNTOUCHED when steer_prefill=False.
// T4c: renorm=True preserves per-row L2 norm after the offset.
// ---------------------------------------------------------------------------
test(
  'T4: make_offset_hook: 2-D shift by alpha*v; 3-D untouched with steer_prefill=False; renorm preserves norm',
  { skip: !HAS_VENV },
  () => {
    const prog = `
import sys, types, importlib.util
import numpy as np

# -------------------------------------------------------------------
# Minimal torch stub - tensor backed by numpy, no GPU, no model load
# -------------------------------------------------------------------
torch_mod = types.ModuleType('torch')

class FakeTensor:
    def __init__(self, arr):
        self._arr = np.asarray(arr, dtype=np.float32)

    def dim(self):
        return self._arr.ndim

    @property
    def shape(self):
        return self._arr.shape

    def __add__(self, other):
        if isinstance(other, FakeTensor):
            return FakeTensor(self._arr + other._arr)
        return FakeTensor(self._arr + np.asarray(other, dtype=np.float32))

    def __radd__(self, other):
        return self.__add__(other)

    def __mul__(self, scalar):
        return FakeTensor(self._arr * float(scalar))

    def __rmul__(self, scalar):
        return FakeTensor(self._arr * float(scalar))

    def __truediv__(self, other):
        if isinstance(other, FakeTensor):
            return FakeTensor(self._arr / other._arr)
        return FakeTensor(self._arr / float(other))

    def detach(self): return self
    def cpu(self): return self
    def float(self): return self
    def clone(self): return FakeTensor(self._arr.copy())

    def norm(self, dim=None, keepdim=False):
        norms = np.linalg.norm(self._arr, axis=dim, keepdims=keepdim)
        return FakeTensor(np.asarray(norms, dtype=np.float32))

    def unsqueeze(self, dim):
        return FakeTensor(np.expand_dims(self._arr, axis=dim))

    def expand_as(self, other):
        return FakeTensor(np.broadcast_to(self._arr, other._arr.shape).copy())

    def __getitem__(self, idx):
        return FakeTensor(self._arr[idx])

    def __setitem__(self, idx, val):
        self._arr[idx] = val._arr if isinstance(val, FakeTensor) else val

    def numpy(self): return self._arr

torch_mod.Tensor = FakeTensor

def ft_from_numpy(arr, dtype=None):
    return FakeTensor(np.asarray(arr, dtype=np.float32))

torch_mod.from_numpy = ft_from_numpy
torch_mod.no_grad = lambda: __import__('contextlib').nullcontext()

for sub in ('torch.nn', 'torch.nn.functional', 'torch.cuda'):
    sys.modules[sub] = types.ModuleType(sub)
sys.modules['torch'] = torch_mod

# Stub voxcpm and soundfile so function-level imports don't fail on load
sys.modules['voxcpm'] = types.ModuleType('voxcpm')
for sub in ('voxcpm.model', 'voxcpm.model.voxcpm2'):
    sys.modules[sub] = types.ModuleType(sub)
sys.modules['soundfile'] = types.ModuleType('soundfile')

# -------------------------------------------------------------------
# Load steer_inject.py via importlib
# -------------------------------------------------------------------
spec = importlib.util.spec_from_file_location(
    'steer_inject',
    ${JSON.stringify(STEER_INJECT_PY)},
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)  # must not import torch at module level

make_offset_hook = mod.make_offset_hook

H = 8
alpha = 2.0

# Unit basis e0
v_arr = np.zeros(H, dtype=np.float32)
v_arr[0] = 1.0
v = FakeTensor(v_arr)

# -------------------------------------------------------------------
# T4a: 2-D [1,H] output shifted by exactly alpha*v
# -------------------------------------------------------------------
hook_2d = make_offset_hook(v, alpha=alpha, renorm=False, steer_prefill=False)
inp_2d = FakeTensor(np.zeros((1, H), dtype=np.float32))
out_2d = FakeTensor(np.zeros((1, H), dtype=np.float32))

result_2d = hook_2d(None, inp_2d, out_2d)
# Hook may return modified tensor OR modify output in-place; accept either.
out_arr = result_2d._arr if result_2d is not None else out_2d._arr

expected = np.zeros((1, H), dtype=np.float32)
expected[0, 0] = alpha   # e0 shifted by 2.0
assert np.allclose(out_arr, expected, atol=1e-5), (
    f"T4a: 2-D output not shifted correctly; expected {expected}, got {out_arr}"
)

# -------------------------------------------------------------------
# T4b: 3-D [1,T,H] tensor UNTOUCHED when steer_prefill=False
# -------------------------------------------------------------------
T_len = 5
hook_no_prefill = make_offset_hook(v, alpha=alpha, renorm=False, steer_prefill=False)
inp_3d = FakeTensor(np.zeros((1, T_len, H), dtype=np.float32))
out_3d = FakeTensor(np.zeros((1, T_len, H), dtype=np.float32))

result_3d = hook_no_prefill(None, inp_3d, out_3d)
out_3d_arr = result_3d._arr if result_3d is not None else out_3d._arr

assert np.allclose(out_3d_arr, np.zeros((1, T_len, H), dtype=np.float32), atol=1e-5), (
    f"T4b: 3-D output must be untouched when steer_prefill=False; got {out_3d_arr}"
)

# -------------------------------------------------------------------
# T4c: renorm=True preserves per-row L2 norm after the offset
# -------------------------------------------------------------------
hook_renorm = make_offset_hook(v, alpha=alpha, renorm=True, steer_prefill=False)
# Non-trivial starting values so norms are non-zero and non-uniform
base_arr = np.ones((3, H), dtype=np.float32)
base_arr[1, :] *= 2.0
base_arr[2, :] *= 0.5
inp_r = FakeTensor(base_arr.copy())
out_r = FakeTensor(base_arr.copy())
orig_norms = np.linalg.norm(out_r._arr, axis=1)

result_r = hook_renorm(None, inp_r, out_r)
out_r_arr = result_r._arr if result_r is not None else out_r._arr
new_norms = np.linalg.norm(out_r_arr, axis=1)

assert np.allclose(new_norms, orig_norms, atol=1e-4), (
    f"T4c: renorm=True must preserve per-row L2 norm; "
    f"orig={orig_norms.tolist()}, new={new_norms.tolist()}"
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

// ---------------------------------------------------------------------------
// T5 - steerArgs() node unit tests via subprocess.
//
// Tested via a node subprocess that dynamically imports steer-args.mjs (the
// compiled output). In RED, steer-args.mjs does not exist so every sub-test
// fails. In GREEN, tsc has compiled steer-args.mts -> steer-args.mjs and the
// function behavior is verified. This avoids a static import that would break
// tsc project-wide (affecting other tests) during the RED phase.
// ---------------------------------------------------------------------------
function runSteerArgsSnippet(code: string): { status: number | null; stdout: string; stderr: string } {
  // Wrap code in an ESM script that imports steer-args.mjs.
  const script = `
import { steerArgs } from ${JSON.stringify(STEER_ARGS_MJS)};

(async () => {
  ${code}
})().catch(e => { console.error(e.message); process.exit(1); });
`;
  const tmp = join(tmpdir(), `c9-t5-${process.pid}-${Date.now()}.mjs`);
  writeFileSync(tmp, script);
  return spawnSync('node', [tmp], { encoding: 'utf8', timeout: 15_000, cwd: REPO_ROOT });
}

test('T5: steer-args.mts compiled output (steer-args.mjs) exists', () => {
  assert.ok(
    existsSync(STEER_ARGS_MJS),
    `steer-args.mjs not found at ${STEER_ARGS_MJS}; run: npx tsc`,
  );
});

test('T5.1: steerArgs({useRef:false}) returns []', () => {
  const r = runSteerArgsSnippet(`
    const result = steerArgs({ useRef: false });
    const json = JSON.stringify(result);
    if (json !== '[]') throw new Error('Expected [], got ' + json);
    console.log('OK');
  `);
  assert.ok(
    r.stdout.trim() === 'OK',
    `T5.1 expected OK; stderr: ${r.stderr.slice(0, 300)}`,
  );
});

test("T5.2: {vector:'/tmp/p',alpha:'1.0',useRef:false} -> ['--steer-vector','/tmp/p','--steer-alpha','1.0']", () => {
  const r = runSteerArgsSnippet(`
    const result = steerArgs({ vector: '/tmp/p', alpha: '1.0', useRef: false });
    const expected = ['--steer-vector', '/tmp/p', '--steer-alpha', '1.0'];
    if (JSON.stringify(result) !== JSON.stringify(expected))
      throw new Error('Expected ' + JSON.stringify(expected) + ', got ' + JSON.stringify(result));
    console.log('OK');
  `);
  assert.ok(
    r.stdout.trim() === 'OK',
    `T5.2 expected OK; stderr: ${r.stderr.slice(0, 300)}`,
  );
});

test('T5.3: alpha set without vector throws mentioning vector', () => {
  const r = runSteerArgsSnippet(`
    let threw = false;
    try { steerArgs({ alpha: '1.0', useRef: false }); }
    catch(e) {
      threw = true;
      if (!e.message.includes('vector') && !e.message.includes('--steer-vector'))
        throw new Error('Error must mention vector; got: ' + e.message);
    }
    if (!threw) throw new Error('Expected throw for alpha-without-vector');
    console.log('OK');
  `);
  assert.ok(
    r.stdout.trim() === 'OK',
    `T5.3 expected OK; stderr: ${r.stderr.slice(0, 300)}`,
  );
});

test('T5.4: non-finite alpha throws (NaN, Infinity, non-numeric)', () => {
  for (const badAlpha of ['NaN', 'inf', 'abc']) {
    const r = runSteerArgsSnippet(`
      let threw = false;
      try { steerArgs({ vector: '/tmp/p', alpha: ${JSON.stringify(badAlpha)}, useRef: false }); }
      catch(e) { threw = true; }
      if (!threw) throw new Error('Expected throw for alpha=' + ${JSON.stringify(badAlpha)});
      console.log('OK');
    `);
    assert.ok(
      r.stdout.trim() === 'OK',
      `T5.4 (alpha=${badAlpha}) expected OK; stderr: ${r.stderr.slice(0, 300)}`,
    );
  }
});

test('T5.5: useRef=true with steer args throws mentioning ref mode', () => {
  const r = runSteerArgsSnippet(`
    let threw = false;
    try { steerArgs({ vector: '/tmp/p', alpha: '1.0', useRef: true }); }
    catch(e) {
      threw = true;
      if (!e.message.includes('ref') && !e.message.includes('--ref'))
        throw new Error('Error must mention ref mode; got: ' + e.message);
    }
    if (!threw) throw new Error('Expected throw for useRef=true with steer args');
    console.log('OK');
  `);
  assert.ok(
    r.stdout.trim() === 'OK',
    `T5.5 expected OK; stderr: ${r.stderr.slice(0, 300)}`,
  );
});

test('T5.6: vector and alpha strings passed verbatim (no re-formatting)', () => {
  const r = runSteerArgsSnippet(`
    const result = steerArgs({ vector: '/path/to/my probe', alpha: '-0.75', useRef: false });
    const expected = ['--steer-vector', '/path/to/my probe', '--steer-alpha', '-0.75'];
    if (JSON.stringify(result) !== JSON.stringify(expected))
      throw new Error('Expected ' + JSON.stringify(expected) + ', got ' + JSON.stringify(result));
    console.log('OK');
  `);
  assert.ok(
    r.stdout.trim() === 'OK',
    `T5.6 expected OK; stderr: ${r.stderr.slice(0, 300)}`,
  );
});

// ---------------------------------------------------------------------------
// T6 - Source-text + typecheck: generate-tts.mts steer wiring.
// ---------------------------------------------------------------------------
test("T6.1: generate-tts.mts contains flagVal('steer-vector')", () => {
  const src = readFileSync(GENERATE_TTS, 'utf8');
  assert.ok(
    src.includes("flagVal('steer-vector')"),
    "generate-tts.mts must contain flagVal('steer-vector')",
  );
});

test("T6.2: generate-tts.mts contains flagVal('steer-alpha')", () => {
  const src = readFileSync(GENERATE_TTS, 'utf8');
  assert.ok(
    src.includes("flagVal('steer-alpha')"),
    "generate-tts.mts must contain flagVal('steer-alpha')",
  );
});

test('T6.3: generate-tts.mts imports from lib/steer-args', () => {
  const src = readFileSync(GENERATE_TTS, 'utf8');
  assert.ok(
    src.includes('steer-args'),
    "generate-tts.mts must import from './lib/steer-args' (or .mjs variant)",
  );
});

test('T6.4: generate-tts.mts calls steerArgs( in runVoxcpm ensure block', () => {
  const src = readFileSync(GENERATE_TTS, 'utf8');
  assert.ok(
    src.includes('steerArgs('),
    "generate-tts.mts must contain a steerArgs( call",
  );
  // steerArgs must be called inside the ensure function (heuristic: ensure: appears
  // before the first steerArgs( call).
  const ensureIdx = src.indexOf('ensure:');
  const steerCallIdx = src.indexOf('steerArgs(');
  assert.ok(
    ensureIdx !== -1 && steerCallIdx > ensureIdx,
    `T6.4 steerArgs( call expected after ensure: in runVoxcpm; ` +
    `ensure at ${ensureIdx}, steerArgs at ${steerCallIdx}`,
  );
});

test('T6.5: generate-tts.mts appends steer args to BOTH merged and lora modelArgs branches', () => {
  const src = readFileSync(GENERATE_TTS, 'utf8');
  // Both branches must spread steer args into modelArgs.
  // Minimum: two spread occurrences of steerArgs (one per branch).
  const spreadCount = (src.match(/\.\.\.(steerArgs\b|steer[A-Za-z]*Args\b)/g) ?? []).length;
  assert.ok(
    spreadCount >= 2,
    `T6.5 expected steer args spread in both merged and lora branches (>= 2 spreads); found ${spreadCount}`,
  );
});

test('T6.6: npx tsc --noEmit exits 0', { timeout: 150_000 }, async (t) => {
  const r = spawnSync('npx', ['tsc', '--noEmit'], {
    encoding: 'utf8',
    cwd: REPO_ROOT,
    timeout: 120_000,
  });
  if (r.error && (r.error as NodeJS.ErrnoException).code === 'ETIMEDOUT') {
    t.skip('tsc took >120s - skipped');
    return;
  }
  assert.equal(
    r.status,
    0,
    `T6.6 tsc --noEmit must exit 0; stdout: ${r.stdout.slice(0, 600)}; stderr: ${r.stderr.slice(0, 600)}`,
  );
});
