/**
 * TDD RED step - candidate c7, angle c7-a1: inference-time LoRA scaling flags.
 *
 * Tests: scripts/lib/lora_scale.py (T1, T4) and voxcpm-batch.py wiring (T2, T3).
 * All tests MUST FAIL against the current tree (lora_scale.py absent, flags absent).
 *
 * Run: npx tsc && node --test scripts/c7-lora-scale.test.mjs
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, mkdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { tmpdir } from 'node:os';

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = join(__dirname, '..');
const DRIVER = join(REPO_ROOT, 'scripts', 'lib', 'voxcpm-batch.py');
const LORA_SCALE_PY = join(REPO_ROOT, 'scripts', 'lib', 'lora_scale.py');
const VENV_PYTHON = '/srv/src/voxcpm/.venv/bin/python';

// ---------------------------------------------------------------------------
// T1 - resolve_scales() correctness on stock python3 (no torch needed)
// ---------------------------------------------------------------------------
test('T1: lora_scale.resolve_scales covers all spec cases', () => {
  const prog = `
import sys
sys.path.insert(0, ${JSON.stringify(join(REPO_ROOT, 'scripts', 'lib'))})
import lora_scale

# resolve_scales(global_s, lm_s, dit_s)
def eq(a, b, msg):
    assert a == b, f"{msg}: {a!r} != {b!r}"

# All None -> all 1.0
r = lora_scale.resolve_scales(None, None, None)
eq(r['base_lm.'], 1.0, 'all-None base_lm')
eq(r['residual_lm.'], 1.0, 'all-None residual_lm')
eq(r['feat_decoder.'], 1.0, 'all-None feat_decoder')

# global 0.8 -> all 0.8
r = lora_scale.resolve_scales(0.8, None, None)
eq(r['base_lm.'], 0.8, 'global 0.8 base_lm')
eq(r['residual_lm.'], 0.8, 'global 0.8 residual_lm')
eq(r['feat_decoder.'], 0.8, 'global 0.8 feat_decoder')

# global 0.8, lm override 0.25 -> lm gets 0.25, dit stays 0.8
r = lora_scale.resolve_scales(0.8, 0.25, None)
eq(r['base_lm.'], 0.25, 'global+lm: base_lm')
eq(r['residual_lm.'], 0.25, 'global+lm: residual_lm')
eq(r['feat_decoder.'], 0.8, 'global+lm: feat_decoder')

# dit override 0.75, no lm override -> dit 0.75, lm 1.0
r = lora_scale.resolve_scales(None, None, 0.75)
eq(r['base_lm.'], 1.0, 'dit-only: base_lm')
eq(r['residual_lm.'], 1.0, 'dit-only: residual_lm')
eq(r['feat_decoder.'], 0.75, 'dit-only: feat_decoder')

# global 0.0 is valid (zero-LoRA cell)
r = lora_scale.resolve_scales(0.0, None, None)
eq(r['base_lm.'], 0.0, 'global 0.0: base_lm')
eq(r['residual_lm.'], 0.0, 'global 0.0: residual_lm')
eq(r['feat_decoder.'], 0.0, 'global 0.0: feat_decoder')

# ValueError: negative
try:
    lora_scale.resolve_scales(-0.1, None, None)
    assert False, 'Expected ValueError for -0.1'
except ValueError:
    pass

# ValueError: >2.0
try:
    lora_scale.resolve_scales(2.5, None, None)
    assert False, 'Expected ValueError for 2.5'
except ValueError:
    pass

print('OK')
`;

  const r = spawnSync('python3', ['-c', prog], {
    encoding: 'utf8',
    timeout: 15_000,
    cwd: REPO_ROOT,
  });
  assert.ok(
    r.stdout.trim() === 'OK',
    `T1 expected stdout 'OK'; got: ${r.stdout.slice(0, 200)}; stderr: ${r.stderr.slice(0, 400)}`
  );
  assert.equal(
    r.status,
    0,
    `T1 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`
  );
});

// ---------------------------------------------------------------------------
// T2 - AST wiring: driver has --lora-scale flags and apply_lora_scales usage
// ---------------------------------------------------------------------------
test('T2: voxcpm-batch.py AST has --lora-scale flags and apply_lora_scales call', () => {
  const prog = `
import ast, sys

with open(${JSON.stringify(DRIVER)}) as f:
    src = f.read()

tree = ast.parse(src)

# Collect all add_argument call string-literal args
add_arg_names = set()
for node in ast.walk(tree):
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == 'add_argument':
            for a in node.args:
                if isinstance(a, ast.Constant) and isinstance(a.value, str):
                    add_arg_names.add(a.value)

required_flags = ['--lora-scale', '--lora-scale-lm', '--lora-scale-dit']
missing = [f for f in required_flags if f not in add_arg_names]
assert not missing, f"Missing add_argument calls for: {missing}"

# Check source contains apply_lora_scales reference
assert 'apply_lora_scales' in src, "Source does not reference apply_lora_scales"

print('OK')
`;

  const r = spawnSync('python3', ['-c', prog], {
    encoding: 'utf8',
    timeout: 15_000,
    cwd: REPO_ROOT,
  });
  assert.ok(
    r.stdout.trim() === 'OK',
    `T2 expected stdout 'OK'; got: ${r.stdout.slice(0, 200)}; stderr: ${r.stderr.slice(0, 400)}`
  );
  assert.equal(
    r.status,
    0,
    `T2 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`
  );
});

// ---------------------------------------------------------------------------
// T3 - validation order: --lora-scale without --lora errors BEFORE torch import
// ---------------------------------------------------------------------------
test('T3: --lora-scale without --lora errors before torch/soundfile import (stock python3)', () => {
  // Build a throwaway dummy model dir
  const tmp = mkdtempSync(join(tmpdir(), 'c7-t3-'));
  const dummyModel = join(tmp, 'dummy-model');
  mkdirSync(dummyModel, { recursive: true });

  const r = spawnSync(
    'python3',
    [DRIVER, '--model', dummyModel, '--manifest', '/dev/null', '--lora-scale', '0.8'],
    {
      encoding: 'utf8',
      timeout: 15_000,
      cwd: REPO_ROOT,
    }
  );

  assert.notEqual(r.status, 0, 'T3: expected nonzero exit when --lora-scale used without --lora');
  const combined = r.stdout + r.stderr;
  assert.ok(
    combined.toLowerCase().includes('require') || combined.includes('--lora'),
    `T3: stderr must mention 'require' or '--lora'; got: ${r.stderr.slice(0, 400)}`
  );
  assert.ok(
    !r.stderr.includes('ModuleNotFoundError'),
    `T3: stderr must NOT contain ModuleNotFoundError (heavy imports must be deferred); got: ${r.stderr.slice(0, 400)}`
  );
});

// ---------------------------------------------------------------------------
// T4 - venv-guarded: apply_lora_scales mutates LoRALinear.scaling correctly
// ---------------------------------------------------------------------------
test('T4: apply_lora_scales scales LoRALinear buffers correctly (venv-guarded)', { skip: !existsSync(VENV_PYTHON) }, () => {
  const prog = `
import sys
sys.path.insert(0, ${JSON.stringify(join(REPO_ROOT, 'scripts', 'lib'))})
import lora_scale
import torch
import torch.nn as nn
from voxcpm.modules.layers.lora import LoRALinear

# Build a small Module tree mirroring real adapter prefix structure
root = nn.Module()

def make_lora(r=2, alpha=4.0):
    base = nn.Linear(4, 4, bias=False)
    return LoRALinear(base, r=r, alpha=alpha)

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

# feat_decoder.estimator.layers.0.q_proj
fd = nn.Module()
fd_est = nn.Module()
fd_est_inner = nn.Module()
fd_q = make_lora()
fd_est_inner.q_proj = fd_q
fd_est.layers = nn.ModuleList([fd_est_inner])
fd.estimator = fd_est
root.feat_decoder = fd

# Expected base_scaling for r=2, alpha=4 => 2.0
BASE = 2.0

# resolve_scales: lm 0.5, dit default 1.0
scales = lora_scale.resolve_scales(None, 0.5, 1.0)
counts = lora_scale.apply_lora_scales(root, scales)

# lm modules get BASE * 0.5 = 1.0
actual_blm = blm_q.scaling.item()
actual_rlm = rlm_q.scaling.item()
actual_fd  = fd_q.scaling.item()

assert abs(actual_blm - 1.0) < 1e-6, f"base_lm scaling: expected 1.0, got {actual_blm}"
assert abs(actual_rlm - 1.0) < 1e-6, f"residual_lm scaling: expected 1.0, got {actual_rlm}"
assert abs(actual_fd  - 2.0) < 1e-6, f"feat_decoder scaling: expected 2.0, got {actual_fd}"

# Returned counts
assert counts.get('base_lm.') == 1,       f"base_lm. count: {counts}"
assert counts.get('residual_lm.') == 1,   f"residual_lm. count: {counts}"
assert counts.get('feat_decoder.') == 1,  f"feat_decoder. count: {counts}"

# RuntimeError when a non-1.0 scale matches zero modules
try:
    lora_scale.apply_lora_scales(root, {'nonexistent_prefix.': 0.5})
    assert False, "Expected RuntimeError for unmatched non-1.0 prefix scale"
except RuntimeError:
    pass

print('OK')
`;

  const r = spawnSync(VENV_PYTHON, ['-c', prog], {
    encoding: 'utf8',
    timeout: 30_000,
    cwd: REPO_ROOT,
  });
  assert.ok(
    r.stdout.trim() === 'OK',
    `T4 expected stdout 'OK'; got: ${r.stdout.slice(0, 300)}; stderr: ${r.stderr.slice(0, 500)}`
  );
  assert.equal(
    r.status,
    0,
    `T4 expected exit 0; stderr: ${r.stderr.slice(0, 500)}`
  );
});
