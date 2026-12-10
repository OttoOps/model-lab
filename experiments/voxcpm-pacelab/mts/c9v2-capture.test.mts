/**
 * TDD RED step - candidate c9v2, angle c9v2-t1-frame-dump-capture.
 *
 * Tests: scripts/lib/frame-dump-capture.py (T1-T4).
 * All tests MUST FAIL against the current tree (frame-dump-capture.py absent).
 *
 * Run: npx tsc && node --test scripts/c9v2-capture.test.mjs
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
const FRAME_DUMP_PY = join(REPO_ROOT, 'scripts', 'lib', 'frame-dump-capture.py');
const VENV_PYTHON = '/srv/src/voxcpm/.venv/bin/python';

// Shared take seeds (must match voxcpm-batch.py TAKE_SEEDS)
const TAKE_SEEDS = [1234, 7, 42, 99, 2024, 7777];

// ---------------------------------------------------------------------------
// T1 - --print-plan on STOCK python3 (proves heavy imports are deferred)
//
// Creates a render-manifest (voxcpm-batch.py format), runs frame-dump-capture.py
// with --print-plan, and validates the returned JSON contains:
//   dump_dir, shard_naming, seeds, items (each with text_id + per-take wav paths)
// ---------------------------------------------------------------------------
test('T1: --print-plan exits 0, returns JSON with dump_dir, shard_naming, seeds, per-item wavs (stock python3)', () => {
  const tmpDir = mkdtempSync(join(tmpdir(), 'c9v2-t1-'));
  const manifestItems = [
    { label: 'scene-01', text: 'One two three four five.', out: join(tmpDir, 'scene-01.wav') },
    { label: 'scene-02', text: 'Six seven eight nine ten.', out: join(tmpDir, 'scene-02.wav') },
  ];
  const manifestPath = join(tmpDir, 'manifest.json');
  writeFileSync(manifestPath, JSON.stringify(manifestItems));
  const dumpDir = join(tmpDir, 'frames');

  const r = spawnSync(
    'python3',
    [
      FRAME_DUMP_PY,
      '--model', '/tmp/fake',
      '--render-manifest', manifestPath,
      '--dump-frames', dumpDir,
      '--takes', '4',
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

  // dump_dir - echoed back verbatim
  assert.ok('dump_dir' in plan, 'T1 plan missing key: dump_dir');
  assert.equal(
    plan['dump_dir'],
    dumpDir,
    `T1 dump_dir expected ${dumpDir}, got ${JSON.stringify(plan['dump_dir'])}`,
  );

  // shard_naming - a string pattern referencing seed (and text_id or item index)
  assert.ok('shard_naming' in plan, 'T1 plan missing key: shard_naming');
  const shardNaming = plan['shard_naming'] as string;
  assert.equal(typeof shardNaming, 'string', 'T1 shard_naming must be a string');
  assert.ok(
    shardNaming.includes('seed') || shardNaming.includes('{seed}'),
    `T1 shard_naming must reference seed; got: ${shardNaming}`,
  );
  assert.ok(
    shardNaming.includes('.npz'),
    `T1 shard_naming must end in .npz; got: ${shardNaming}`,
  );

  // seeds - first N from TAKE_SEEDS where N == --takes 4
  assert.ok('seeds' in plan, 'T1 plan missing key: seeds');
  const seeds = plan['seeds'] as number[];
  assert.ok(Array.isArray(seeds), 'T1 seeds must be an array');
  assert.equal(
    seeds.length,
    4,
    `T1 seeds must have 4 entries for --takes 4; got ${seeds.length}`,
  );
  assert.deepEqual(
    seeds,
    TAKE_SEEDS.slice(0, 4),
    `T1 seeds mismatch; expected ${JSON.stringify(TAKE_SEEDS.slice(0, 4))}, got ${JSON.stringify(seeds)}`,
  );

  // items - one per manifest entry, each with text_id + per-take wav paths
  assert.ok('items' in plan, 'T1 plan missing key: items');
  const items = plan['items'] as Array<Record<string, unknown>>;
  assert.ok(Array.isArray(items), 'T1 items must be an array');
  assert.equal(
    items.length,
    manifestItems.length,
    `T1 items length expected ${manifestItems.length}, got ${items.length}`,
  );

  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    assert.ok('text_id' in item, `T1 items[${i}] missing text_id`);
    assert.equal(item['text_id'], i, `T1 items[${i}].text_id expected ${i}`);
    assert.ok('wavs' in item, `T1 items[${i}] missing wavs`);
    const wavs = item['wavs'] as string[];
    assert.ok(Array.isArray(wavs), `T1 items[${i}].wavs must be an array`);
    assert.equal(
      wavs.length,
      4,
      `T1 items[${i}].wavs must have 4 paths for --takes 4; got ${wavs.length}`,
    );
    for (const wav of wavs) {
      assert.ok(
        wav.startsWith(manifestItems[i].out),
        `T1 items[${i}] wav "${wav}" must derive from "${manifestItems[i].out}"`,
      );
    }
  }
});

// ---------------------------------------------------------------------------
// T2 - AST assertions (stock python3, no GPU)
//
// 1. torch, voxcpm, soundfile are only imported INSIDE functions.
// 2. make_shard_hook, write_shard, and read_shard are defined at module level.
// ---------------------------------------------------------------------------
test('T2: AST - heavy imports inside functions; defines make_shard_hook, write_shard, read_shard', () => {
  const prog = `
import ast, sys

with open(${JSON.stringify(FRAME_DUMP_PY)}) as f:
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

# 2. Required functions defined at module level
top_funcs = {
    n.name
    for n in tree.body
    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
}
for required in ('make_shard_hook', 'write_shard', 'read_shard'):
    assert required in top_funcs, (
        f"{required} not defined at module level; found: {sorted(top_funcs)}"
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
    `T2 expected stdout 'OK'; got: ${r.stdout.slice(0, 300)}; stderr: ${r.stderr.slice(0, 400)}`,
  );
  assert.equal(r.status, 0, `T2 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);
});

// ---------------------------------------------------------------------------
// T3 - Venv-guarded: make_shard_hook dispatch
//
// Skip unless /srv/src/voxcpm/.venv/bin/python is present.
//
// Uses a minimal torch stub (no GPU, no model load) to:
//   T3a: two consecutive 2-D [1,H] calls -> shard_buf stores both frames in
//        exact call order, each as shape [H].
//   T3b: one 3-D [1,T,H] call with audio_positions=[0,2] -> shard_buf stores
//        exactly the rows at those positions (not the other rows).
// ---------------------------------------------------------------------------
const HAS_VENV = existsSync(VENV_PYTHON);

test(
  'T3: make_shard_hook stores 2-D frames in call order; extracts audio_positions from 3-D call (venv-guarded)',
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

for sub in ['torch.nn', 'torch.nn.functional', 'torch.cuda']:
    sys.modules[sub] = types.ModuleType(sub)
sys.modules['torch'] = torch_mod

sys.modules['voxcpm'] = types.ModuleType('voxcpm')
for sub in ['voxcpm.model', 'voxcpm.model.voxcpm2']:
    sys.modules[sub] = types.ModuleType(sub)
sys.modules['soundfile'] = types.ModuleType('soundfile')

# -----------------------------------------------------------------------
# Load frame-dump-capture.py
# -----------------------------------------------------------------------
spec = importlib.util.spec_from_file_location(
    'frame_dump_capture',
    ${JSON.stringify(FRAME_DUMP_PY)},
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

make_shard_hook = mod.make_shard_hook

H = 16

# -----------------------------------------------------------------------
# T3a: two 2-D [1, H] calls -> frames stored in exact call order
# -----------------------------------------------------------------------
hook_fn_a, shard_buf_a = make_shard_hook()

hook_fn_a(None, None, FakeTensor(np.full((1, H), 1.0, dtype=np.float32)))
hook_fn_a(None, None, FakeTensor(np.full((1, H), 2.0, dtype=np.float32)))

assert len(shard_buf_a) == 2, (
    f"T3a: expected 2 frames in shard_buf, got {len(shard_buf_a)}"
)
frame0 = np.asarray(shard_buf_a[0])
frame1 = np.asarray(shard_buf_a[1])
assert frame0.shape == (H,), f"T3a: frame0 shape {frame0.shape} != ({H},)"
assert np.allclose(frame0, 1.0), (
    f"T3a: frame0 expected all 1.0, mean={frame0.mean():.3f}"
)
assert np.allclose(frame1, 2.0), (
    f"T3a: frame1 expected all 2.0, mean={frame1.mean():.3f}"
)

# -----------------------------------------------------------------------
# T3b: 3-D [1, T, H] with audio_positions=[0, 2] -> only those rows stored
# -----------------------------------------------------------------------
T = 4
hook_fn_b, shard_buf_b = make_shard_hook(audio_positions=[0, 2])

arr_3d = np.zeros((1, T, H), dtype=np.float32)
arr_3d[0, 0, :] = 10.0   # audio position 0
arr_3d[0, 1, :] = 99.0   # not in audio_positions
arr_3d[0, 2, :] = 20.0   # audio position 2
arr_3d[0, 3, :] = 99.0   # not in audio_positions
hook_fn_b(None, None, FakeTensor(arr_3d))

assert len(shard_buf_b) == 2, (
    f"T3b: expected 2 frames from audio_positions=[0,2], got {len(shard_buf_b)}"
)
pos0_frame = np.asarray(shard_buf_b[0])
pos2_frame = np.asarray(shard_buf_b[1])
assert pos0_frame.shape == (H,), f"T3b: pos0_frame shape {pos0_frame.shape} != ({H},)"
assert np.allclose(pos0_frame, 10.0), (
    f"T3b: pos 0 expected all 10.0, mean={pos0_frame.mean():.3f}"
)
assert np.allclose(pos2_frame, 20.0), (
    f"T3b: pos 2 expected all 20.0, mean={pos2_frame.mean():.3f}"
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
      `T3 expected stdout 'OK'; got: ${r.stdout.slice(0, 300)}; stderr: ${r.stderr.slice(0, 400)}`,
    );
    assert.equal(r.status, 0, `T3 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);
  },
);

// ---------------------------------------------------------------------------
// T4 - Venv-guarded: write_shard / read_shard fp16 round-trip (numpy only)
//
// Skip unless venv present.
//
// write_shard(path, frames_f32, meta) saves:
//   frames as fp16 in .npz
//   meta fields {text_id, seed, wav, mode} preserved through read_shard
// read_shard(path) -> (frames_array, meta_dict)
// ---------------------------------------------------------------------------
test(
  'T4: write_shard/read_shard fp16 round-trip: frames [T,H] + meta {text_id,seed,wav,mode} (venv-guarded)',
  { skip: !HAS_VENV },
  () => {
    const tmpDir = mkdtempSync(join(tmpdir(), 'c9v2-t4-'));
    const shardPath = join(tmpDir, 'shard_0000_seed1234.npz');

    const prog = `
import sys, types, importlib.util
import numpy as np

# Stub heavy modules so module-level code is clean
sys.modules['torch'] = types.ModuleType('torch')
for sub in ['torch.nn', 'torch.nn.functional', 'torch.cuda']:
    sys.modules[sub] = types.ModuleType(sub)
sys.modules['voxcpm'] = types.ModuleType('voxcpm')
for sub in ['voxcpm.model', 'voxcpm.model.voxcpm2']:
    sys.modules[sub] = types.ModuleType(sub)
sys.modules['soundfile'] = types.ModuleType('soundfile')

spec = importlib.util.spec_from_file_location(
    'frame_dump_capture',
    ${JSON.stringify(FRAME_DUMP_PY)},
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

write_shard = mod.write_shard
read_shard  = mod.read_shard

T, H = 6, 32
rng = np.random.default_rng(seed=0)
frames_f32 = rng.standard_normal((T, H)).astype(np.float32)
meta = {
    "text_id": 0,
    "seed":    1234,
    "wav":     "/tmp/scene-01.wav.take.0",
    "mode":    "model",
}

shard_path = ${JSON.stringify(shardPath)}
write_shard(shard_path, frames_f32, meta)

frames_rt, meta_rt = read_shard(shard_path)

# Shape preserved
assert frames_rt.shape == (T, H), (
    f"frames shape {frames_rt.shape} != {(T, H)}"
)

# fp16 storage: max abs error must be small (fp16 ulp at ~1.0 is ~0.001)
err = np.abs(frames_f32 - frames_rt.astype(np.float32)).max()
assert err < 0.01, f"fp16 round-trip error {err:.5f} exceeds 0.01"

# dtype is fp16 (or float32 if read widens - both acceptable)
assert frames_rt.dtype in (np.float16, np.float32), (
    f"frames dtype {frames_rt.dtype} not float16 or float32"
)

# meta round-trips exactly
assert meta_rt["text_id"] == meta["text_id"], (
    f"meta text_id mismatch: got {meta_rt}"
)
assert meta_rt["seed"] == meta["seed"], (
    f"meta seed mismatch: got {meta_rt}"
)
assert meta_rt["wav"] == meta["wav"], (
    f"meta wav mismatch: got {meta_rt}"
)
assert meta_rt["mode"] == meta["mode"], (
    f"meta mode mismatch: got {meta_rt}"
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
