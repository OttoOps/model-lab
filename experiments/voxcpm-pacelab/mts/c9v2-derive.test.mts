/**
 * TDD RED step - candidate c9v2, angle c9v2-t2-offline-derivation.
 *
 * Tests: scripts/lib/steer_probe.py (T1-T6).
 * All tests MUST FAIL against the current tree (functions absent).
 *
 * T1: derive_take_split on synthetic shards recovers planted direction.
 * T2: derive_local_rate - naive returns confound, balanced returns rate;
 *     pause-gap frames are excluded by windowing.
 * T3: derive_clip_split and derive_paired_clips numeric hand-checks.
 * T4: make_random_direction seeded, unit-norm, orthogonality, resample.
 * T5: split_half_cosine matches a hand-computed value.
 * T6: AST - steer_probe.py still has no module-level torch.
 *
 * Run: npx tsc && node --test scripts/c9v2-derive.test.mjs
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = join(__dirname, '..');
const STEER_PROBE_PY = join(REPO_ROOT, 'scripts', 'lib', 'steer_probe.py');
const VENV_PYTHON = '/srv/src/voxcpm/.venv/bin/python';

// ---------------------------------------------------------------------------
// Probe numpy availability; prefer venv, fall back to system python3.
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
// T1 - derive_take_split: synthetic shards (slow=mu+w, fast=mu-w) recovers
//      normalize(w) with cosine > 0.999. Texts missing one side are excluded
//      and counted in n_excluded.
//
// Interface: derive_take_split(shards) -> (v, n_slow, n_fast, n_excluded)
//   shards: list of dicts {text_id: int, frames: np.array[T,H], side: 'slow'|'fast'}
//   v: unit-norm float32, pointing slow-ward.
//   n_slow, n_fast: total frame counts used.
//   n_excluded: texts where only one side was present.
// ---------------------------------------------------------------------------
test('T1: derive_take_split recovers normalize(w) > 0.999; excluded count correct',
  { skip: !HAS_NUMPY }, () => {
  const prog = `
import sys
sys.path.insert(0, ${JSON.stringify(join(REPO_ROOT, 'scripts', 'lib'))})
import numpy as np
from steer_probe import derive_take_split

H = 64
N_TEXTS = 10
N_FRAMES = 8   # frames per shard entry

rng = np.random.default_rng(42)
mu = rng.standard_normal(H).astype(np.float32)
w_raw = rng.standard_normal(H).astype(np.float32)
w = (w_raw / np.linalg.norm(w_raw)).astype(np.float32)  # unit planted direction

shards = []
for text_id in range(N_TEXTS):
    # amplitude varies slightly per text; small noise keeps things non-trivial
    amp = 1.0 + 0.05 * float(rng.standard_normal())
    noise = rng.standard_normal((N_FRAMES, H)).astype(np.float32) * 0.01
    frames_slow = (mu + amp * w + noise).astype(np.float32)
    frames_fast = (mu - amp * w + noise).astype(np.float32)
    shards.append({'text_id': text_id, 'frames': frames_slow, 'side': 'slow'})
    shards.append({'text_id': text_id, 'frames': frames_fast, 'side': 'fast'})

# 3 texts with only the slow side -> should be excluded
for text_id in range(N_TEXTS, N_TEXTS + 3):
    noise2 = rng.standard_normal((N_FRAMES, H)).astype(np.float32) * 0.01
    frames_only_slow = (mu + w + noise2).astype(np.float32)
    shards.append({'text_id': text_id, 'frames': frames_only_slow, 'side': 'slow'})

# 1 text with only the fast side -> also excluded
for text_id in range(N_TEXTS + 3, N_TEXTS + 4):
    noise3 = rng.standard_normal((N_FRAMES, H)).astype(np.float32) * 0.01
    frames_only_fast = (mu - w + noise3).astype(np.float32)
    shards.append({'text_id': text_id, 'frames': frames_only_fast, 'side': 'fast'})

v, n_slow, n_fast, n_excluded = derive_take_split(shards)

# Cosine alignment with planted direction
cos = float(np.dot(v, w))
assert cos > 0.999, f"cosine with planted w: {cos:.6f} < 0.999"

# dtype and unit norm
assert v.dtype == np.float32, f"dtype: expected float32, got {v.dtype}"
assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-5, f"not unit-norm: {np.linalg.norm(v)}"

# 4 texts excluded (3 slow-only + 1 fast-only)
assert n_excluded == 4, f"n_excluded expected 4, got {n_excluded}"

# Frame counts: N_TEXTS paired texts, N_FRAMES each side
assert n_slow == N_TEXTS * N_FRAMES, f"n_slow expected {N_TEXTS * N_FRAMES}, got {n_slow}"
assert n_fast == N_TEXTS * N_FRAMES, f"n_fast expected {N_TEXTS * N_FRAMES}, got {n_fast}"

print('OK')
`;

  const r = spawnSync(NUMPY_PYTHON as string, ['-c', prog], {
    encoding: 'utf8',
    timeout: 20_000,
    cwd: REPO_ROOT,
  });
  assert.ok(
    r.stdout.trim() === 'OK',
    `T1 expected stdout 'OK'; got: ${r.stdout.slice(0, 300)}; stderr: ${r.stderr.slice(0, 400)}`,
  );
  assert.equal(r.status, 0, `T1 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);
});

// ---------------------------------------------------------------------------
// T2 - derive_local_rate: position-correlated confound
//
// Setup: rate direction r = e0, position confound p = e1 (orthogonal).
//   frame[i] = pos[i] * STRENGTH * p + label_sign * r + small_noise
//
// Position imbalance: slow items have frames at positions {0,1,2,3,8,9},
//   fast items only at positions {0,1,2,3,4,5}.
//
//   naive slow_mean  ~ 3.83 * STRENGTH * p + r
//   naive fast_mean  ~ 2.50 * STRENGTH * p - r
//   naive direction  ~ 1.33*STRENGTH*p + 2*r  ->  cos(naive, p) >> cos(naive, r)
//
//   balanced (position-decile): only overlapping positions {0-3} used;
//   per-decile difference = 2*r -> balanced direction = r.
//
// Pause gap frames (is_pause=True) are excluded before any contrast.
//
// Interface:
//   derive_local_rate(
//       frames_list,   # list of np.array [T_i, H]
//       labels,        # list of 'slow'|'fast'  (one per item)
//       positions_list,# list of np.array [T_i]  (int, per-frame position idx)
//       is_pause_list, # list of np.array [T_i]  (bool)
//       balanced=True,
//   ) -> v  (unit-norm float32)
// ---------------------------------------------------------------------------
test('T2: derive_local_rate naive returns confound p; balanced returns rate r; pauses excluded',
  { skip: !HAS_NUMPY }, () => {
  const prog = `
import sys
sys.path.insert(0, ${JSON.stringify(join(REPO_ROOT, 'scripts', 'lib'))})
import numpy as np
from steer_probe import derive_local_rate

H = 64
STRENGTH = 5.0
N_ITEMS = 30   # items per side

rng = np.random.default_rng(7)

# Rate direction e0; position confound e1 (already orthogonal by construction)
r = np.zeros(H, dtype=np.float32); r[0] = 1.0
p = np.zeros(H, dtype=np.float32); p[1] = 1.0

SLOW_POSITIONS = [0, 1, 2, 3, 8, 9]   # includes late positions -> imbalance
FAST_POSITIONS = [0, 1, 2, 3, 4, 5]   # only early/mid positions

frames_list = []
labels = []
positions_list = []
is_pause_list = []

for side, positions in [('slow', SLOW_POSITIONS), ('fast', FAST_POSITIONS)]:
    sign = 1.0 if side == 'slow' else -1.0
    for _ in range(N_ITEMS):
        T = len(positions)
        frames = np.zeros((T, H), dtype=np.float32)
        pos_arr = np.array(positions, dtype=np.int32)
        for fi, pos in enumerate(positions):
            noise = rng.standard_normal(H).astype(np.float32) * 0.01
            frames[fi] = pos * STRENGTH * p + sign * r + noise
        frames_list.append(frames)
        labels.append(side)
        positions_list.append(pos_arr)
        is_pause_list.append(np.zeros(T, dtype=bool))

# Naive: should align with confound p
v_naive = derive_local_rate(frames_list, labels, positions_list, is_pause_list, balanced=False)
assert v_naive.dtype == np.float32, f"naive dtype: {v_naive.dtype}"
assert abs(float(np.linalg.norm(v_naive)) - 1.0) < 1e-5, f"naive not unit-norm"

cos_naive_p = abs(float(np.dot(v_naive, p)))
cos_naive_r = abs(float(np.dot(v_naive, r)))
assert cos_naive_p > cos_naive_r, (
    f"naive: expected alignment with p ({cos_naive_p:.3f}) > r ({cos_naive_r:.3f})"
)

# Balanced: should recover rate direction r
v_bal = derive_local_rate(frames_list, labels, positions_list, is_pause_list, balanced=True)
assert v_bal.dtype == np.float32, f"balanced dtype: {v_bal.dtype}"
assert abs(float(np.linalg.norm(v_bal)) - 1.0) < 1e-5, f"balanced not unit-norm"

cos_bal_r = abs(float(np.dot(v_bal, r)))
assert cos_bal_r > 0.9, (
    f"balanced: expected cos with r > 0.9, got {cos_bal_r:.4f}"
)
cos_bal_p = abs(float(np.dot(v_bal, p)))
assert cos_bal_r > cos_bal_p, (
    f"balanced: r alignment ({cos_bal_r:.3f}) should exceed p alignment ({cos_bal_p:.3f})"
)

# Pause-gap windowing: add an extreme pause frame that poisons the contrast
# if included but must be excluded by is_pause=True
poison_frames = np.zeros((1, H), dtype=np.float32)
poison_frames[0] = 500.0 * p   # enormous confound spike
frames_list_with_pause = frames_list + [poison_frames]
labels_with_pause = labels + ['slow']
positions_with_pause = positions_list + [np.array([0], dtype=np.int32)]
is_pause_with_pause = is_pause_list + [np.array([True], dtype=bool)]  # marked pause

v_with_pause = derive_local_rate(
    frames_list_with_pause, labels_with_pause,
    positions_with_pause, is_pause_with_pause,
    balanced=True,
)
cos_pause_r = abs(float(np.dot(v_with_pause, r)))
assert cos_pause_r > 0.9, (
    f"pause excluded: balanced still recovers r, cos={cos_pause_r:.4f}"
)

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
});

// ---------------------------------------------------------------------------
// T3 - derive_clip_split and derive_paired_clips: numeric hand-checks.
//
// derive_clip_split(slow_frames, fast_frames) -> (v, n_slow, n_fast)
//   slow_frames: [N_slow, H], fast_frames: [N_fast, H]
//   v = normalize(mean(slow_frames) - mean(fast_frames)), float32
//
// derive_paired_clips(pairs) -> (v, n_pairs)
//   pairs: list of (slow_frames, fast_frames) tuples
//   For each pair: local_diff = mean(slow_frames[i]) - mean(fast_frames[i])
//   v = normalize(mean of local_diffs), float32
// ---------------------------------------------------------------------------
test('T3: derive_clip_split and derive_paired_clips numeric hand-checks',
  { skip: !HAS_NUMPY }, () => {
  const prog = `
import sys
sys.path.insert(0, ${JSON.stringify(join(REPO_ROOT, 'scripts', 'lib'))})
import numpy as np
from steer_probe import derive_clip_split, derive_paired_clips

H = 4

# --- derive_clip_split ---
# slow frames all [3,0,0,0]; fast frames all [1,0,0,0]
# mean_slow=[3,0,0,0], mean_fast=[1,0,0,0], diff=[2,0,0,0], v=[1,0,0,0]
slow = np.array([[3, 0, 0, 0], [3, 0, 0, 0]], dtype=np.float32)
fast = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], dtype=np.float32)
v, n_slow, n_fast = derive_clip_split(slow, fast)

assert v.dtype == np.float32, f"dtype: {v.dtype}"
assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-5, f"not unit-norm: {np.linalg.norm(v)}"
assert n_slow == 2, f"n_slow expected 2, got {n_slow}"
assert n_fast == 3, f"n_fast expected 3, got {n_fast}"
# direction must be along [1,0,0,0]
expected_v = np.array([1, 0, 0, 0], dtype=np.float32)
assert float(np.dot(v, expected_v)) > 1.0 - 1e-5, (
    f"v should be [1,0,0,0], got {v}"
)

# Cross-check: slow [2,1,0,0], fast [0,1,0,0]
# diff = [2,0,0,0], v = [1,0,0,0]
slow2 = np.array([[2, 1, 0, 0]], dtype=np.float32)
fast2 = np.array([[0, 1, 0, 0]], dtype=np.float32)
v2, _, _ = derive_clip_split(slow2, fast2)
assert float(np.dot(v2, expected_v)) > 1.0 - 1e-5, (
    f"cross-check v2 should be [1,0,0,0], got {v2}"
)

# --- derive_paired_clips ---
# 3 pairs; each pair has slow=[4,0,0,0], fast=[0,0,0,0] -> local_diff=[4,0,0,0]
# mean of diffs = [4,0,0,0], v = [1,0,0,0]
pairs = []
for _ in range(3):
    s = np.array([[4, 0, 0, 0]], dtype=np.float32)
    f = np.array([[0, 0, 0, 0]], dtype=np.float32)
    pairs.append((s, f))

vp, n_pairs = derive_paired_clips(pairs)
assert vp.dtype == np.float32, f"paired dtype: {vp.dtype}"
assert abs(float(np.linalg.norm(vp)) - 1.0) < 1e-5, f"paired not unit-norm"
assert n_pairs == 3, f"n_pairs expected 3, got {n_pairs}"
assert float(np.dot(vp, expected_v)) > 1.0 - 1e-5, (
    f"paired v should be [1,0,0,0], got {vp}"
)

# Pairs with different per-pair directions: check mean is correct
# pair 0: slow=[1,1,0,0] fast=[0,0,0,0] -> diff=[1,1,0,0]
# pair 1: slow=[1,-1,0,0] fast=[0,0,0,0] -> diff=[1,-1,0,0]
# mean diff=[1,0,0,0] -> v=[1,0,0,0]
pairs2 = [
    (np.array([[1, 1, 0, 0]], dtype=np.float32), np.array([[0, 0, 0, 0]], dtype=np.float32)),
    (np.array([[1,-1, 0, 0]], dtype=np.float32), np.array([[0, 0, 0, 0]], dtype=np.float32)),
]
vp2, n_pairs2 = derive_paired_clips(pairs2)
assert n_pairs2 == 2, f"n_pairs2 expected 2, got {n_pairs2}"
assert float(np.dot(vp2, expected_v)) > 1.0 - 1e-5, (
    f"pairs2 v should be [1,0,0,0], got {vp2}"
)

print('OK')
`;

  const r = spawnSync(NUMPY_PYTHON as string, ['-c', prog], {
    encoding: 'utf8',
    timeout: 20_000,
    cwd: REPO_ROOT,
  });
  assert.ok(
    r.stdout.trim() === 'OK',
    `T3 expected stdout 'OK'; got: ${r.stdout.slice(0, 300)}; stderr: ${r.stderr.slice(0, 400)}`,
  );
  assert.equal(r.status, 0, `T3 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);
});

// ---------------------------------------------------------------------------
// T4 - make_random_direction(H, seed, avoid, max_cos=0.1):
//   - seeded: same seed + same avoid -> identical float32 output
//   - unit-norm float32
//   - |cos(v, avoid)| < max_cos
//   - resamples deterministically: if first draw violates max_cos, retries
//     with the same seed base -> same result on repeated calls
//   - avoid=None: no orthogonality constraint
// ---------------------------------------------------------------------------
test('T4: make_random_direction seeded, unit-norm, |cos < max_cos|, deterministic resample',
  { skip: !HAS_NUMPY }, () => {
  const prog = `
import sys
sys.path.insert(0, ${JSON.stringify(join(REPO_ROOT, 'scripts', 'lib'))})
import numpy as np
from steer_probe import make_random_direction

H = 128

# avoid = first basis vector
avoid = np.zeros(H, dtype=np.float32)
avoid[0] = 1.0

# Seeded reproducibility
v1 = make_random_direction(H, seed=42, avoid=avoid, max_cos=0.1)
v2 = make_random_direction(H, seed=42, avoid=avoid, max_cos=0.1)
assert np.array_equal(v1, v2), f"not seeded-reproducible: max diff {np.abs(v1-v2).max()}"

# dtype
assert v1.dtype == np.float32, f"dtype: expected float32, got {v1.dtype}"

# unit-norm
assert abs(float(np.linalg.norm(v1)) - 1.0) < 1e-5, f"not unit-norm: {np.linalg.norm(v1)}"

# orthogonality constraint
cos1 = abs(float(np.dot(v1, avoid)))
assert cos1 < 0.1, f"|cos vs avoid| = {cos1:.4f} >= 0.1"

# Different seed -> different direction (with overwhelming probability)
v3 = make_random_direction(H, seed=99, avoid=avoid, max_cos=0.1)
assert not np.array_equal(v1, v3), "different seeds must yield different directions"

# avoid=None: no orthogonality constraint; still unit-norm float32
v_free = make_random_direction(H, seed=7, avoid=None, max_cos=0.1)
assert v_free.dtype == np.float32, f"free dtype: {v_free.dtype}"
assert abs(float(np.linalg.norm(v_free)) - 1.0) < 1e-5, f"free not unit-norm"

# Deterministic resampling: construct avoid = v_free so the first draw IS avoid
# Use strict max_cos=1e-3 to force resampling past the first draw
v_strict_a = make_random_direction(H, seed=7, avoid=v_free, max_cos=1e-3)
v_strict_b = make_random_direction(H, seed=7, avoid=v_free, max_cos=1e-3)
assert np.array_equal(v_strict_a, v_strict_b), (
    "resampling must be deterministic: same seed+avoid gives same result"
)
cos_strict = abs(float(np.dot(v_strict_a, v_free)))
assert cos_strict < 1e-3, (
    f"after resampling: |cos| = {cos_strict:.6f} >= 1e-3"
)

print('OK')
`;

  const r = spawnSync(NUMPY_PYTHON as string, ['-c', prog], {
    encoding: 'utf8',
    timeout: 20_000,
    cwd: REPO_ROOT,
  });
  assert.ok(
    r.stdout.trim() === 'OK',
    `T4 expected stdout 'OK'; got: ${r.stdout.slice(0, 300)}; stderr: ${r.stderr.slice(0, 400)}`,
  );
  assert.equal(r.status, 0, `T4 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);
});

// ---------------------------------------------------------------------------
// T5 - split_half_cosine(frames, labels) matches a hand-computed value.
//
// Interface:
//   split_half_cosine(frames, labels) -> float
//   frames: np.array [N, H] (combined slow + fast, interleaved)
//   labels: np.array [N] of int (1 = slow, 0 = fast)
//   Split: first half = frames[:N//2], second half = frames[N//2:]
//   For each half: direction = normalize(mean(slow) - mean(fast))
//   Return cosine(dir_h1, dir_h2)
//
// Hand-check A: perfectly consistent data -> cosine = 1.0
// Hand-check B: second-half slow frames perturbed by e1 ->
//   dir_h1 = [1,0,...], dir_h2 = normalize([2,1,...])
//   cosine = 2/sqrt(5) = 0.894427...
// ---------------------------------------------------------------------------
test('T5: split_half_cosine matches hand-computed values',
  { skip: !HAS_NUMPY }, () => {
  const prog = `
import sys, math
sys.path.insert(0, ${JSON.stringify(join(REPO_ROOT, 'scripts', 'lib'))})
import numpy as np
from steer_probe import split_half_cosine

H = 8
N_PER_SIDE = 10   # 10 slow + 10 fast = 20 total; each half has 5 slow + 5 fast

# Build interleaved: even indices slow, odd indices fast
frames = np.zeros((2 * N_PER_SIDE, H), dtype=np.float32)
labels = np.zeros(2 * N_PER_SIDE, dtype=np.int32)
for i in range(N_PER_SIDE):
    frames[2 * i]     = np.array([2, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)  # slow
    frames[2 * i + 1] = np.array([0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)  # fast
    labels[2 * i]     = 1
    labels[2 * i + 1] = 0

# Hand-check A: both halves identical -> cos = 1.0
cos_a = split_half_cosine(frames, labels)
assert abs(cos_a - 1.0) < 1e-4, f"A: expected 1.0, got {cos_a:.6f}"

# Hand-check B: add e1 perturbation to slow frames in second half only
frames_b = frames.copy()
e1 = np.array([0, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32)
# Second half: indices N_PER_SIDE .. 2*N_PER_SIDE-1 (even = slow, odd = fast)
for i in range(N_PER_SIDE // 2, N_PER_SIDE):
    frames_b[2 * i] += e1  # perturb only slow frames in second half

# First half:  slow_mean=[2,0,...], fast_mean=[0,...], dir_h1=normalize([2,0,...])=[1,0,...]
# Second half: slow_mean=[2,1,...], fast_mean=[0,0,...], dir_h2=normalize([2,1,...])
# cos = dot([1,0,...], normalize([2,1,...])) = 2/sqrt(5)
expected_b = 2.0 / math.sqrt(5.0)
cos_b = split_half_cosine(frames_b, labels)
assert abs(cos_b - expected_b) < 1e-4, (
    f"B: expected {expected_b:.6f}, got {cos_b:.6f}"
)

# dtype
assert isinstance(cos_a, float), f"return type: expected float, got {type(cos_a)}"

print('OK')
`;

  const r = spawnSync(NUMPY_PYTHON as string, ['-c', prog], {
    encoding: 'utf8',
    timeout: 20_000,
    cwd: REPO_ROOT,
  });
  assert.ok(
    r.stdout.trim() === 'OK',
    `T5 expected stdout 'OK'; got: ${r.stdout.slice(0, 300)}; stderr: ${r.stderr.slice(0, 400)}`,
  );
  assert.equal(r.status, 0, `T5 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);
});

// ---------------------------------------------------------------------------
// T6 - AST: steer_probe.py still has no module-level torch import.
//      (Regression guard: new derive_* functions must not pull in torch at
//      module scope, breaking GPU-free numpy-only usage.)
// ---------------------------------------------------------------------------
test('T6: steer_probe.py has no module-level import torch (numpy allowed, torch never)', () => {
  const prog = `
import ast, sys

with open(${JSON.stringify(STEER_PROBE_PY)}) as f:
    src = f.read()

tree = ast.parse(src)

for node in tree.body:
    if isinstance(node, ast.Import):
        for alias in node.names:
            root = alias.name.split('.')[0]
            assert root != 'torch', (
                f"module-level 'import {alias.name}' is forbidden in steer_probe.py"
            )
    elif isinstance(node, ast.ImportFrom):
        mod = (node.module or '').split('.')[0]
        assert mod != 'torch', (
            f"module-level 'from {node.module} import ...' is forbidden in steer_probe.py"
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
    `T6 expected stdout 'OK'; got: ${r.stdout.slice(0, 300)}; stderr: ${r.stderr.slice(0, 400)}`,
  );
  assert.equal(r.status, 0, `T6 expected exit 0; stderr: ${r.stderr.slice(0, 400)}`);
});
