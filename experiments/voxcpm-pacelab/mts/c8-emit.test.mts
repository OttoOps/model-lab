/**
 * TDD RED - c8, angle a4-emit.
 *
 * Tests: scripts/lib/c8-emit.mts
 * (absent - all tests FAIL with TS2307 / MODULE_NOT_FOUND until the lib is written).
 *
 * Coverage:
 *   T1  - emitted rows match exact schema {audio,text,duration[,ref_audio]}
 *   T2  - audio paths are absolute (start with '/')
 *   T3  - durations are rounded to exactly 2 decimal places
 *   T4  - ref_audio fraction 0.4 +- 5 pp on 20-row train corpus
 *   T5  - ref_audio is never self-referential (row.ref_audio !== row.audio)
 *   T6  - ref_audio appears only in train rows, never in val rows
 *   T7  - is_prompt absent from all rows by default
 *   T8  - is_prompt appears when emitIsPrompt flag is set
 *   T9  - config num_iters = 3 * floor(trainRows / 4): exact cases 20, 24, 92
 *   T10 - config warmup_steps rounds to ~10% of num_iters (within 1 step)
 *   T11 - config save_interval is always 5
 *   T12 - frozen fields are byte-exact: pretrained_path, sample_rate, batch_size,
 *          lora.r, lora.alpha, lora.dropout
 *   T13 - config generator refuses outDir outside /srv/src/tts-pacelab/c8/
 *
 * All tests are CPU-only - no disk I/O beyond what the impl writes, no GPU.
 * Run: npx tsc && node --test scripts/c8-emit.test.mjs
 */
import test from 'node:test';
import assert from 'node:assert/strict';

// These imports FAIL (TS2307 / MODULE_NOT_FOUND) until c8-emit.mts is written.
import {
  buildTrainRows,
  buildValRows,
  generateConfigYaml,
  validateOutDir,
  C8_SANDBOX_ROOT,
} from './lib/c8-emit.mjs';

// ---------------------------------------------------------------------------
// Types (mirror what c8-emit.mts will export)
// ---------------------------------------------------------------------------

interface InputRow {
  audio: string;
  text: string;
  duration: number;
}

interface EmittedRow {
  audio: string;
  text: string;
  duration: number;
  ref_audio?: string;
  is_prompt?: boolean;
}

// ---------------------------------------------------------------------------
// Fixture helpers
// ---------------------------------------------------------------------------

/** Make n synthetic train-candidate rows with absolute audio paths. */
function makeTrainInput(n: number, durationBase = 22.0): InputRow[] {
  return Array.from({ length: n }, (_, i) => ({
    audio: `/srv/src/tts-pacelab/c8/data/wavs/narrator_wA${String(i).padStart(3, '0')}.wav`,
    text: `Sentence ${i} about credentialing and provider enrollment.`,
    duration: Math.round((durationBase + i * 0.1) * 100) / 100,
  }));
}

/** Make n synthetic val-candidate rows with absolute audio paths. */
function makeValInput(n: number): InputRow[] {
  return Array.from({ length: n }, (_, i) => ({
    audio: `data/narrator-ft/wavs/narrator_val_${String(i).padStart(3, '0')}.wav`,
    text: `Val sentence ${i} about NPPES taxonomy codes.`,
    duration: Math.round((10.0 + i * 0.5) * 100) / 100,
  }));
}

// Standard fixture used across most tests
const TRAIN_20 = makeTrainInput(20);
const VAL_4    = makeValInput(4);
const SEED     = 42;

// ---------------------------------------------------------------------------
// T1 - emitted rows match exact schema {audio, text, duration[, ref_audio]}
//
// The only allowed keys in an emitted row are the four schema keys.
// Any extra key is a schema violation.
// ---------------------------------------------------------------------------

test('T1: emitted rows match exact schema keys {audio,text,duration[,ref_audio]}', () => {
  const trainRows: EmittedRow[] = buildTrainRows(TRAIN_20, SEED);
  const valRows:   EmittedRow[] = buildValRows(VAL_4);

  const ALLOWED = new Set(['audio', 'text', 'duration', 'ref_audio', 'is_prompt']);

  for (const row of [...trainRows, ...valRows]) {
    // Required keys always present
    assert.ok('audio'    in row, 'row must have audio');
    assert.ok('text'     in row, 'row must have text');
    assert.ok('duration' in row, 'row must have duration');

    // No unexpected keys
    for (const key of Object.keys(row)) {
      assert.ok(
        ALLOWED.has(key),
        `unexpected key "${key}" in row ${JSON.stringify(row).slice(0, 80)}`,
      );
    }
  }
});

// ---------------------------------------------------------------------------
// T2 - audio paths are absolute (start with '/')
// ---------------------------------------------------------------------------

test('T2: all audio paths are absolute (start with /)', () => {
  const trainRows: EmittedRow[] = buildTrainRows(TRAIN_20, SEED);
  const valRows:   EmittedRow[] = buildValRows(VAL_4);

  for (const row of [...trainRows, ...valRows]) {
    assert.ok(
      row.audio.startsWith('/'),
      `audio path not absolute: "${row.audio}"`,
    );
    if (row.ref_audio !== undefined) {
      assert.ok(
        row.ref_audio.startsWith('/'),
        `ref_audio path not absolute: "${row.ref_audio}"`,
      );
    }
  }
});

// ---------------------------------------------------------------------------
// T3 - durations are rounded to exactly 2 decimal places
//
// Input rows may carry >2dp durations; the emitter must normalize them.
// Verification: JSON.stringify and check for at most 2 digits after '.'.
// ---------------------------------------------------------------------------

test('T3: durations are exactly 2 decimal places in emitted rows', () => {
  // Supply one row with >2dp duration to force rounding
  const rowsWithLongDur: InputRow[] = [
    { audio: '/srv/src/tts-pacelab/c8/data/wavs/narrator_wA000.wav',
      text: 'Test clip.', duration: 12.3456789 },
    ...TRAIN_20.slice(1),
  ];
  const emitted: EmittedRow[] = buildTrainRows(rowsWithLongDur, SEED);

  for (const row of emitted) {
    const durStr = String(row.duration);
    const dotIdx = durStr.indexOf('.');
    if (dotIdx !== -1) {
      const decimals = durStr.length - dotIdx - 1;
      assert.ok(
        decimals <= 2,
        `duration ${row.duration} has ${decimals} decimal places (max 2)`,
      );
    }
  }

  // Verify the >2dp row was rounded to 12.35
  const rounded = emitted[0].duration;
  assert.strictEqual(rounded, 12.35, `12.3456789 should round to 12.35, got ${rounded}`);
});

// ---------------------------------------------------------------------------
// T4 - ref_audio fraction 0.4 +- 5 pp on 20-row train corpus
//
// Exact fraction: 0.4 * 20 = 8 rows should carry ref_audio.
// Tolerance +-1 row (5 pp) -> [7, 9].
// ---------------------------------------------------------------------------

test('T4: ref_audio fraction is 0.4 +- 5pp on 20-row train corpus', () => {
  const trainRows: EmittedRow[] = buildTrainRows(TRAIN_20, SEED);
  const withRef = trainRows.filter(r => r.ref_audio !== undefined).length;
  const total   = trainRows.length;
  const fracLo  = 0.35;  // 7/20
  const fracHi  = 0.45;  // 9/20
  const frac    = withRef / total;
  assert.ok(
    frac >= fracLo && frac <= fracHi,
    `ref_audio fraction ${frac.toFixed(3)} (${withRef}/${total}) not in [${fracLo}, ${fracHi}]`,
  );
});

// ---------------------------------------------------------------------------
// T5 - ref_audio is never self-referential
//
// No row may have ref_audio pointing to its own audio path.
// ---------------------------------------------------------------------------

test('T5: ref_audio is never self-referential (ref_audio !== audio)', () => {
  const trainRows: EmittedRow[] = buildTrainRows(TRAIN_20, SEED);
  for (const row of trainRows) {
    if (row.ref_audio !== undefined) {
      assert.notEqual(
        row.ref_audio,
        row.audio,
        `self-referential ref_audio found in row audio="${row.audio}"`,
      );
    }
  }
});

// ---------------------------------------------------------------------------
// T6 - ref_audio appears only in train rows, never in val rows
//
// buildValRows must produce rows with no ref_audio key (not even undefined).
// ---------------------------------------------------------------------------

test('T6: val rows have no ref_audio field', () => {
  const valRows: EmittedRow[] = buildValRows(VAL_4);
  for (const row of valRows) {
    assert.ok(
      !('ref_audio' in row),
      `val row must not have ref_audio; found in row audio="${row.audio}"`,
    );
  }
});

// ---------------------------------------------------------------------------
// T7 - is_prompt absent from all rows by default (no flag passed)
// ---------------------------------------------------------------------------

test('T7: is_prompt absent from all rows by default', () => {
  const trainRows: EmittedRow[] = buildTrainRows(TRAIN_20, SEED);
  const valRows:   EmittedRow[] = buildValRows(VAL_4);
  for (const row of [...trainRows, ...valRows]) {
    assert.ok(
      !('is_prompt' in row),
      `is_prompt must be absent by default; found in row audio="${row.audio}"`,
    );
  }
});

// ---------------------------------------------------------------------------
// T8 - is_prompt appears in at least one row when emitIsPrompt flag is set
//
// When emitIsPrompt=true, the emitter creates continuation pairs.
// At minimum, some rows must carry is_prompt: true.
// ---------------------------------------------------------------------------

test('T8: is_prompt appears when emitIsPrompt=true', () => {
  const trainRows: EmittedRow[] = buildTrainRows(TRAIN_20, SEED, { emitIsPrompt: true });
  const withPrompt = trainRows.filter(r => 'is_prompt' in r && r.is_prompt === true);
  assert.ok(
    withPrompt.length > 0,
    `emitIsPrompt=true must produce at least one row with is_prompt: true; got 0`,
  );
});

// ---------------------------------------------------------------------------
// T9 - config num_iters = 3 * floor(trainRows / 4)
//
// Three cases:
//   20 rows: floor(20/4) = 5;  3*5 = 15
//   24 rows: floor(24/4) = 6;  3*6 = 18
//   92 rows: floor(92/4) = 23; 3*23 = 69
//
// Config generator accepts the data directory (for manifest paths) and
// returns the YAML string.
// ---------------------------------------------------------------------------

const C8_DATA_DIR   = `${C8_SANDBOX_ROOT}/data`;
const C8_CKPT_DIR   = `${C8_SANDBOX_ROOT}/checkpoints/lora-r16-pace`;
const C8_CONFIG_DIR = `${C8_SANDBOX_ROOT}/configs`;

function getField(yaml: string, key: string): string | undefined {
  const re = new RegExp(`^${key}:\\s*(.+)$`, 'm');
  const m = re.exec(yaml);
  return m?.[1]?.trim();
}

function getIntField(yaml: string, key: string): number {
  const v = getField(yaml, key);
  assert.ok(v !== undefined, `${key} not found in config YAML`);
  return parseInt(v, 10);
}

function getFloatField(yaml: string, key: string): number {
  const v = getField(yaml, key);
  assert.ok(v !== undefined, `${key} not found in config YAML`);
  return parseFloat(v);
}

test('T9: num_iters = 3 * floor(trainRows / 4)', () => {
  const cases: [number, number][] = [[20, 15], [24, 18], [92, 69]];
  for (const [rows, expected] of cases) {
    const yaml = generateConfigYaml(rows, C8_DATA_DIR);
    const numIters = getIntField(yaml, 'num_iters');
    assert.strictEqual(
      numIters,
      expected,
      `num_iters for ${rows} rows: expected ${expected}, got ${numIters}`,
    );
    // max_steps must equal num_iters
    const maxSteps = getIntField(yaml, 'max_steps');
    assert.strictEqual(
      maxSteps,
      expected,
      `max_steps must equal num_iters (${expected}); got ${maxSteps}`,
    );
  }
});

// ---------------------------------------------------------------------------
// T10 - config warmup_steps rounds to ~10% of num_iters (within 1 step)
//
// warmup = round(num_iters * 0.10), tolerance +-1.
//   20 rows -> num_iters=15  -> warmup = round(1.5) = 2; accept [1,3]
//   92 rows -> num_iters=69  -> warmup = round(6.9) = 7; accept [6,8]
// ---------------------------------------------------------------------------

test('T10: warmup_steps is within 1 step of 10% of num_iters', () => {
  const cases: [number, number][] = [[20, 15], [92, 69]];
  for (const [rows, numIters] of cases) {
    const yaml    = generateConfigYaml(rows, C8_DATA_DIR);
    const warmup  = getIntField(yaml, 'warmup_steps');
    const target  = Math.round(numIters * 0.10);
    assert.ok(
      Math.abs(warmup - target) <= 1,
      `warmup_steps for ${rows} rows (num_iters=${numIters}): ` +
      `expected ~${target} (+-1), got ${warmup}`,
    );
  }
});

// ---------------------------------------------------------------------------
// T11 - config save_interval is always 5
// ---------------------------------------------------------------------------

test('T11: config save_interval is 5', () => {
  for (const rows of [20, 24, 92]) {
    const yaml     = generateConfigYaml(rows, C8_DATA_DIR);
    const interval = getIntField(yaml, 'save_interval');
    assert.strictEqual(
      interval,
      5,
      `save_interval for ${rows} rows: expected 5, got ${interval}`,
    );
  }
});

// ---------------------------------------------------------------------------
// T12 - frozen fields are byte-exact
//
// Fields that must not be derived or approximated:
//   pretrained_path  - VoxCPM2 snapshot SHA (exact string)
//   sample_rate      - 16000
//   out_sample_rate  - 48000
//   batch_size       - 4
//   grad_accum_steps - 1
//   num_workers      - 4
//   max_batch_tokens - 8192
//   max_grad_norm    - 1.0
//   log_interval     - 5
//   valid_interval   - 10
//   lora.r           - 16
//   lora.alpha       - 16
//   lora.dropout     - 0.1
//   lora.enable_lm   - true
//   lora.enable_dit  - true
//   lora.enable_proj - false
//   loss/diff lambda - 1.0
//   loss/stop lambda - 1.0
//   save_path        - must start with C8_SANDBOX_ROOT
//   tensorboard      - must start with C8_SANDBOX_ROOT
// ---------------------------------------------------------------------------

const PRETRAINED_PATH =
  '~/.cache/huggingface/hub/models--openbmb--VoxCPM2/snapshots/' +
  'bffb3df5a29440629464e5e839f4d214c8714c3d';

test('T12: frozen config fields are byte-exact', () => {
  const yaml = generateConfigYaml(92, C8_DATA_DIR);

  // pretrained_path - exact SHA string
  assert.ok(
    yaml.includes(PRETRAINED_PATH),
    `pretrained_path must be exact SHA; not found in config`,
  );

  // Integer fields
  const intChecks: [string, number][] = [
    ['sample_rate',      16000],
    ['out_sample_rate',  48000],
    ['batch_size',       4],
    ['grad_accum_steps', 1],
    ['num_workers',      4],
    ['max_batch_tokens', 8192],
    ['log_interval',     5],
    ['valid_interval',   10],
  ];
  for (const [key, expected] of intChecks) {
    assert.strictEqual(
      getIntField(yaml, key),
      expected,
      `frozen field ${key}: expected ${expected}`,
    );
  }

  // Float fields
  assert.strictEqual(
    getFloatField(yaml, 'max_grad_norm'),
    1.0,
    'frozen field max_grad_norm: expected 1.0',
  );

  // LoRA fields - look for them inside the lora block
  assert.ok(yaml.includes('  r: 16'),       'lora.r must be 16');
  assert.ok(yaml.includes('  alpha: 16'),   'lora.alpha must be 16');
  assert.ok(yaml.includes('  dropout: 0.1'), 'lora.dropout must be 0.1');
  assert.ok(yaml.includes('  enable_lm: true'),  'lora.enable_lm must be true');
  assert.ok(yaml.includes('  enable_dit: true'),  'lora.enable_dit must be true');
  assert.ok(yaml.includes('  enable_proj: false'), 'lora.enable_proj must be false');

  // Lambda fields
  assert.ok(
    yaml.includes('loss/diff: 1.0') || yaml.includes("'loss/diff': 1.0"),
    'lambdas loss/diff must be 1.0',
  );
  assert.ok(
    yaml.includes('loss/stop: 1.0') || yaml.includes("'loss/stop': 1.0"),
    'lambdas loss/stop must be 1.0',
  );

  // save_path and tensorboard must be under C8_SANDBOX_ROOT
  const savePath  = getField(yaml, 'save_path');
  const tensorboard = getField(yaml, 'tensorboard');
  assert.ok(
    savePath?.startsWith(C8_SANDBOX_ROOT),
    `save_path must be under ${C8_SANDBOX_ROOT}; got "${savePath}"`,
  );
  assert.ok(
    tensorboard?.startsWith(C8_SANDBOX_ROOT),
    `tensorboard must be under ${C8_SANDBOX_ROOT}; got "${tensorboard}"`,
  );
});

// ---------------------------------------------------------------------------
// T13 - generateConfigYaml refuses outDir outside /srv/src/tts-pacelab/c8/
//
// Attempting to generate a config that would write to a path outside the
// sandbox must throw synchronously with a message referencing the sandbox root.
// ---------------------------------------------------------------------------

test('T13: generateConfigYaml throws for dataDir outside c8 sandbox', () => {
  // Various paths outside the sandbox
  const outsidePaths = [
    '/tmp/my-dataset',
    'data/narrator-ft',
    '/srv/src/model-lab/data',
    '../../data',
    '',
  ];

  for (const dataDir of outsidePaths) {
    assert.throws(
      () => generateConfigYaml(20, dataDir),
      (err: unknown) => {
        assert.ok(err instanceof Error, `expected Error for "${dataDir}"`);
        assert.match(
          err.message,
          /sandbox|tts-pacelab\/c8|outside/i,
          `error for "${dataDir}" must reference sandbox; got: "${(err as Error).message}"`,
        );
        return true;
      },
      `generateConfigYaml must throw for dataDir="${dataDir}"`,
    );
  }
});
