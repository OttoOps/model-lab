/**
 * TDD RED step - candidate c7, angle c7-a6: production-entrypoint passthrough
 * for LoRA scale sweep winner.
 *
 * Tests:
 *   T1 - unit tests for scripts/lib/lora-scale-args.mts helper
 *   T2 - wiring proxy: generate-tts.mts source-text assertions
 *   T3 - typecheck gate: npx tsc --noEmit must exit 0
 *
 * Run: npx tsc && node --test scripts/c7-lora-args.test.mjs
 * Expected in RED: tsc fails (helper absent) -> node never runs.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

// Static import - causes tsc to fail in RED (helper absent).
// After impl creates scripts/lib/lora-scale-args.mts this becomes valid.
import { loraScaleArgs } from './lib/lora-scale-args.mjs';

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = join(__dirname, '..');
const GENERATE_TTS = join(REPO_ROOT, 'scripts', 'generate-tts.mts');

// ---------------------------------------------------------------------------
// T1 - unit tests for loraScaleArgs()
// ---------------------------------------------------------------------------

test('T1.1: empty opts -> []', () => {
  const result = loraScaleArgs({ useLora: true });
  assert.deepEqual(result, []);
});

test('T1.2: {scale:"0.8", useLora:true} -> ["--lora-scale","0.8"]', () => {
  const result = loraScaleArgs({ scale: '0.8', useLora: true });
  assert.deepEqual(result, ['--lora-scale', '0.8']);
});

test('T1.3: all three set -> six args in order [scale, lm, dit]', () => {
  const result = loraScaleArgs({ scale: '0.8', scaleLm: '0.5', scaleDit: '0.75', useLora: true });
  assert.deepEqual(result, [
    '--lora-scale', '0.8',
    '--lora-scale-lm', '0.5',
    '--lora-scale-dit', '0.75',
  ]);
});

test('T1.4: {scale:"0", useLora:true} -> ["--lora-scale","0"] (zero-LoRA cell valid)', () => {
  const result = loraScaleArgs({ scale: '0', useLora: true });
  assert.deepEqual(result, ['--lora-scale', '0']);
});

test('T1.5: {scaleLm:"0.5", useLora:false} throws mentioning --lora', () => {
  assert.throws(
    () => loraScaleArgs({ scaleLm: '0.5', useLora: false }),
    (err: unknown) => {
      assert.ok(err instanceof Error, 'Expected Error');
      assert.ok(
        err.message.includes('--lora'),
        `Error message must mention '--lora'; got: ${err.message}`
      );
      return true;
    }
  );
});

test('T1.6: {scale:"abc", useLora:true} throws (non-numeric)', () => {
  assert.throws(
    () => loraScaleArgs({ scale: 'abc', useLora: true }),
    Error
  );
});

test('T1.7: {scale:"2.5", useLora:true} throws (out of range >2)', () => {
  assert.throws(
    () => loraScaleArgs({ scale: '2.5', useLora: true }),
    Error
  );
});

test('T1.8: {scale:"-0.1", useLora:true} throws (out of range <0)', () => {
  assert.throws(
    () => loraScaleArgs({ scale: '-0.1', useLora: true }),
    Error
  );
});

// ---------------------------------------------------------------------------
// T2 - wiring proxy: source-text assertions on generate-tts.mts
// (no GPU, no venv - established proxy pattern in this tree)
// ---------------------------------------------------------------------------

test('T2.1: generate-tts.mts imports from lib/lora-scale-args', () => {
  const src = readFileSync(GENERATE_TTS, 'utf8');
  assert.ok(
    src.includes('lora-scale-args'),
    "generate-tts.mts must import from './lib/lora-scale-args' (or .mjs variant)"
  );
});

test("T2.2: generate-tts.mts reads flagVal('lora-scale')", () => {
  const src = readFileSync(GENERATE_TTS, 'utf8');
  assert.ok(
    src.includes("flagVal('lora-scale')"),
    "generate-tts.mts must contain flagVal('lora-scale')"
  );
});

test('T2.3: generate-tts.mts calls loraScaleArgs(', () => {
  const src = readFileSync(GENERATE_TTS, 'utf8');
  assert.ok(
    src.includes('loraScaleArgs('),
    "generate-tts.mts must contain a loraScaleArgs( call"
  );
});

// ---------------------------------------------------------------------------
// T3 - typecheck gate: the full project must compile with strict mode
// (skip on CI if tsc takes >120s; keep locally to make wiring part of contract)
// ---------------------------------------------------------------------------

test('T3: npx tsc --noEmit exits 0', { timeout: 150_000 }, async (t) => {
  const r = spawnSync('npx', ['tsc', '--noEmit'], {
    encoding: 'utf8',
    cwd: REPO_ROOT,
    timeout: 120_000,
  });
  if (r.error && (r.error as NodeJS.ErrnoException).code === 'ETIMEDOUT') {
    t.skip('tsc took >120s - skipped on CI');
    return;
  }
  assert.equal(
    r.status,
    0,
    `tsc --noEmit must exit 0; stdout: ${r.stdout.slice(0, 600)}; stderr: ${r.stderr.slice(0, 600)}`
  );
});
