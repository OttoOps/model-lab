/**
 * c8-emit.mts - Train/val JSONL emitter + trainer config generator for c8.
 *
 * buildTrainRows  - assign ref_audio (40%) + optional is_prompt to train rows
 * buildValRows    - copy val rows, no ref_audio / is_prompt
 * generateConfigYaml - emit voxcpm2 trainer YAML with step budget derived from
 *                      actual train-row count so epoch arithmetic never drifts
 * validateOutDir  - assert a path is under the c8 sandbox
 */

// Sandbox: all output paths must live under this prefix.
export const C8_SANDBOX_ROOT = '/srv/src/tts-pacelab/c8';

export interface InputRow {
  audio: string;
  text: string;
  duration: number;
}

export interface EmittedRow {
  audio: string;
  text: string;
  duration: number;
  ref_audio?: string;
  is_prompt?: boolean;
}

export interface EmitOpts {
  seed?: number;
  emitIsPrompt?: boolean;
}

// ---------------------------------------------------------------------------
// Seeded PRNG (mulberry32 - fast, reproducible, no deps)
// ---------------------------------------------------------------------------

function mulberry32(seed: number): () => number {
  let s = seed >>> 0;
  return (): number => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) >>> 0;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Fisher-Yates shuffle using the given RNG; returns a new index array.
function shuffledIndices(n: number, rng: () => number): number[] {
  const arr: number[] = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j]!;
    arr[j] = tmp!;
  }
  return arr;
}

// ---------------------------------------------------------------------------
// buildTrainRows
// ---------------------------------------------------------------------------

/**
 * Assign ref_audio (~40%) and optionally is_prompt to train rows.
 * - Durations are normalised to exactly 2 decimal places.
 * - ref_audio is never self-referential.
 * - is_prompt is absent unless opts.emitIsPrompt is true.
 */
export function buildTrainRows(
  rows: InputRow[],
  seed: number,
  opts?: EmitOpts,
): EmittedRow[] {
  const rng = mulberry32(seed);
  const n = rows.length;

  // Base rows - round durations, no extra keys yet.
  const emitted: EmittedRow[] = rows.map(r => ({
    audio: r.audio,
    text: r.text,
    duration: Math.round(r.duration * 100) / 100,
  }));

  // Select exactly floor(n * 0.4) rows for ref_audio via seeded shuffle.
  const numRef = Math.floor(n * 0.4);
  const order = shuffledIndices(n, rng);
  const refRecipients = new Set(order.slice(0, numRef));

  // Assign a non-self ref_audio audio path to each selected row.
  for (const idx of refRecipients) {
    let refIdx: number;
    do {
      refIdx = Math.floor(rng() * n);
    } while (refIdx === idx);
    emitted[idx] = { ...emitted[idx], ref_audio: rows[refIdx]!.audio };
  }

  // When emitIsPrompt is set, mark even-indexed rows as prompt context rows.
  if (opts?.emitIsPrompt === true) {
    for (let i = 0; i < n; i += 2) {
      emitted[i] = { ...emitted[i], is_prompt: true };
    }
  }

  return emitted;
}

// ---------------------------------------------------------------------------
// buildValRows
// ---------------------------------------------------------------------------

/**
 * Copy val rows with normalised durations; no ref_audio or is_prompt keys.
 */
export function buildValRows(rows: InputRow[]): EmittedRow[] {
  return rows.map(r => ({
    audio: r.audio,
    text: r.text,
    duration: Math.round(r.duration * 100) / 100,
  }));
}

// ---------------------------------------------------------------------------
// validateOutDir
// ---------------------------------------------------------------------------

/**
 * Assert that outDir is under sandboxRoot (default: C8_SANDBOX_ROOT).
 * Throws with a message matching /sandbox|tts-pacelab\/c8|outside/i.
 */
export function validateOutDir(
  outDir: string,
  sandboxRoot: string = C8_SANDBOX_ROOT,
): void {
  const norm: string = outDir.startsWith('/') ? outDir : '';
  const ok =
    norm === sandboxRoot ||
    norm.startsWith(sandboxRoot + '/');
  if (!ok) {
    throw new Error(
      `dataDir must be under the c8 sandbox (${sandboxRoot}); ` +
      `"${outDir}" is outside the sandbox`,
    );
  }
}

// ---------------------------------------------------------------------------
// generateConfigYaml
// ---------------------------------------------------------------------------

const PRETRAINED_PATH =
  '~/.cache/huggingface/hub/models--openbmb--VoxCPM2/snapshots/' +
  'bffb3df5a29440629464e5e839f4d214c8714c3d';

/**
 * Generate a voxcpm2 trainer config YAML string.
 *
 * numTrainRows - actual emitted train row count; drives num_iters so epoch
 *               arithmetic is anchored to the real corpus size.
 * dataDir      - absolute path to the data directory (must be under C8_SANDBOX_ROOT).
 *
 * Formula: num_iters = max_steps = 3 * floor(numTrainRows / 4)
 *          warmup_steps = round(num_iters * 0.10)
 *          save_interval = 5  (always)
 */
export function generateConfigYaml(
  numTrainRows: number,
  dataDir: string,
): string {
  validateOutDir(dataDir);

  const numIters = 3 * Math.floor(numTrainRows / 4);
  const warmupSteps = Math.round(numIters * 0.10);

  const savePath = `${C8_SANDBOX_ROOT}/checkpoints/lora-r16-pace`;
  const tensorboard = `${C8_SANDBOX_ROOT}/tb`;

  const lines: string[] = [
    `pretrained_path: ${PRETRAINED_PATH}`,
    `sample_rate: 16000`,
    `out_sample_rate: 48000`,
    `batch_size: 4`,
    `grad_accum_steps: 1`,
    `num_workers: 4`,
    `max_batch_tokens: 8192`,
    `max_grad_norm: 1.0`,
    `log_interval: 5`,
    `valid_interval: 10`,
    `num_iters: ${numIters}`,
    `max_steps: ${numIters}`,
    `warmup_steps: ${warmupSteps}`,
    `save_interval: 5`,
    `save_path: ${savePath}`,
    `tensorboard: ${tensorboard}`,
    `train_manifest: ${dataDir}/train.jsonl`,
    `val_manifest: ${dataDir}/val.jsonl`,
    `lora:`,
    `  r: 16`,
    `  alpha: 16`,
    `  dropout: 0.1`,
    `  enable_lm: true`,
    `  enable_dit: true`,
    `  enable_proj: false`,
    `lambdas:`,
    `  'loss/diff': 1.0`,
    `  'loss/stop': 1.0`,
  ];

  return lines.join('\n') + '\n';
}
