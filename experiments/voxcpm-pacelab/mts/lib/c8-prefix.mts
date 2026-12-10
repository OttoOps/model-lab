/**
 * c8-prefix.mts - Pace-prefix annotation utilities for c8 training-data prep.
 *
 * Canonical tercile tags (from c8-plan.md §2 pace-prefix annotation):
 *   bottom: (speaking slowly and deliberately)
 *   middle: (measured, unhurried pace)
 *   top:    (slightly faster pace)
 *
 * Convention (matching upstream #303 position-0 text-prepend):
 *   addPacePrefix prepends the tag directly to the text with NO space between
 *   the closing paren and the first character of the transcript.
 *
 * No fs, no child_process, no GPU, no side effects.
 */

// ---------------------------------------------------------------------------
// Canonical tag strings
// ---------------------------------------------------------------------------

export const PACE_TAG_SLOW = '(speaking slowly and deliberately)';
export const PACE_TAG_MID  = '(measured, unhurried pace)';
export const PACE_TAG_FAST = '(slightly faster pace)';

// Regex that matches any pace prefix: lowercase letters, commas, spaces only.
// Anchored at position 0 so it cannot match an interior paren group.
// Does NOT match leading parens whose content contains uppercase letters
// (e.g. "(A) provider code" is left untouched).
const PACE_PREFIX_RE = /^\([a-z, ]+\)/;

// ---------------------------------------------------------------------------
// tercileTag
// ---------------------------------------------------------------------------

/**
 * Return the canonical pace-prefix tag for a clip given its word count,
 * duration, and pre-computed tercile boundaries.
 *
 * wpm = words * 60 / durationSec
 *   wpm < lo         -> PACE_TAG_SLOW
 *   lo <= wpm < hi   -> PACE_TAG_MID
 *   wpm >= hi        -> PACE_TAG_FAST
 *
 * The caller computes lo/hi from the sorted wpm distribution of the full
 * corpus (indices floor(n/3) and floor(2n/3)).
 */
export function tercileTag(
  words: number,
  durationSec: number,
  lo: number,
  hi: number,
): string {
  const wpm = (words * 60) / durationSec;
  if (wpm < lo)  return PACE_TAG_SLOW;
  if (wpm < hi)  return PACE_TAG_MID;
  return PACE_TAG_FAST;
}

// ---------------------------------------------------------------------------
// addPacePrefix / stripPacePrefix
// ---------------------------------------------------------------------------

/**
 * Prepend a pace tag to text at position 0 with no intervening space.
 *
 * Throws if text already carries a pace prefix (double-prefix guard).
 */
export function addPacePrefix(text: string, tag: string): string {
  if (PACE_PREFIX_RE.test(text)) {
    throw new Error(
      `Text already carries a pace prefix; double-prefix not allowed. ` +
      `Existing prefix: "${text.match(PACE_PREFIX_RE)![0]}"`,
    );
  }
  return tag + text;
}

/**
 * Remove a leading pace prefix from text, if present.
 *
 * Only strips if the opening-paren content matches [a-z, ]+ (lowercase
 * letters, commas, spaces). A leading "(A) ..." is returned unchanged.
 * Idempotent: strip(strip(x)) === strip(x).
 */
export function stripPacePrefix(text: string): string {
  return text.replace(PACE_PREFIX_RE, '');
}

// ---------------------------------------------------------------------------
// assignPrefixes
// ---------------------------------------------------------------------------

/**
 * Mulberry32 seeded PRNG.
 * Returns a function that yields float64 values in [0, 1).
 */
function mulberry32(seed: number): () => number {
  let s = seed >>> 0;
  return function (): number {
    s = (s + 0x6D2B79F5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Fisher-Yates shuffle on a copy of arr using the provided RNG. */
function shuffleCopy<T>(arr: T[], rng: () => number): T[] {
  const result = arr.slice();
  for (let i = result.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = result[i];
    result[i] = result[j];
    result[j] = tmp;
  }
  return result;
}

/**
 * Stratified 60 / 40 split across tercile groups.
 *
 * For each group identified by keyFn, floor(n * 0.60) rows are chosen
 * as prefixed; the rest are bare. Selection is random under the given seed
 * (deterministic: same seed + same rows always produces the same split).
 *
 * Groups are processed in sorted key order so the RNG sequence is stable
 * regardless of Map insertion order.
 */
export function assignPrefixes<T>(
  rows: T[],
  seed: number,
  keyFn: (row: T) => string,
): { prefixed: T[]; bare: T[] } {
  const rng = mulberry32(seed);

  // Group by key
  const groups = new Map<string, T[]>();
  for (const row of rows) {
    const k = keyFn(row);
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k)!.push(row);
  }

  // Sort keys for deterministic RNG sequence
  const sortedKeys = [...groups.keys()].sort();

  const prefixed: T[] = [];
  const bare: T[] = [];

  for (const key of sortedKeys) {
    const group = groups.get(key)!;
    const shuffled = shuffleCopy(group, rng);
    const nPrefixed = Math.floor(shuffled.length * 0.60);
    for (let i = 0; i < nPrefixed; i++) prefixed.push(shuffled[i]);
    for (let i = nPrefixed; i < shuffled.length; i++) bare.push(shuffled[i]);
  }

  return { prefixed, bare };
}
