/**
 * TDD RED - c8, angle a3-prefix.
 *
 * Tests: scripts/lib/c8-prefix.mts
 * (absent - all tests FAIL with TS2307 / MODULE_NOT_FOUND until the lib is written).
 *
 * Coverage:
 *   T1 - known (words, duration) pairs map to expected tercile tags
 *   T2 - 60/40 prefix-coverage +-2pp overall and per tercile under fixed seed; deterministic
 *   T3 - prefix matches ^\([a-z, ]+\) at position 0 with no following space
 *   T4 - stripPacePrefix round-trips (strip(add(t,tag)) === t) and is idempotent
 *   T5 - addPacePrefix refuses to double-prefix an already-prefixed string
 *   T6 - countWords on a prefixed row uses stripped text (regression: multi-word tag)
 *
 * Tercile tags (canonical, from c8-plan.md §2 pace-prefix annotation):
 *   bottom: (speaking slowly and deliberately)
 *   middle: (measured, unhurried pace)
 *   top:    (slightly faster pace)
 *
 * All tests are CPU-only - no disk I/O, no GPU, no real recording.
 * Run: npx tsc && node --test scripts/c8-prefix.test.mjs
 */
import test from 'node:test';
import assert from 'node:assert/strict';

// These imports fail (TS2307 / MODULE_NOT_FOUND) until c8-prefix.mts is written.
import {
  tercileTag,
  addPacePrefix,
  stripPacePrefix,
  assignPrefixes,
  PACE_TAG_SLOW,
  PACE_TAG_MID,
  PACE_TAG_FAST,
} from './lib/c8-prefix.mjs';

// countWords is already implemented; T6 drives a regression fix to call
// stripPacePrefix inside countWords for multi-word pace tags.
import { countWords } from './check-pacing.mjs';

// ---------------------------------------------------------------------------
// Canonical tags (expected values; same as the exports under test)
// ---------------------------------------------------------------------------

const TAG_SLOW = '(speaking slowly and deliberately)';
const TAG_MID  = '(measured, unhurried pace)';
const TAG_FAST = '(slightly faster pace)';

// ---------------------------------------------------------------------------
// T1 - known (words, duration) pairs map to expected tercile tags
//
// Fixture: 9-row synthetic corpus, 3 per tercile.
//   wpm = words * 60 / durationSec
//   Sorted wpm: [100, 110, 120, 140, 145, 150, 170, 180, 190]
//   Tercile split at indices floor(9/3)=3 and floor(2*9/3)=6:
//     lo = wpm[3] = 140   (first of middle tercile)
//     hi = wpm[6] = 170   (first of top tercile)
//   Boundaries:
//     wpm < lo  -> (speaking slowly and deliberately)
//     lo <= wpm < hi -> (measured, unhurried pace)
//     wpm >= hi -> (slightly faster pace)
//
// Hand-computed per row:
//   words=100, d=60 -> wpm=100 < 140  -> slow
//   words=110, d=60 -> wpm=110 < 140  -> slow
//   words=120, d=60 -> wpm=120 < 140  -> slow
//   words=140, d=60 -> wpm=140 = lo   -> mid  (inclusive lower bound)
//   words=145, d=60 -> wpm=145        -> mid
//   words=150, d=60 -> wpm=150        -> mid
//   words=170, d=60 -> wpm=170 = hi   -> fast (inclusive at hi)
//   words=180, d=60 -> wpm=180        -> fast
//   words=190, d=60 -> wpm=190        -> fast
// ---------------------------------------------------------------------------

const FIXTURE_LO = 140;   // first wpm of middle tercile
const FIXTURE_HI = 170;   // first wpm of top tercile

test('T1: known (words, duration) pairs map to expected tercile tags', () => {
  // bottom tercile: wpm < 140
  assert.equal(tercileTag(100,  60, FIXTURE_LO, FIXTURE_HI), TAG_SLOW,
    '100 wpm should be slow');
  assert.equal(tercileTag(110,  60, FIXTURE_LO, FIXTURE_HI), TAG_SLOW,
    '110 wpm should be slow');
  assert.equal(tercileTag(120,  60, FIXTURE_LO, FIXTURE_HI), TAG_SLOW,
    '120 wpm should be slow');

  // middle tercile: 140 <= wpm < 170
  assert.equal(tercileTag(140, 60, FIXTURE_LO, FIXTURE_HI), TAG_MID,
    '140 wpm (= lo) should be mid');
  assert.equal(tercileTag(145, 60, FIXTURE_LO, FIXTURE_HI), TAG_MID,
    '145 wpm should be mid');
  assert.equal(tercileTag(150, 60, FIXTURE_LO, FIXTURE_HI), TAG_MID,
    '150 wpm should be mid');

  // top tercile: wpm >= 170
  assert.equal(tercileTag(170, 60, FIXTURE_LO, FIXTURE_HI), TAG_FAST,
    '170 wpm (= hi) should be fast');
  assert.equal(tercileTag(180, 60, FIXTURE_LO, FIXTURE_HI), TAG_FAST,
    '180 wpm should be fast');
  assert.equal(tercileTag(190, 60, FIXTURE_LO, FIXTURE_HI), TAG_FAST,
    '190 wpm should be fast');

  // Boundary contract: lo is inclusive to mid; hi is inclusive to fast.
  // A value just below lo is slow; a value just below hi is mid.
  assert.equal(tercileTag(FIXTURE_LO - 1, 60, FIXTURE_LO, FIXTURE_HI), TAG_SLOW,
    'wpm just below lo must be slow');
  assert.equal(tercileTag(FIXTURE_HI - 1, 60, FIXTURE_LO, FIXTURE_HI), TAG_MID,
    'wpm just below hi must be mid');

  // Exported constants must match the canonical strings.
  assert.equal(PACE_TAG_SLOW, TAG_SLOW);
  assert.equal(PACE_TAG_MID,  TAG_MID);
  assert.equal(PACE_TAG_FAST, TAG_FAST);
});

// ---------------------------------------------------------------------------
// T2 - 60/40 prefix-coverage +-2pp overall and per tercile under fixed seed
//
// Fixture: 90 rows, 30 per tercile.
//   Tercile assignment uses tercileTag with FIXTURE_LO/HI above.
//
// Expected per tercile: floor(30 * 0.60) = 18 prefixed rows (60% exactly).
// Expected overall:     3 * 18 = 54 prefixed of 90 (60% exactly).
//
// +-2pp tolerance: prefixed / total in [0.58, 0.62].
//   Per tercile:  prefixedN / 30 in [0.58, 0.62]
//                 => integer range floor(0.58*30)=17 to ceil(0.62*30)=19.
//   Overall:      prefixedN / 90 in [0.58, 0.62]
//                 => integer range floor(0.58*90)=52 to ceil(0.62*90)=56.
//
// Determinism: calling with the same seed and rows produces the same split.
// ---------------------------------------------------------------------------

const FIXTURE_SEED = 42;

function makeFixtureRows() {
  // 90 rows with a pre-assigned wpm for key extraction.
  const rows: Array<{ id: number; wpm: number }> = [];
  for (let i = 0; i < 30; i++) rows.push({ id: i,      wpm: 100 + i });      // slow
  for (let i = 0; i < 30; i++) rows.push({ id: 30 + i, wpm: 140 + i * 0.5 }); // mid
  for (let i = 0; i < 30; i++) rows.push({ id: 60 + i, wpm: 170 + i * 0.5 }); // fast
  return rows;
}

function fixtureKey(row: { id: number; wpm: number }): string {
  return tercileTag(row.wpm, 60, FIXTURE_LO, FIXTURE_HI);
}

test('T2: 60/40 prefix-coverage +-2pp overall under fixed seed', () => {
  const rows = makeFixtureRows();
  const { prefixed } = assignPrefixes(rows, FIXTURE_SEED, fixtureKey);

  const n = rows.length;          // 90
  const lo = Math.floor(0.58 * n); // 52
  const hi = Math.ceil(0.62 * n);  // 56
  assert.ok(
    prefixed.length >= lo && prefixed.length <= hi,
    `overall prefixed=${prefixed.length}/${n} (${(prefixed.length/n*100).toFixed(1)}%) not in [${lo},${hi}]`,
  );
  assert.equal(
    prefixed.length + (rows.length - prefixed.length),
    rows.length,
    'prefixed + bare must equal total rows',
  );
});

test('T2b: 60/40 prefix-coverage +-2pp per tercile under fixed seed', () => {
  const rows = makeFixtureRows();
  const { prefixed } = assignPrefixes(rows, FIXTURE_SEED, fixtureKey);
  const prefixedSet = new Set(prefixed.map(r => r.id));

  for (const tag of [TAG_SLOW, TAG_MID, TAG_FAST]) {
    const inTercile   = rows.filter(r => fixtureKey(r) === tag);
    const prefixedN   = inTercile.filter(r => prefixedSet.has(r.id)).length;
    const n           = inTercile.length;                     // 30
    const lo          = Math.floor(0.58 * n);                 // 17
    const hi          = Math.ceil(0.62 * n);                  // 19
    assert.ok(
      prefixedN >= lo && prefixedN <= hi,
      `tercile "${tag}": prefixed=${prefixedN}/${n} (${(prefixedN/n*100).toFixed(1)}%) not in [${lo},${hi}]`,
    );
  }
});

test('T2c: assignPrefixes is deterministic under the same seed', () => {
  const rows = makeFixtureRows();
  const { prefixed: p1, bare: b1 } = assignPrefixes(rows, FIXTURE_SEED, fixtureKey);
  const { prefixed: p2, bare: b2 } = assignPrefixes(rows, FIXTURE_SEED, fixtureKey);
  assert.deepStrictEqual(
    p2.map(r => r.id),
    p1.map(r => r.id),
    'same seed must produce the same prefixed set',
  );
  assert.deepStrictEqual(
    b2.map(r => r.id),
    b1.map(r => r.id),
    'same seed must produce the same bare set',
  );
});

// ---------------------------------------------------------------------------
// T3 - prefix matches ^\([a-z, ]+\) at position 0 with no following space
//
// Per c8-plan §2 (pace-prefix annotation): "parenthesized tag prepended at
// position 0 of the text field, immediately followed by the transcript
// (no space, matching #303's `(...)xxxxx`)".
//
// Verification regex from c8-plan check 4: ^\([a-z, ]+\)
//
// Tested with all three canonical tags.
// ---------------------------------------------------------------------------

test('T3: prefix matches ^\\([a-z, ]+\\) at position 0 with no following space', () => {
  const text = 'Hello world.';
  const PACE_PREFIX_RE = /^\([a-z, ]+\)/;

  for (const tag of [TAG_SLOW, TAG_MID, TAG_FAST]) {
    const prefixed = addPacePrefix(text, tag);

    // (1) starts with the tag at position 0
    assert.ok(
      prefixed.startsWith(tag),
      `prefixed text must start with tag "${tag}"; got "${prefixed.slice(0, 40)}"`,
    );

    // (2) prefix content matches ^\([a-z, ]+\)
    assert.match(
      prefixed,
      PACE_PREFIX_RE,
      `prefixed text must match ${PACE_PREFIX_RE}; got "${prefixed.slice(0, 60)}"`,
    );

    // (3) character immediately after the closing ) is NOT a space
    const afterTag = prefixed.slice(tag.length);
    assert.ok(
      afterTag.length > 0,
      `text must follow the tag (got only the tag, nothing after)`,
    );
    assert.notEqual(
      afterTag[0],
      ' ',
      `no space allowed between closing ) and text; got "${prefixed.slice(0, 60)}"`,
    );

    // (4) the text immediately follows the tag verbatim
    assert.equal(
      afterTag,
      text,
      `text must follow tag immediately without modification; got "${afterTag}"`,
    );
  }
});

// ---------------------------------------------------------------------------
// T4 - stripPacePrefix round-trips and is idempotent
//
// strip(add(text, tag)) === text          (round-trip)
// strip(strip(add(text, tag))) === text   (idempotent strip)
// strip(text) === text                    (identity on unprefixed text)
// strip('') === ''                        (empty string safe)
// ---------------------------------------------------------------------------

test('T4: stripPacePrefix round-trips and is idempotent', () => {
  const text = 'Bill rates for the HCPF cycle.';

  for (const tag of [TAG_SLOW, TAG_MID, TAG_FAST]) {
    const prefixed = addPacePrefix(text, tag);

    // round-trip
    assert.equal(
      stripPacePrefix(prefixed),
      text,
      `strip(add("${text}", "${tag}")) must equal original`,
    );

    // idempotent: stripping twice is the same as stripping once
    assert.equal(
      stripPacePrefix(stripPacePrefix(prefixed)),
      text,
      `strip(strip(add(text, tag))) must equal strip(add(text, tag))`,
    );
  }

  // identity on text that has no prefix
  assert.equal(stripPacePrefix(text), text, 'strip must be identity on unprefixed text');
  assert.equal(stripPacePrefix(''), '',      'strip must be identity on empty string');

  // identity on text starting with a round-bracket char that is not a tag
  const openParen = '(A) is a provider taxonomy code.';
  assert.equal(
    stripPacePrefix(openParen),
    openParen,
    'strip must not alter text whose leading paren content contains uppercase',
  );
});

// ---------------------------------------------------------------------------
// T5 - addPacePrefix refuses to double-prefix an already-prefixed string
//
// Calling addPacePrefix on a string that already starts with a pace prefix
// must throw an error (not silently produce a nested prefix).
// The error message must reference the existing prefix.
// ---------------------------------------------------------------------------

test('T5: addPacePrefix throws when text already carries a pace prefix', () => {
  const prefixedOnce = addPacePrefix('Hello world.', TAG_SLOW);

  assert.throws(
    () => addPacePrefix(prefixedOnce, TAG_FAST),
    (err: unknown) => {
      assert.ok(err instanceof Error, `expected Error, got ${typeof err}`);
      // Error message must identify the problem (prefix already present).
      assert.match(
        err.message,
        /prefix|already|double/i,
        `error message must mention prefix/already/double; got: "${err.message}"`,
      );
      return true;
    },
    'addPacePrefix(alreadyPrefixed, tag) must throw',
  );

  // Also refuses same tag applied again.
  assert.throws(
    () => addPacePrefix(prefixedOnce, TAG_SLOW),
    /prefix|already|double/i,
    'addPacePrefix must throw even when the same tag is re-applied',
  );
});

// ---------------------------------------------------------------------------
// T6 - countWords on a prefixed row uses stripped text (regression)
//
// When a training row's `say` field carries a multi-word pace tag, the current
// countWords implementation does NOT strip it - it splits on whitespace and
// counts the tag words as spoken words.
//
// Example: '(measured, unhurried pace)Hello world'
//   Without stripping: ['(measured,', 'unhurried', 'pace)Hello', 'world'] = 4
//   With stripping:    ['Hello', 'world'] = 2
//
// The fix (green phase): countWords must call stripPacePrefix before splitting.
// This test drives that change.
// ---------------------------------------------------------------------------

test('T6: countWords on a prefixed row uses stripped text (regression)', () => {
  // Multi-word tag split by spaces makes the bug visible.
  const prefixedSay = `${TAG_MID}Hello world`;
  // TAG_MID = '(measured, unhurried pace)' -> WITHOUT stripping:
  //   split: ['(measured,', 'unhurried', 'pace)Hello', 'world'] = 4 tokens
  // WITH stripping: ['Hello', 'world'] = 2 words.
  assert.equal(
    countWords(prefixedSay),
    2,
    `countWords must strip the pace prefix before counting; ` +
    `"${prefixedSay}" has 2 spoken words but countWords returned wrong count`,
  );

  // Single-word tag also handled cleanly (no off-by-one via attached first word).
  // '(slow)one two three' attaches prefix to 'one' without space ->
  //   naive split: ['(slow)one', 'two', 'three'] = 3, which happens to be correct
  //   but only by coincidence. After the fix the count is still correct.
  assert.equal(
    countWords('(slow)one two three'),
    3,
    'single-word tag: countWords must still return 3 for 3 spoken words',
  );

  // Cross-check: the stripped version gives the same result as non-prefixed.
  assert.equal(
    countWords('Hello world'),
    countWords(prefixedSay),
    'prefixed and non-prefixed versions of the same text must give the same word count',
  );
});
