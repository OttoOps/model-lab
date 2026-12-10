/**
 * TDD RED - c8, angle a1-anchor.
 *
 * Tests: scripts/lib/c8-anchor.mts
 * (absent - all tests FAIL with TS2307 / MODULE_NOT_FOUND until the lib is written).
 *
 * Coverage:
 *   T1 - xcorrOffset recovers known sample offsets to <=1 sample; peak >= 0.99
 *   T2 - qcOffsets: happy path (all-good -> ok:true)
 *   T3 - qcOffsets: peak < 0.99 fires QC (ok:false, error names the clip)
 *   T4 - qcOffsets: out-of-order offsets fire QC (ok:false)
 *   T5 - stitchTimeline: hand-computed word count == 6 and articWpm == 240.0
 *
 * CPU, fixture buffers only - no soundfile, no disk I/O, no GPU.
 * Run: npx tsc && node --test scripts/c8-anchor.test.mjs
 */
import test from 'node:test';
import assert from 'node:assert/strict';

// These imports drive TS2307 / MODULE_NOT_FOUND until c8-anchor.mts is written.
import {
  xcorrOffset,
  qcOffsets,
  stitchTimeline,
  type XcorrResult,
  type ClipAlign,
} from './lib/c8-anchor.mjs';

// articWpm exists - used to compute the expected value from the stitched timeline.
import { articWpm } from './lib/c7-metrics.mjs';

// ---------------------------------------------------------------------------
// Deterministic pseudo-random source generator (LCG)
//
// Produces white-noise-like audio: each sample is uniform in [-1, 1].
// The high autocorrelation decorrelation makes xcorr peaks sharp.
// ---------------------------------------------------------------------------

function makeLcgNoise(n: number, seed = 0x4d5a3c1b): Float32Array {
  let s = seed >>> 0;
  const buf = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    buf[i] = (s / 0x80000000) - 1.0; // uniform [-1, 1]
  }
  return buf;
}

// ---------------------------------------------------------------------------
// T1 - xcorrOffset recovers known sample offsets to <= 1 sample.
//
// Source: 3200 samples (0.2 s at 16 kHz) of LCG noise.
// Three non-overlapping clips cut from known positions:
//   clip0: samples [200..600)  -> offset = 200, len = 400
//   clip1: samples [1200..1700) -> offset = 1200, len = 500
//   clip2: samples [2600..3000) -> offset = 2600, len = 400
//
// Expected: xcorrOffset returns offset within +/-1 sample AND peak >= 0.99
// for each exact slice (the clip IS the source at that position).
// ---------------------------------------------------------------------------

test('T1: xcorrOffset recovers known sample offsets to <=1 sample; peak >= 0.99 for exact clips', () => {
  const SR = 16_000;
  const source = makeLcgNoise(3_200, 0x4d5a3c1b);

  const cases: Array<{ offset: number; len: number }> = [
    { offset: 200,  len: 400 },
    { offset: 1200, len: 500 },
    { offset: 2600, len: 400 },
  ];

  for (const { offset, len } of cases) {
    const clip = source.slice(offset, offset + len);
    const result = xcorrOffset(source, clip);

    assert.ok(
      Math.abs(result.offset - offset) <= 1,
      `clip at true offset ${offset}: recovered ${result.offset} (|delta|=${Math.abs(result.offset - offset)} > 1)`,
    );
    assert.ok(
      result.peak >= 0.99,
      `clip at true offset ${offset}: expected peak >= 0.99 for exact match, got ${result.peak}`,
    );
  }

  // Verify SR is not needed by xcorrOffset (it works on samples, not seconds).
  void SR; // intentional: SR is a label for the fixture comment only.
});

// ---------------------------------------------------------------------------
// T2 - qcOffsets: happy path - all peaks >= 0.99 and offsets strictly
// increasing -> ok:true, errors empty.
// ---------------------------------------------------------------------------

test('T2: qcOffsets returns ok:true when all peaks >= 0.99 and offsets strictly increasing', () => {
  const results: XcorrResult[] = [
    { clipId: 'narrator_000', offset: 0,    peak: 0.999 },
    { clipId: 'narrator_001', offset: 1600, peak: 0.998 },
    { clipId: 'narrator_002', offset: 5200, peak: 0.995 },
    { clipId: 'narrator_003', offset: 9000, peak: 1.000 },
  ];

  const qc = qcOffsets(results);

  assert.equal(
    qc.ok,
    true,
    `expected ok:true for valid results; errors: ${JSON.stringify(qc.errors)}`,
  );
  assert.equal(
    qc.errors.length,
    0,
    `expected no errors; got: ${JSON.stringify(qc.errors)}`,
  );
});

// ---------------------------------------------------------------------------
// T3 - qcOffsets: corrupted clip (peak < 0.99) -> ok:false.
//
// The second entry has peak = 0.85. qcOffsets must fire and the error message
// must identify the failing clip by clipId or peak value.
// ---------------------------------------------------------------------------

test('T3: qcOffsets rejects when any clip has peak < 0.99', () => {
  const results: XcorrResult[] = [
    { clipId: 'narrator_000', offset: 0,    peak: 0.999 },
    { clipId: 'narrator_001', offset: 1600, peak: 0.850 }, // below threshold
    { clipId: 'narrator_002', offset: 5200, peak: 0.997 },
  ];

  const qc = qcOffsets(results);

  assert.equal(qc.ok, false, 'expected ok:false for peak 0.85');
  assert.ok(
    qc.errors.length >= 1,
    'expected at least one error entry',
  );
  // Error must identify the offending clip or value so the caller can diagnose.
  const combined = qc.errors.join(' ');
  assert.ok(
    /peak|0\.85|narrator_001/i.test(combined),
    `expected error mentioning peak threshold or narrator_001; got: ${combined}`,
  );
});

// ---------------------------------------------------------------------------
// T4 - qcOffsets: out-of-order offsets -> ok:false.
//
// The third entry has offset 2000 < second entry's offset 5000 - the clip
// ordering is violated. qcOffsets must detect the non-strictly-increasing
// sequence and reject.
// ---------------------------------------------------------------------------

test('T4: qcOffsets rejects when offsets are not strictly increasing', () => {
  const results: XcorrResult[] = [
    { clipId: 'narrator_000', offset: 0,    peak: 0.999 },
    { clipId: 'narrator_001', offset: 5000, peak: 0.998 },
    { clipId: 'narrator_002', offset: 2000, peak: 0.997 }, // out of order
  ];

  const qc = qcOffsets(results);

  assert.equal(qc.ok, false, 'expected ok:false for out-of-order offsets');
  assert.ok(
    qc.errors.length >= 1,
    'expected at least one error entry',
  );
  const combined = qc.errors.join(' ');
  assert.ok(
    /order|offset|increas|monoton/i.test(combined),
    `expected error about non-increasing offsets; got: ${combined}`,
  );
});

// ---------------------------------------------------------------------------
// T5 - stitchTimeline: hand-computed word count == 6 and articWpm == 240.0.
//
// Fixture clips at source offsets (samples, SR=16000):
//   clip0: offset = 1600  (= 0.10 s)
//   clip1: offset = 19200 (= 1.20 s)
//   clip2: offset = 35200 (= 2.20 s)
//
// Clip-local word timestamps (all words are exactly 0.25 s of phonation):
//   clip0: [{word:'one',   start:0.00, end:0.25}, {word:'two',   start:0.25, end:0.50}]
//   clip1: [{word:'three', start:0.00, end:0.25}, {word:'four',  start:0.25, end:0.50},
//            {word:'five',  start:0.50, end:0.75}]
//   clip2: [{word:'six',   start:0.00, end:0.25}]
//
// Hand-computed from source-level timestamps:
//   Each (end-start) is unchanged by the offset addition -> 0.25 s per word.
//   speechSeconds = 6 * 0.25 = 1.50 s
//   wordCount     = 6
//   articWpm      = (6 / 1.50) * 60 = 240.0 wpm  (exact)
// ---------------------------------------------------------------------------

const FIXTURE_CLIPS: ClipAlign[] = [
  {
    clipId: 'narrator_000',
    words: [
      { word: 'one',  start: 0.00, end: 0.25 },
      { word: 'two',  start: 0.25, end: 0.50 },
    ],
  },
  {
    clipId: 'narrator_001',
    words: [
      { word: 'three', start: 0.00, end: 0.25 },
      { word: 'four',  start: 0.25, end: 0.50 },
      { word: 'five',  start: 0.50, end: 0.75 },
    ],
  },
  {
    clipId: 'narrator_002',
    words: [
      { word: 'six', start: 0.00, end: 0.25 },
    ],
  },
];

const FIXTURE_OFFSETS: XcorrResult[] = [
  { clipId: 'narrator_000', offset: 1600,  peak: 0.999 }, // 0.10 s at SR=16000
  { clipId: 'narrator_001', offset: 19200, peak: 0.998 }, // 1.20 s at SR=16000
  { clipId: 'narrator_002', offset: 35200, peak: 0.997 }, // 2.20 s at SR=16000
];

const FIXTURE_SR = 16_000;

test('T5a: stitchTimeline produces exactly 6 words from fixture alignment', () => {
  const timeline = stitchTimeline(FIXTURE_CLIPS, FIXTURE_OFFSETS, FIXTURE_SR);

  assert.equal(
    timeline.length,
    6,
    `expected 6 words; got ${timeline.length}`,
  );
});

test('T5b: stitchTimeline articWpm == 240.0 (hand-computed from 0.25 s/word x 6 words)', () => {
  const timeline = stitchTimeline(FIXTURE_CLIPS, FIXTURE_OFFSETS, FIXTURE_SR);

  // Hand: speechSeconds = 6 * 0.25 = 1.50 s -> (6/1.50)*60 = 240.0 wpm
  const wpm = articWpm(timeline.length, timeline as any);

  assert.ok(
    Math.abs(wpm - 240.0) < 1e-9,
    `expected articWpm == 240.0; got ${wpm}`,
  );
});

test('T5c: stitchTimeline words are sorted by source-level start time', () => {
  const timeline = stitchTimeline(FIXTURE_CLIPS, FIXTURE_OFFSETS, FIXTURE_SR);

  // Offsets are increasing, so the merged timeline should be in start order.
  for (let i = 1; i < timeline.length; i++) {
    assert.ok(
      timeline[i].start >= timeline[i - 1].start,
      `word ${i} start=${timeline[i].start} is before word ${i - 1} start=${timeline[i - 1].start}`,
    );
  }
});

test('T5d: stitchTimeline source-level start times match clip-local start + offset/SR', () => {
  const timeline = stitchTimeline(FIXTURE_CLIPS, FIXTURE_OFFSETS, FIXTURE_SR);

  // Verify the first word of each clip is shifted by the correct offset.
  // clip0 first word 'one': local start=0.00, offset=1600 samples -> source start = 0.00 + 1600/16000 = 0.10
  // clip1 first word 'three': local start=0.00, offset=19200 -> source start = 0.00 + 1.20 = 1.20
  // clip2 first word 'six': local start=0.00, offset=35200 -> source start = 0.00 + 2.20 = 2.20

  const expected = [
    { word: 'one',   start: 0.10 },
    { word: 'two',   start: 0.35 },
    { word: 'three', start: 1.20 },
    { word: 'four',  start: 1.45 },
    { word: 'five',  start: 1.70 },
    { word: 'six',   start: 2.20 },
  ];

  for (let i = 0; i < expected.length; i++) {
    assert.ok(
      Math.abs((timeline[i].start) - expected[i].start) < 1e-9,
      `word[${i}] (${expected[i].word}): expected source start ${expected[i].start}, got ${timeline[i].start}`,
    );
  }
});
