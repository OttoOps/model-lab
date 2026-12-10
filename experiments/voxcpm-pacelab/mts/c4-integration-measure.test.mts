// TDD RED - c4 angle a6-integration-measure.
// Tests for buildSceneManifest(cues, sceneMap, scenes, policy) - a pure helper
// extracted from runSceneGenerate in scripts/generate-tts.mts.
//
// What this pins:
//
//   T1: policy-off (unit='scene') is byte-identical to runSceneGenerate today.
//       On the real course-100 narration, the output must match inline reproduction
//       of generate-tts.mts lines 509-513 exactly (label, text, out per scene).
//       This is the regression guard that ensures extracting the helper does not
//       drift from the current production behavior.
//
//   T2: policy-on (unit='cue') produces a1 segments on the binding scene (scene-03,
//       6 cues, global indices 8-13).
//       - item count: 6 (one per cue, not one per scene)
//       - labels: 'cue-08'..'cue-13' (global cue index, zero-padded to 2 digits)
//       - each item's text is policy.say(cue) for that cue alone (no cross-cue join)
//       - out paths: outDir/cue-NN.raw.wav
//       - text coverage invariant: items[*].text joined with ' ' == policy-off
//         scene-03 text (no words lost or duplicated at the unit boundary)
//
// RED state: scripts/lib/c4-scene-manifest.mjs does not exist.
// `tsc` fails with TS2307 "Cannot find module './lib/c4-scene-manifest.mjs'".
// `node --test` would fail at import with ERR_MODULE_NOT_FOUND.
// No implementation is written here - only the failing test spec.
//
// Run: npx tsc && node --test scripts/c4-integration-measure.test.mjs

import test from 'node:test';
import assert from 'node:assert/strict';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

// --- imports from already-merged helpers ---
import { resolveNarrationPath, loadNarration } from './lib/narration-io.mjs';
import { stripSayText } from './lib/c7-metrics.mjs';

// --- module under test (does not exist yet - RED) ---
import {
  buildSceneManifest,
  type ManifestPolicy,
  type ManifestItem,
} from './lib/c4-scene-manifest.mjs';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = join(__dirname, '..');

// ---------------------------------------------------------------------------
// Narration fixture (loaded once - same pattern as c4-harness.test.mts)
// ---------------------------------------------------------------------------

const COURSE100_DIR = join(ROOT, 'training', 'course-100');
const narrationPath = resolveNarrationPath(COURSE100_DIR);
assert.ok(narrationPath, 'training/course-100/narration.yaml must exist');
const ALL_CUES: any[] = loadNarration(narrationPath!);

// Sanity checks that match the verified structure in c4-harness.test.mts.
// scene-03 is the BINDING scene (441 words, 6 cues, +26% over anchor).
assert.equal(ALL_CUES.length, 24, 'sanity: course-100 must have 24 cues');
const SCENE03_CUES = ALL_CUES.filter((c: any) => c.scene === 3);
assert.equal(SCENE03_CUES.length, 6, 'sanity: scene-03 must have 6 cues');

// Build sceneMap the same way sceneGroups() in generate-tts.mts does.
function buildSceneMap(cues: any[]): Map<number, number[]> {
  const m = new Map<number, number[]>();
  for (let i = 0; i < cues.length; i++) {
    const sc: number = (cues[i] as any).scene ?? 0;
    if (!m.has(sc)) m.set(sc, []);
    m.get(sc)!.push(i);
  }
  return m;
}

const SCENE_MAP = buildSceneMap(ALL_CUES);

// Confirm global indices for scene-03 (scene 1:4 + scene 2:4 = 8, so 8..13).
const SCENE03_INDICES = SCENE_MAP.get(3)!;
assert.equal(SCENE03_INDICES.length, 6, 'sanity: scene-03 must have 6 global indices');
assert.equal(SCENE03_INDICES[0], 8,  'sanity: scene-03 starts at global index 8');
assert.equal(SCENE03_INDICES[5], 13, 'sanity: scene-03 ends at global index 13');

const FAKE_OUT_DIR = '/tmp/c4-integration-measure-test-out';

// Policy matching the voxcpm engine defaults (generate-tts.mts:794,798):
//   say  = stripSay(cue.say) => stripSayText mirrors this exactly
//   join = texts.join(' ')
const VOXCPM_POLICY_BASE = {
  say:  (cue: any): string => stripSayText(String(cue.say)),
  join: (texts: string[]): string => texts.join(' '),
  outDir: FAKE_OUT_DIR,
};

// Helper: zero-pad a number to 2 digits (mirrors sceneNN/sceneNN in generate-tts.mts).
const nn2 = (n: number) => String(n).padStart(2, '0');

// ---------------------------------------------------------------------------
// T1 - policy-off ('scene'): byte-identical to runSceneGenerate lines 509-513
// ---------------------------------------------------------------------------
// Reference: the CURRENT inline code in generate-tts.mts that buildSceneManifest
// must replace without changing behavior.
//
//   const manifestItems = scenes.map(sc => ({
//     label: `scene-${sceneNN(sc)}`,
//     text: eng.join(sceneMap.get(sc)!.map((i: number) => eng.say(cues[i]))),
//     out: join(OUT_DIR, `scene-${sceneNN(sc)}.raw.wav`),
//   }));

const ALL_SCENES = [...SCENE_MAP.keys()].sort((a, b) => a - b);

// Inline reproduction of the current generate-tts.mts logic, used as the
// reference the function must match.
function referenceManifest(
  cues: any[],
  sceneMap: Map<number, number[]>,
  scenes: number[],
  outDir: string,
): ManifestItem[] {
  return scenes.map(sc => ({
    label: `scene-${nn2(sc)}`,
    text: sceneMap.get(sc)!.map((i: number) => stripSayText(String(cues[i].say))).join(' '),
    out: join(outDir, `scene-${nn2(sc)}.raw.wav`),
  }));
}

const POLICY_OFF: ManifestPolicy = { ...VOXCPM_POLICY_BASE, unit: 'scene' };

test('T1.1: policy-off: item count equals scene count', () => {
  const items = buildSceneManifest(ALL_CUES, SCENE_MAP, ALL_SCENES, POLICY_OFF);
  assert.equal(
    items.length,
    ALL_SCENES.length,
    `T1.1: expected ${ALL_SCENES.length} items; got ${items.length}`,
  );
});

test('T1.2: policy-off: labels are scene-NN for each scene in order', () => {
  const items = buildSceneManifest(ALL_CUES, SCENE_MAP, ALL_SCENES, POLICY_OFF);
  for (let i = 0; i < ALL_SCENES.length; i++) {
    const expected = `scene-${nn2(ALL_SCENES[i])}`;
    assert.equal(
      items[i].label,
      expected,
      `T1.2: items[${i}].label: expected '${expected}'; got '${items[i].label}'`,
    );
  }
});

test('T1.3: policy-off: out paths are outDir/scene-NN.raw.wav', () => {
  const items = buildSceneManifest(ALL_CUES, SCENE_MAP, ALL_SCENES, POLICY_OFF);
  for (let i = 0; i < ALL_SCENES.length; i++) {
    const expected = join(FAKE_OUT_DIR, `scene-${nn2(ALL_SCENES[i])}.raw.wav`);
    assert.equal(
      items[i].out,
      expected,
      `T1.3: items[${i}].out mismatch`,
    );
  }
});

test('T1.4: policy-off: text equals policy.join(policy.say per cue) per scene', () => {
  const items = buildSceneManifest(ALL_CUES, SCENE_MAP, ALL_SCENES, POLICY_OFF);
  for (let i = 0; i < ALL_SCENES.length; i++) {
    const sc = ALL_SCENES[i];
    const expectedText = SCENE_MAP.get(sc)!
      .map((idx: number) => stripSayText(String(ALL_CUES[idx].say)))
      .join(' ');
    assert.equal(
      items[i].text,
      expectedText,
      `T1.4: items[${i}] (scene ${sc}) text mismatch`,
    );
  }
});

test('T1.5: policy-off: deepEqual to inline reference of runSceneGenerate lines 509-513', () => {
  const items = buildSceneManifest(ALL_CUES, SCENE_MAP, ALL_SCENES, POLICY_OFF);
  const ref = referenceManifest(ALL_CUES, SCENE_MAP, ALL_SCENES, FAKE_OUT_DIR);
  assert.deepEqual(
    items,
    ref,
    'T1.5: buildSceneManifest(policy-off) must be byte-identical to the current runSceneGenerate manifest',
  );
});

test('T1.6: policy-off: partial scene list produces only those scenes', () => {
  const partial = [1, 3];
  const items = buildSceneManifest(ALL_CUES, SCENE_MAP, partial, POLICY_OFF);
  assert.equal(items.length, 2, 'T1.6: two scenes requested -> two items');
  assert.equal(items[0].label, 'scene-01', 'T1.6: first item is scene-01');
  assert.equal(items[1].label, 'scene-03', 'T1.6: second item is scene-03');
});

// ---------------------------------------------------------------------------
// T2 - policy-on ('cue'): a1 segments on the binding scene (scene-03, 6 cues)
// ---------------------------------------------------------------------------
// "a1" = per-cue granularity (the first Levers option in c4's dossier entry).
// Global indices for scene-03: 8, 9, 10, 11, 12, 13.

const POLICY_ON: ManifestPolicy = { ...VOXCPM_POLICY_BASE, unit: 'cue' };

test('T2.1: policy-on (cue): item count is one per cue, not one per scene', () => {
  const items = buildSceneManifest(ALL_CUES, SCENE_MAP, [3], POLICY_ON);
  assert.equal(
    items.length,
    6,
    `T2.1: scene-03 has 6 cues; expected 6 items; got ${items.length}`,
  );
});

test('T2.2: policy-on (cue): labels are cue-NN using global cue index', () => {
  const items = buildSceneManifest(ALL_CUES, SCENE_MAP, [3], POLICY_ON);
  const expectedLabels = ['cue-08', 'cue-09', 'cue-10', 'cue-11', 'cue-12', 'cue-13'];
  for (let k = 0; k < items.length; k++) {
    assert.equal(
      items[k].label,
      expectedLabels[k],
      `T2.2: items[${k}].label: expected '${expectedLabels[k]}'; got '${items[k].label}'`,
    );
  }
});

test('T2.3: policy-on (cue): each item text is policy.say(cue) for that cue only', () => {
  const items = buildSceneManifest(ALL_CUES, SCENE_MAP, [3], POLICY_ON);
  for (let k = 0; k < items.length; k++) {
    const globalIdx = SCENE03_INDICES[k];
    const expected = stripSayText(String(ALL_CUES[globalIdx].say));
    assert.equal(
      items[k].text,
      expected,
      `T2.3: items[${k}] (cue-${nn2(globalIdx)}) text mismatch`,
    );
  }
});

test('T2.4: policy-on (cue): out paths are outDir/cue-NN.raw.wav', () => {
  const items = buildSceneManifest(ALL_CUES, SCENE_MAP, [3], POLICY_ON);
  for (let k = 0; k < items.length; k++) {
    const globalIdx = SCENE03_INDICES[k];
    const expected = join(FAKE_OUT_DIR, `cue-${nn2(globalIdx)}.raw.wav`);
    assert.equal(
      items[k].out,
      expected,
      `T2.4: items[${k}].out mismatch`,
    );
  }
});

test('T2.5: policy-on (cue): text coverage invariant - joined item texts equal scene-level text', () => {
  // No words may be lost or duplicated crossing the per-cue unit boundary.
  const onItems  = buildSceneManifest(ALL_CUES, SCENE_MAP, [3], POLICY_ON);
  const offItems = buildSceneManifest(ALL_CUES, SCENE_MAP, [3], POLICY_OFF);

  const joinedOn  = (onItems as { text: string }[]).map(i => i.text).join(' ');
  const sceneText = offItems[0].text;

  assert.equal(
    joinedOn,
    sceneText,
    'T2.5: per-cue items joined must equal scene-level text (no words lost/added)',
  );
});

test('T2.6: policy-on (cue): multi-scene request produces cues from all requested scenes', () => {
  // Request scenes 1 and 3. Scene 1 has 4 cues (global 0-3), scene 3 has 6 (8-13).
  const items = buildSceneManifest(ALL_CUES, SCENE_MAP, [1, 3], POLICY_ON);
  const totalExpected = SCENE_MAP.get(1)!.length + SCENE_MAP.get(3)!.length;
  assert.equal(
    items.length,
    totalExpected,
    `T2.6: scenes 1+3 have ${totalExpected} cues; expected ${totalExpected} items; got ${items.length}`,
  );
  // Scene 1 items come first (global 0-3), then scene 3 items (8-13).
  assert.equal(items[0].label, 'cue-00', 'T2.6: first item is cue-00 (scene-01 first cue)');
  assert.equal(items[3].label, 'cue-03', 'T2.6: fourth item is cue-03 (scene-01 last cue)');
  assert.equal(items[4].label, 'cue-08', 'T2.6: fifth item is cue-08 (scene-03 first cue)');
  assert.equal(items[9].label, 'cue-13', 'T2.6: last item is cue-13 (scene-03 last cue)');
});
