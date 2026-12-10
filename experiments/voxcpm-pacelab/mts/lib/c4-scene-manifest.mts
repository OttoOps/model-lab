/**
 * c4-scene-manifest.mts - Pure helper for building the synth manifest used by
 * runSceneGenerate (and the c4 per-cue segmentation variant).
 *
 * No fs, no child_process, no side effects.
 */

import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export type ManifestItem = {
  label: string;
  text:  string;
  out:   string;
};

/**
 * Controls whether buildSceneManifest emits one item per scene (policy-off,
 * the existing production behavior) or one item per cue (policy-on, c4's
 * per-segment generation unit).
 */
export type ManifestPolicy = {
  unit:   'scene' | 'cue';
  say:    (cue: any) => string;
  join:   (texts: string[]) => string;
  outDir: string;
};

// ---------------------------------------------------------------------------
// Helper
// ---------------------------------------------------------------------------

const nn2 = (n: number): string => String(n).padStart(2, '0');

// ---------------------------------------------------------------------------
// buildSceneManifest
// ---------------------------------------------------------------------------

/**
 * Build the array of synth manifest items for the given scenes.
 *
 * policy.unit === 'scene': one item per scene (current production behavior,
 *   byte-identical to runSceneGenerate lines 509-513 in generate-tts.mts).
 *
 * policy.unit === 'cue': one item per cue across all requested scenes, in
 *   scene order then within-scene order. Labels use the global cue index
 *   (the index into the flat cues array), zero-padded to two digits.
 */
export function buildSceneManifest(
  cues:     any[],
  sceneMap: Map<number, number[]>,
  scenes:   number[],
  policy:   ManifestPolicy,
): ManifestItem[] {
  if (policy.unit === 'scene') {
    return scenes.map(sc => ({
      label: `scene-${nn2(sc)}`,
      text:  policy.join(sceneMap.get(sc)!.map((i: number) => policy.say(cues[i]))),
      out:   join(policy.outDir, `scene-${nn2(sc)}.raw.wav`),
    }));
  }

  // unit === 'cue': one item per cue, labelled by global cue index.
  const items: ManifestItem[] = [];
  for (const sc of scenes) {
    for (const globalIdx of sceneMap.get(sc)!) {
      items.push({
        label: `cue-${nn2(globalIdx)}`,
        text:  policy.say(cues[globalIdx]),
        out:   join(policy.outDir, `cue-${nn2(globalIdx)}.raw.wav`),
      });
    }
  }
  return items;
}
