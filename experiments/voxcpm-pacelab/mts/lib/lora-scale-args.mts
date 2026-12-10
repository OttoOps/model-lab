/**
 * Pure helper: build --lora-scale* argv fragments.
 * No fs or child_process - safe to import in test environments without GPU.
 */

export interface LoraScaleOpts {
  scale?: string | null;
  scaleLm?: string | null;
  scaleDit?: string | null;
  useLora: boolean;
  scaleMap?: string | null;
}

/**
 * Produce the argv tokens for LoRA scale flags in canonical order:
 *   scale -> '--lora-scale'
 *   scaleLm -> '--lora-scale-lm'
 *   scaleDit -> '--lora-scale-dit'
 *
 * Returns [] when none are set.
 * Throws when any scale is set and useLora is false (prevents silent no-op on
 * merged / zero-shot branches where the flag would be ignored).
 * Throws when a scale value is not a finite number in [0, 2].
 * Passes the ORIGINAL string through as the argv value (no re-formatting).
 */
export function loraScaleArgs(opts: LoraScaleOpts): string[] {
  // scaleMap (c9b): mutually exclusive with per-prefix scale flags; requires useLora.
  // Emitted as ['--scale-map', path] and returned immediately when set.
  if (opts.scaleMap != null) {
    if (opts.scale != null || opts.scaleLm != null || opts.scaleDit != null) {
      throw new Error(
        '--scale-map and --lora-scale/--lora-scale-lm/--lora-scale-dit are mutually exclusive; ' +
        'use --scale-map for per-module amplification or the scale flags for global/prefix scaling.'
      );
    }
    if (!opts.useLora) {
      throw new Error(
        '--scale-map requires --lora (the scale map applies per-module amplification ' +
        'to the LoRA adapter; pass --lora to select a checkpoint before using --scale-map).'
      );
    }
    return ['--scale-map', opts.scaleMap];
  }

  const entries: Array<[string, string]> = [];

  const slots: Array<[string, string | null | undefined]> = [
    ['--lora-scale', opts.scale],
    ['--lora-scale-lm', opts.scaleLm],
    ['--lora-scale-dit', opts.scaleDit],
  ];

  for (const [flag, raw] of slots) {
    if (raw == null) continue;
    entries.push([flag, raw]);
  }

  if (entries.length === 0) return [];

  if (!opts.useLora) {
    throw new Error(
      'LoRA scale flags require --lora (or a LoRA checkpoint path); ' +
      'the current mode (merged or zero-shot) ignores scale args. ' +
      'Pass --lora to select a LoRA checkpoint before using scale flags.'
    );
  }

  const result: string[] = [];
  for (const [flag, raw] of entries) {
    const v = parseFloat(raw);
    if (!Number.isFinite(v)) {
      throw new Error(
        `Invalid value "${raw}" for ${flag}: must be a finite number in [0, 2].`
      );
    }
    if (v < 0 || v > 2) {
      throw new Error(
        `Value "${raw}" for ${flag} is out of range [0, 2].`
      );
    }
    result.push(flag, raw);
  }

  return result;
}
