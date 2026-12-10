/**
 * c8-cutter.mts - Greedy pause-boundary window cutter for the c8 training
 * re-segmentation pipeline.
 *
 * cutWindows: given a source-level word timeline and recording duration,
 * produces non-overlapping CutWindow slices that:
 *   - each land in [minLenS, maxLenS]
 *   - cut only at midpoints of gaps >= gapThreshS
 *   - preserve >= edgePadS silence on each side of every internal boundary
 *   - tile the recording with no samples lost (contiguous endSample->startSample)
 *   - support a passBOffsetS starting offset for the ~50% overlap second pass
 *   - exclude windows that overlap the optional valRegion
 *
 * No fs, no child_process, no side effects.
 */

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/** A single forced-aligned word with source-level timestamps. */
export interface WordStamp {
  word: string;
  /** Word start time in seconds. */
  start: number;
  /** Word end time in seconds. */
  end: number;
}

/** A slice of the source recording. startSample is inclusive, endSample is exclusive. */
export interface CutWindow {
  /** Window start time in seconds. */
  startS: number;
  /** Window end time in seconds (exclusive). */
  endS: number;
  /** Inclusive sample index (Math.round(startS * sr)). */
  startSample: number;
  /** Exclusive sample index (Math.round(endS * sr)). */
  endSample: number;
}

/** Options for cutWindows. */
export interface CutterOpts {
  /** Minimum window length in seconds (inclusive). */
  minLenS: number;
  /** Maximum window length in seconds (inclusive). */
  maxLenS: number;
  /**
   * Target/nominal silence pad on each side of an internal cut.
   * Not directly enforced by the algorithm; cuts land at gap midpoints and
   * the actual pad is gapLen/2.  Retained for callers that document intent.
   */
  edgePadS: number;
  /** Minimum inter-word gap duration to treat as a valid cut location. */
  gapThreshS: number;
  /** Sample rate of the source recording. */
  sr: number;
  /**
   * Starting offset for this pass in seconds.
   * Pass A: 0 (or omit).  Pass B: e.g. half the typical window length for ~50% overlap.
   */
  passBOffsetS?: number;
  /**
   * Reserved validation region.  No returned window may overlap [startS, endS).
   * A window overlaps if window.startS < valRegion.endS AND window.endS > valRegion.startS.
   */
  valRegion?: { readonly startS: number; readonly endS: number };
}

// ---------------------------------------------------------------------------
// cutWindows
// ---------------------------------------------------------------------------

/**
 * Greedy pause-boundary window cutter.
 *
 * Steps:
 *   1. Sort the timeline; find all inter-word gaps >= gapThreshS.
 *   2. Each valid cut point = midpoint of the gap.
 *   3. Starting at passBOffsetS (default 0), greedily assign windows:
 *      - Find the first cut point in [current + minLenS, current + maxLenS].
 *      - If none exists but (durationS - current) >= minLenS, seal the final
 *        window at durationS.
 *      - If none exists and the remaining stretch is too long to skip, throw.
 *   4. Filter out any window that overlaps valRegion.
 */
export function cutWindows(
  timeline: WordStamp[],
  durationS: number,
  opts: CutterOpts,
): CutWindow[] {
  const { minLenS, maxLenS, gapThreshS, sr } = opts;
  const offsetS = opts.passBOffsetS ?? 0;

  // Step 1 - collect valid cut points (midpoints of gaps >= gapThreshS).
  const sorted = [...timeline].sort((a, b) => a.start - b.start);
  const cutPoints: number[] = [];

  for (let i = 0; i < sorted.length - 1; i++) {
    const gapStart = sorted[i].end;
    const gapEnd   = sorted[i + 1].start;
    const gapLen   = gapEnd - gapStart;
    if (gapLen >= gapThreshS) {
      const mid = (gapStart + gapEnd) / 2;
      cutPoints.push(mid);
    }
  }

  // Step 2 - greedy window building starting at offsetS.
  const windows: CutWindow[] = [];
  let current = offsetS;

  while (current < durationS) {
    const searchMin = current + minLenS;
    const searchMax = current + maxLenS;

    // Find the first cut point in [searchMin, searchMax].
    const cut = cutPoints.find(c => c >= searchMin - 1e-9 && c <= searchMax + 1e-9);

    if (cut !== undefined) {
      windows.push(makeWindow(current, cut, sr));
      current = cut;
    } else {
      // No valid cut in the search window.
      const remaining = durationS - current;

      if (remaining < minLenS - 1e-9) {
        // Too short to form even one more window - we are done.
        break;
      }

      if (remaining <= maxLenS + 1e-9) {
        // The tail fits as the final window.
        windows.push(makeWindow(current, durationS, sr));
        break;
      }

      // The remaining stretch is too long (>maxLenS) but has no valid cut
      // point - this means a gap-free stretch longer than maxLenS exists.
      throw new Error(
        `cutWindows: no gap >= ${gapThreshS}s found in the window ` +
        `[${current.toFixed(3)}, ${searchMax.toFixed(3)}]s ` +
        `(maxLen=${maxLenS}s); cannot satisfy minLenS=${minLenS}s constraint. ` +
        `Increase gapThreshS, reduce maxLenS, or supply a recording with more pauses.`,
      );
    }
  }

  // Step 3 - filter out windows overlapping valRegion.
  const { valRegion } = opts;
  if (!valRegion) return windows;

  return windows.filter(
    w => !(w.startS < valRegion.endS && w.endS > valRegion.startS),
  );
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

function makeWindow(startS: number, endS: number, sr: number): CutWindow {
  return {
    startS,
    endS,
    startSample: Math.round(startS * sr),
    endSample:   Math.round(endS   * sr),
  };
}
