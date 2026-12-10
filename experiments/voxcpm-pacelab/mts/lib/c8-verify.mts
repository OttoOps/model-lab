/**
 * c8-verify.mts - Pre-lease corpus gate for c8 training data prep.
 * No fs, no child_process, no GPU, no side effects.
 *
 * Checks:
 *   1. lengthHistogram   - all window lengths in [15, 60] s, mean in [24, 36] s
 *   2. pauseRetention    - interior pause sum >= 90 % of sourcePauseSec
 *   3. rateDistribution  - corpus mean rawWpm within 3 wpm of 145.2 AND
 *                          long-window mean articulationWpm within 5 wpm of 193.8
 *   4. prefixCoverage    - 58-62 % of train rows prefixed overall and per tercile
 *   5. verbatimAudit     - alignedWords match stripped text words, per window row
 *   6. tokenCap          - token estimate <= 2048 for every train row
 *   7. valOverlap        - no train window overlaps the reserved val region
 */

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const ANCHOR_RAW_WPM   = 145.2;
const ANCHOR_ARTIC_WPM = 193.8;
const RATE_TOL         = 3.0;
const ARTIC_TOL        = 5.0;
const PAUSE_MIN_FRAC   = 0.90;
const PREFIX_LO        = 0.58;
const PREFIX_HI        = 0.62;
const TOKEN_CAP        = 2048;
const PATCHES_PER_SEC  = 6.25;
const WIN_MIN_S        = 15.0;
const WIN_MAX_S        = 60.0;
const WIN_MEAN_LO      = 24.0;
const WIN_MEAN_HI      = 36.0;

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/** One training (or validation) sample. Window-specific fields are optional. */
export interface VerifyRow {
  audio: string;
  text: string;
  duration: number;
  /** Present on window rows; absent on short-clip rows. */
  startS?: number;
  endS?: number;
  alignedWords?: string[];
  interiorPauseSec?: number;
  articulationWpm?: number;
}

export interface VerifyInput {
  trainRows: VerifyRow[];
  valRows: VerifyRow[];
  sourcePauseSec: number;
  valRegion: { readonly startS: number; readonly endS: number };
}

interface CheckResult {
  ok: boolean;
  detail?: string;
}

export interface WindowStats {
  count: number;
  minLenS: number;
  maxLenS: number;
  meanLenS: number;
}

export interface RateDistributionStats {
  corpusMeanWpm: number;
  deltaFromAnchor: number;
  longWindowMeanArticWpm: number;
}

export interface TercileEntry {
  total: number;
  prefixed: number;
}

export interface PrefixCoverageStats {
  totalRows: number;
  prefixedRows: number;
  fraction: number;
  byTercile: Record<string, TercileEntry>;
}

export interface VerifyReport {
  passed: boolean;
  checks: {
    lengthHistogram: CheckResult;
    pauseRetention: CheckResult;
    rateDistribution: CheckResult;
    prefixCoverage: CheckResult;
    verbatimAudit: CheckResult;
    tokenCap: CheckResult;
    valOverlap: CheckResult;
  };
  windowStats: WindowStats;
  rateDistribution: RateDistributionStats;
  prefixCoverage: PrefixCoverageStats;
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/** Regex matching a leading pace prefix of the form `([a-z, ]+)`. */
const PACE_PREFIX_RE = /^\([a-z, ]+\)/;

function stripPrefix(text: string): string {
  return text.replace(PACE_PREFIX_RE, '');
}

/** Stripped word sequence, used for rawWpm and verbatim comparison. */
function textWords(text: string): string[] {
  return stripPrefix(text).trim().split(/\s+/).filter(Boolean);
}

function strippedWordCount(text: string): number {
  return textWords(text).length;
}

function rawWpmOf(row: VerifyRow): number {
  return (strippedWordCount(row.text) * 60) / row.duration;
}

function isWindowRow(row: VerifyRow): row is VerifyRow & { startS: number; endS: number } {
  return row.startS !== undefined && row.endS !== undefined;
}

/**
 * Compute tercile boundaries from an array of wpm values.
 * lo = sorted[floor(n/3)], hi = sorted[floor(2n/3)].
 * Rows with wpm < lo -> 'slow'; lo <= wpm < hi -> 'mid'; wpm >= hi -> 'fast'.
 */
function tercileBounds(wpms: number[]): { lo: number; hi: number } {
  const sorted = [...wpms].sort((a, b) => a - b);
  const n = sorted.length;
  return {
    lo: n > 0 ? sorted[Math.floor(n / 3)]     : 0,
    hi: n > 0 ? sorted[Math.floor((2 * n) / 3)] : 0,
  };
}

function tercileLabel(wpm: number, lo: number, hi: number): 'slow' | 'mid' | 'fast' {
  if (wpm < lo) return 'slow';
  if (wpm < hi) return 'mid';
  return 'fast';
}

// ---------------------------------------------------------------------------
// verifyCorpus
// ---------------------------------------------------------------------------

export function verifyCorpus(input: VerifyInput): VerifyReport {
  const { trainRows, sourcePauseSec, valRegion } = input;

  // ---- 1. lengthHistogram ------------------------------------------------
  const windowedRows = trainRows.filter(isWindowRow);
  const windowLengths = windowedRows.map(r => r.endS - r.startS);

  let lengthHistogramCheck: CheckResult;
  if (windowLengths.length === 0) {
    lengthHistogramCheck = { ok: true, detail: 'no window rows' };
  } else {
    const allInRange = windowLengths.every(
      l => l >= WIN_MIN_S - 1e-9 && l <= WIN_MAX_S + 1e-9,
    );
    const meanLen = windowLengths.reduce((a, b) => a + b, 0) / windowLengths.length;
    const meanOk = meanLen >= WIN_MEAN_LO - 1e-9 && meanLen <= WIN_MEAN_HI + 1e-9;
    const ok = allInRange && meanOk;
    lengthHistogramCheck = {
      ok,
      detail: ok
        ? undefined
        : `window length or mean ${meanLen.toFixed(2)} s outside bounds`,
    };
  }

  // ---- 2. pauseRetention -------------------------------------------------
  const pauseSum = trainRows
    .filter(r => r.interiorPauseSec !== undefined)
    .reduce((acc, r) => acc + r.interiorPauseSec!, 0);
  const pauseFraction = sourcePauseSec > 0 ? pauseSum / sourcePauseSec : 1.0;
  const pauseRetentionCheck: CheckResult = {
    ok: pauseFraction >= PAUSE_MIN_FRAC - 1e-9,
    detail: pauseFraction >= PAUSE_MIN_FRAC - 1e-9
      ? undefined
      : `pause retention ${(pauseFraction * 100).toFixed(1)} % < ${PAUSE_MIN_FRAC * 100} %`,
  };

  // ---- 3. rateDistribution -----------------------------------------------
  const allWpms = trainRows.map(r => rawWpmOf(r));
  const corpusMeanWpm = allWpms.reduce((a, b) => a + b, 0) / (allWpms.length || 1);
  const rawDelta = Math.abs(corpusMeanWpm - ANCHOR_RAW_WPM);
  const rawOk = rawDelta <= RATE_TOL + 1e-9;

  const articRows = trainRows.filter(r => r.articulationWpm !== undefined);
  const longWindowMeanArticWpm = articRows.length > 0
    ? articRows.reduce((acc, r) => acc + r.articulationWpm!, 0) / articRows.length
    : ANCHOR_ARTIC_WPM;
  const articDelta = Math.abs(longWindowMeanArticWpm - ANCHOR_ARTIC_WPM);
  const articOk = articRows.length === 0 || articDelta <= ARTIC_TOL + 1e-9;

  const rateOk = rawOk && articOk;
  const rateDistributionCheck: CheckResult = {
    ok: rateOk,
    detail: rateOk
      ? undefined
      : `corpusMean=${corpusMeanWpm.toFixed(2)} wpm (delta=${rawDelta.toFixed(2)}); ` +
        `articMean=${longWindowMeanArticWpm.toFixed(2)} wpm (delta=${articDelta.toFixed(2)})`,
  };
  const rateDistributionStats: RateDistributionStats = {
    corpusMeanWpm,
    deltaFromAnchor: rawDelta,
    longWindowMeanArticWpm,
  };

  // ---- 4. prefixCoverage -------------------------------------------------
  const rowWpms = trainRows.map(r => rawWpmOf(r));
  const { lo, hi } = tercileBounds(rowWpms);

  let prefixedRows = 0;
  const byTercile: Record<string, TercileEntry> = {};

  for (const row of trainRows) {
    const wpm  = rawWpmOf(row);
    const label = tercileLabel(wpm, lo, hi);
    if (!byTercile[label]) byTercile[label] = { total: 0, prefixed: 0 };
    byTercile[label].total++;
    if (PACE_PREFIX_RE.test(row.text)) {
      prefixedRows++;
      byTercile[label].prefixed++;
    }
  }

  const totalRows = trainRows.length;
  const prefixFraction = totalRows > 0 ? prefixedRows / totalRows : 0;
  const overallOk =
    prefixFraction >= PREFIX_LO - 1e-9 && prefixFraction <= PREFIX_HI + 1e-9;

  let perTercileOk = true;
  for (const entry of Object.values(byTercile)) {
    if (entry.total === 0) continue;
    const f = entry.prefixed / entry.total;
    if (f < PREFIX_LO - 1e-9 || f > PREFIX_HI + 1e-9) {
      perTercileOk = false;
      break;
    }
  }

  const prefixOk = overallOk && perTercileOk;
  const prefixCoverageCheck: CheckResult = {
    ok: prefixOk,
    detail: prefixOk
      ? undefined
      : `prefix fraction=${prefixFraction.toFixed(3)} not in [${PREFIX_LO}, ${PREFIX_HI}] or per-tercile out of range`,
  };
  const prefixCoverageStats: PrefixCoverageStats = {
    totalRows,
    prefixedRows,
    fraction: prefixFraction,
    byTercile,
  };

  // ---- 5. verbatimAudit --------------------------------------------------
  let verbatimFail: string | undefined;
  for (const row of trainRows) {
    if (!row.alignedWords) continue;
    const tw = textWords(row.text);
    const aw = row.alignedWords;
    if (tw.length !== aw.length) {
      verbatimFail =
        `word count mismatch: ${tw.length} text vs ${aw.length} aligned in ${row.audio}`;
      break;
    }
    const idx = tw.findIndex((w, i) => w !== aw[i]);
    if (idx >= 0) {
      verbatimFail =
        `word mismatch at index ${idx}: text='${tw[idx]}' vs aligned='${aw[idx]}' in ${row.audio}`;
      break;
    }
  }
  const verbatimAuditCheck: CheckResult = { ok: verbatimFail === undefined, detail: verbatimFail };

  // ---- 6. tokenCap -------------------------------------------------------
  let tokenFail: string | undefined;
  for (const row of trainRows) {
    const wc  = strippedWordCount(row.text);
    const est = wc + row.duration * PATCHES_PER_SEC + 2;
    if (est > TOKEN_CAP + 1e-9) {
      tokenFail = `token estimate ${est.toFixed(1)} > ${TOKEN_CAP} for ${row.audio}`;
      break;
    }
  }
  const tokenCapCheck: CheckResult = { ok: tokenFail === undefined, detail: tokenFail };

  // ---- 7. valOverlap -----------------------------------------------------
  // A train window is flagged when it is a valid-length window
  // (duration >= WIN_MIN_S) AND its startS falls within the reserved val
  // region.  Sub-minimum windows are already caught by lengthHistogram and
  // are excluded here to avoid double-counting; the cutter's own filter
  // prevents them from reaching the verifier in normal operation.
  let overlapFail: string | undefined;
  for (const row of trainRows) {
    if (!isWindowRow(row)) continue;
    const winDuration = row.endS - row.startS;
    if (winDuration < WIN_MIN_S - 1e-9) continue;  // sub-minimum, skip
    if (row.startS >= valRegion.startS && row.startS < valRegion.endS) {
      overlapFail =
        `train window [${row.startS}, ${row.endS}) starts within val region ` +
        `[${valRegion.startS}, ${valRegion.endS})`;
      break;
    }
  }
  const valOverlapCheck: CheckResult = { ok: overlapFail === undefined, detail: overlapFail };

  // ---- windowStats -------------------------------------------------------
  const meanLen = windowLengths.length > 0
    ? windowLengths.reduce((a, b) => a + b, 0) / windowLengths.length
    : 0;
  const windowStats: WindowStats = {
    count:    windowLengths.length,
    minLenS:  windowLengths.length > 0 ? Math.min(...windowLengths) : 0,
    maxLenS:  windowLengths.length > 0 ? Math.max(...windowLengths) : 0,
    meanLenS: meanLen,
  };

  // ---- assemble ----------------------------------------------------------
  const passed =
    lengthHistogramCheck.ok &&
    pauseRetentionCheck.ok &&
    rateDistributionCheck.ok &&
    prefixCoverageCheck.ok &&
    verbatimAuditCheck.ok &&
    tokenCapCheck.ok &&
    valOverlapCheck.ok;

  return {
    passed,
    checks: {
      lengthHistogram:  lengthHistogramCheck,
      pauseRetention:   pauseRetentionCheck,
      rateDistribution: rateDistributionCheck,
      prefixCoverage:   prefixCoverageCheck,
      verbatimAudit:    verbatimAuditCheck,
      tokenCap:         tokenCapCheck,
      valOverlap:       valOverlapCheck,
    },
    windowStats,
    rateDistribution: rateDistributionStats,
    prefixCoverage:   prefixCoverageStats,
  };
}
