// PROTOTYPE (throwaway) - c9v3 iterative probing protocol, pure logic module.
//
// QUESTION THIS ANSWERS: does the probe lifecycle (propose direction from a
// contrast corpus -> causal micro-test gate -> refine/advance on invalidation ->
// sweep only validated directions -> accept only through insertion + ear gates)
// hold up when pushed through the outcomes that burned c9/c9v2: sub-noise
// movement, wrong sign, single-text monotonicity, control-indistinguishable
// effects, and GPU budget exhaustion? Also: the c4 renders are BANNED as a
// corpus source - the machine must reject them structurally, not by convention.
//
// Owner rules encoded:
// - No observed movement at predicted cells => probe INVALIDATED => new probe.
//   Never proceed on an unvalidated direction. (c9v2's gates, kept.)
// - Both-texts rule: monotone effect must replicate on the second, LOW-VARIANCE
//   gate text. One-text effects are leads, not validations.
// - Contrast corpus = narrator-ground-truth vs model-fast-draws. 'c4-renders' is
//   rejected with extreme prejudice.
// - Sweeps are expensive; micro-tests are cheap. Budget is a hard ceiling.
// - Nothing is ACCEPTED past the sweep without insertion-gate clean AND a
//   pending owner ear review. The machine cannot self-accept.

export const COSTS = { propose: 2, microtest: 6, sweep: 45 }; // GPU-minutes
export const BANNED_CORPORA = ['c4-renders'];

export const MICROTEST_OUTCOMES = {
  strong: { label: 'monotone both texts, beats noise + control', delta: -22, monotone: true, bothTexts: true, beatsNoise: true, beatsControl: true },
  subnoise: { label: 'movement under noise band', delta: -4, monotone: false, bothTexts: false, beatsNoise: false, beatsControl: false },
  wrongsign: { label: 'wrong sign (speeds up)', delta: +9, monotone: false, bothTexts: false, beatsNoise: true, beatsControl: true },
  onetext: { label: 'monotone on text A only (c9v2 trap)', delta: -18, monotone: true, bothTexts: false, beatsNoise: true, beatsControl: true },
  nocontrol: { label: 'beats noise but not random control', delta: -12, monotone: true, bothTexts: true, beatsNoise: true, beatsControl: false },
};

export const SWEEP_OUTCOMES = {
  inband_clean: { label: 'in band, artic moved, insertion gate clean', wpm: 148, articMoved: true, insertionClean: true },
  inband_dirty: { label: 'in band BUT hallucinated non-speech detected', wpm: 143, articMoved: true, insertionClean: false },
  saturates: { label: 'saturates above ceiling', wpm: 163, articMoved: false, insertionClean: true },
};

export function initialState(opts = {}) {
  return {
    phase: 'IDLE', // IDLE -> PROPOSED -> MICROTESTED -> (VALIDATED | back) -> SWEPT -> EAR_QUEUE | HALTED
    corpus: { slow: 'narrator-ground-truth', fast: 'model-fast-draws' },
    sites: opts.sites ?? [
      { id: 'lm-resid-early', directionsTried: 0, maxDirections: 3 },
      { id: 'lm-resid-mid', directionsTried: 0, maxDirections: 3 },
      { id: 'fsq-out (c9 site)', directionsTried: 0, maxDirections: 2 },
    ],
    siteIdx: 0,
    budget: opts.budget ?? 240,
    spent: 0,
    probe: null, // {site, variant, microtest: null | {...outcome, verdict, reasons}}
    sweep: null, // {outcome, verdict, reasons}
    earQueue: [], // validated+swept candidates awaiting OWNER ear review
    log: [],
    halted: false,
  };
}

function push(state, msg) {
  return { ...state, log: [...state.log.slice(-7), msg] };
}

function spend(state, kind) {
  const next = state.spent + COSTS[kind];
  if (next > state.budget) {
    return [null, push({ ...state, phase: 'HALTED', halted: true }, `BUDGET: ${kind} needs ${COSTS[kind]}m, only ${state.budget - state.spent}m left -> HALT + report`)];
  }
  return [{ ...state, spent: next }, null];
}

export function currentSite(state) {
  return state.sites[state.siteIdx] ?? null;
}

export function judgeMicrotest(o) {
  const reasons = [];
  if (!o.beatsNoise) reasons.push('movement inside noise band');
  if (!o.beatsControl) reasons.push('indistinguishable from random-direction control');
  if (!o.monotone) reasons.push('not dose-monotone');
  if (!o.bothTexts) reasons.push('fails both-texts rule (low-variance gate text)');
  if (o.delta >= 0) reasons.push('wrong sign');
  return { verdict: reasons.length === 0 ? 'VALIDATED' : 'INVALIDATED', reasons };
}

export function judgeSweep(o) {
  const reasons = [];
  if (o.wpm < 127.6 || o.wpm > 156.0) reasons.push(`wpm ${o.wpm} outside frozen band`);
  if (!o.articMoved) reasons.push('articulation not materially moved');
  if (!o.insertionClean) reasons.push('non-speech insertion gate FAILED (the c4 ear lesson)');
  return { verdict: reasons.length === 0 ? 'EAR_QUEUE' : 'REJECTED', reasons };
}

export function reduce(state, action) {
  if (state.halted && action.type !== 'RESET') return push(state, 'halted - only RESET allowed');
  switch (action.type) {
    case 'SET_CORPUS': {
      if (BANNED_CORPORA.includes(action.slow) || BANNED_CORPORA.includes(action.fast)) {
        return push(state, `REFUSED: '${action.slow ?? action.fast}' is banned as corpus material (burn it)`);
      }
      return push({ ...state, corpus: { slow: action.slow ?? state.corpus.slow, fast: action.fast ?? state.corpus.fast } }, 'corpus updated');
    }
    case 'PROPOSE': {
      const site = currentSite(state);
      if (!site) return push({ ...state, phase: 'HALTED', halted: true }, 'no sites left -> HALT: report + owner decision');
      if (site.directionsTried >= site.maxDirections) return push(state, `site ${site.id} exhausted - advance site`);
      if (state.phase === 'PROPOSED' || state.phase === 'VALIDATED') return push(state, `illegal: probe already ${state.phase.toLowerCase()}`);
      const [s, haltState] = spend(state, 'propose');
      if (haltState) return haltState;
      const sites = s.sites.map((x, i) => (i === s.siteIdx ? { ...x, directionsTried: x.directionsTried + 1 } : x));
      return push({ ...s, sites, phase: 'PROPOSED', probe: { site: site.id, variant: site.directionsTried + 1, microtest: null }, sweep: null },
        `proposed dir v${site.directionsTried + 1} @ ${site.id} (mean-diff over ${s.corpus.slow} vs ${s.corpus.fast})`);
    }
    case 'MICROTEST': {
      if (state.phase !== 'PROPOSED') return push(state, 'illegal: nothing proposed to micro-test');
      const [s, haltState] = spend(state, 'microtest');
      if (haltState) return haltState;
      const o = MICROTEST_OUTCOMES[action.outcome];
      const j = judgeMicrotest(o);
      const phase = j.verdict === 'VALIDATED' ? 'VALIDATED' : 'MICROTESTED';
      return push({ ...s, phase, probe: { ...s.probe, microtest: { ...o, ...j } } },
        `micro-test: ${o.label} -> ${j.verdict}${j.reasons.length ? ' (' + j.reasons.join('; ') + ')' : ''}`);
    }
    case 'REFINE': {
      if (state.phase !== 'MICROTESTED') return push(state, 'illegal: refine only after an invalidated micro-test');
      return push({ ...state, phase: 'IDLE', probe: null }, 'invalidated probe discarded - propose a NEW direction (owner rule: never proceed)');
    }
    case 'NEXT_SITE': {
      const nextIdx = state.siteIdx + 1;
      if (nextIdx >= state.sites.length) return push({ ...state, phase: 'HALTED', halted: true }, 'sites exhausted -> HALT: report + owner decision');
      return push({ ...state, siteIdx: nextIdx, phase: 'IDLE', probe: null, sweep: null }, `advanced to site ${state.sites[nextIdx].id}`);
    }
    case 'SWEEP': {
      if (state.phase !== 'VALIDATED') return push(state, 'REFUSED: sweep requires a VALIDATED probe (this refusal is the whole point of the lab)');
      const [s, haltState] = spend(state, 'sweep');
      if (haltState) return haltState;
      const o = SWEEP_OUTCOMES[action.outcome];
      const j = judgeSweep(o);
      const next = { ...s, phase: j.verdict === 'EAR_QUEUE' ? 'EAR_QUEUE' : 'IDLE', sweep: { ...o, ...j } };
      if (j.verdict === 'EAR_QUEUE') next.earQueue = [...s.earQueue, { site: s.probe.site, variant: s.probe.variant, wpm: o.wpm }];
      if (j.verdict === 'REJECTED') next.probe = null;
      return push(next, `sweep: ${o.label} -> ${j.verdict}${j.reasons.length ? ' (' + j.reasons.join('; ') + ')' : ''}`);
    }
    case 'EAR': {
      if (state.earQueue.length === 0) return push(state, 'ear queue empty');
      const cand = state.earQueue[0];
      const rest = state.earQueue.slice(1);
      if (action.pass) return push({ ...state, earQueue: rest, phase: 'ACCEPTED' }, `OWNER EAR PASS on ${cand.site} v${cand.variant} -> production packaging (owner-gated)`);
      return push({ ...state, earQueue: rest, phase: 'IDLE', probe: null }, `OWNER EAR FAIL on ${cand.site} v${cand.variant} -> document defect class, continue lab`);
    }
    case 'RESET':
      return initialState();
    default:
      return push(state, `unknown action ${action.type}`);
  }
}
