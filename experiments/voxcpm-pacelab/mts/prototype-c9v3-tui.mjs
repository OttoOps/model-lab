// PROTOTYPE (throwaway) - TUI shell over scripts/lib/c9v3-protocol.mjs.
// Run: npm run proto:c9v3   (or: node scripts/prototype-c9v3-tui.mjs)
// Drive the c9v3 probe lifecycle by hand and try to break the protocol.
import { initialState, reduce, currentSite, MICROTEST_OUTCOMES, SWEEP_OUTCOMES } from './lib/c9v3-protocol.mjs';

const B = (s) => `\x1b[1m${s}\x1b[0m`;
const D = (s) => `\x1b[2m${s}\x1b[0m`;
const R = (s) => `\x1b[31m${s}\x1b[0m`;
const G = (s) => `\x1b[32m${s}\x1b[0m`;

let state = initialState();
let mode = 'main'; // main | microtest | sweep | corpus

function render() {
  console.clear();
  const site = currentSite(state);
  const phaseColor = state.phase === 'HALTED' ? R : state.phase === 'EAR_QUEUE' || state.phase === 'ACCEPTED' ? G : B;
  console.log(B('c9v3 PROBE LAB - protocol prototype') + D('  (logic only, no GPU, no persistence)'));
  console.log('');
  console.log(`${B('phase')}      ${phaseColor(state.phase)}`);
  console.log(`${B('corpus')}     slow=${state.corpus.slow}  fast=${state.corpus.fast}  ${D('(c4-renders: banned)')}`);
  console.log(`${B('budget')}     ${state.spent}/${state.budget} GPU-min ${D(`(propose 2 / microtest 6 / sweep 45)`)}`);
  console.log(`${B('sites')}      ${state.sites.map((s, i) => {
    const cur = i === state.siteIdx ? '>' : ' ';
    return `${cur}${s.id} ${s.directionsTried}/${s.maxDirections}`;
  }).join('   ')}`);
  console.log(`${B('probe')}      ${state.probe ? `${state.probe.site} v${state.probe.variant}` : D('none')}` +
    (state.probe?.microtest ? `  micro: ${state.probe.microtest.verdict} ${D(state.probe.microtest.reasons.join('; ') || 'clean')}` : ''));
  console.log(`${B('sweep')}      ${state.sweep ? `${state.sweep.verdict} wpm=${state.sweep.wpm} ${D(state.sweep.reasons.join('; ') || 'clean')}` : D('none')}`);
  console.log(`${B('ear queue')}  ${state.earQueue.length ? state.earQueue.map((c) => `${c.site} v${c.variant} @${c.wpm}wpm`).join(', ') : D('empty')}`);
  console.log('');
  console.log(B('log'));
  for (const line of state.log) console.log('  ' + D('- ') + line);
  console.log('');
  if (mode === 'microtest') {
    console.log(B('micro-test outcome?'));
    Object.entries(MICROTEST_OUTCOMES).forEach(([k, v], i) => console.log(`  ${B(i + 1)} ${v.label}`));
    console.log(`  ${B('esc')} ${D('cancel')}`);
  } else if (mode === 'sweep') {
    console.log(B('sweep outcome?'));
    Object.entries(SWEEP_OUTCOMES).forEach(([k, v], i) => console.log(`  ${B(i + 1)} ${v.label}`));
    console.log(`  ${B('esc')} ${D('cancel')}`);
  } else if (mode === 'corpus') {
    console.log(B('set SLOW corpus:') + `  ${B(1)} narrator-ground-truth  ${B(2)} c4-renders ${D('(try it)')}  ${B(3)} narrator-long-sample  ${B('esc')} ${D('cancel')}`);
  } else {
    console.log(`${B('[p]')} ${D('propose direction')}  ${B('[m]')} ${D('run micro-test')}  ${B('[r]')} ${D('refine (new probe)')}  ${B('[n]')} ${D('next site')}`);
    console.log(`${B('[s]')} ${D('sweep')}  ${B('[e]')} ${D('ear PASS')}  ${B('[f]')} ${D('ear FAIL')}  ${B('[c]')} ${D('corpus')}  ${B('[x]')} ${D('reset')}  ${B('[q]')} ${D('quit')}`);
  }
}

function dispatch(action) {
  state = reduce(state, action);
  mode = 'main';
  render();
}

process.stdin.setRawMode(true);
process.stdin.resume();
process.stdin.setEncoding('utf8');
process.stdin.on('data', (key) => {
  if (key === 'q' || key === '') { console.clear(); process.exit(0); }
  if (key === '') { mode = 'main'; render(); return; }
  if (mode === 'microtest') {
    const k = Object.keys(MICROTEST_OUTCOMES)[Number(key) - 1];
    if (k) dispatch({ type: 'MICROTEST', outcome: k });
    return;
  }
  if (mode === 'sweep') {
    const k = Object.keys(SWEEP_OUTCOMES)[Number(key) - 1];
    if (k) dispatch({ type: 'SWEEP', outcome: k });
    return;
  }
  if (mode === 'corpus') {
    const opts = { 1: 'narrator-ground-truth', 2: 'c4-renders', 3: 'narrator-long-sample' };
    if (opts[key]) dispatch({ type: 'SET_CORPUS', slow: opts[key] });
    return;
  }
  switch (key) {
    case 'p': dispatch({ type: 'PROPOSE' }); break;
    case 'm': mode = 'microtest'; render(); break;
    case 'r': dispatch({ type: 'REFINE' }); break;
    case 'n': dispatch({ type: 'NEXT_SITE' }); break;
    case 's': mode = 'sweep'; render(); break;
    case 'e': dispatch({ type: 'EAR', pass: true }); break;
    case 'f': dispatch({ type: 'EAR', pass: false }); break;
    case 'c': mode = 'corpus'; render(); break;
    case 'x': dispatch({ type: 'RESET' }); break;
  }
});

render();
