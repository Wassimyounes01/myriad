'use strict';
// demo.cjs — a real self-play cycle with a DETERMINISTIC verifier, showing best-variant selection.
// Run: node examples/demo.cjs
const { myriadCycle } = require('../lib/myriad.cjs');

// Task: pick a prime strictly between 10 and 20.
// A stand-in "model" proposes a different candidate per variant (in real use this is your LLM).
const CANDIDATES = ['12', '11', '15', '13', '16', '17', '9', '14'];
const model = async (_prompt, opts) => CANDIDATES[(opts.variant_idx || 0) % CANDIDATES.length];

// Deterministic verifier — grounded reward, never a model judging itself.
function isPrimeBetween10And20(text) {
  const n = parseInt(String(text).match(/\d+/)?.[0], 10);
  if (!Number.isInteger(n) || n <= 10 || n >= 20) return 0;
  for (let d = 2; d * d <= n; d++) if (n % d === 0) return 0;
  return 1;
}

(async () => {
  const r = await myriadCycle({
    task: 'Name a prime number strictly between 10 and 20.',
    variants: 6,
    kind: 'number-puzzle',
    model,
    verifier: (out) => isPrimeBetween10And20(out),
    ledger: false, // keep the demo side-effect-free
  });

  console.log('best output :', JSON.stringify(r.output), `(reward ${r.bestReward})`);
  console.log('mean reward :', r.meanReward.toFixed(3));
  console.log('trajectories:');
  r.trajectories.forEach(t => console.log(`  variant${t.variant_idx}  reward=${t.reward}  advantage=${t.advantage.toFixed(3)}  ->  ${CANDIDATES[t.variant_idx]}`));
})();
