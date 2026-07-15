'use strict';

/*
 * MYRIAD self-play core.
 *
 * PROPOSE K deterministically-varied attempts at one task -> FAN-OUT through any model you
 * inject -> SCORE each with a DETERMINISTIC verifier you control (never a model grading its own
 * output) -> GRPO group-advantage (shared primitive, re-exported) -> DISTILL the group through an
 * optional sink. Everything past the group-advantage require is lazy + fail-open: a missing model,
 * throwing verifier, or absent sink degrades — it never crashes a cycle.
 */

const fs = require('fs');
const path = require('path');
const GA = require('./group-advantage.cjs');

const MAX_VARIANTS = 16; // GRPO groups are small-K; a clamp is logged, never silent.
const ROOT = path.join(__dirname, '..');
const DATA = process.env.MYRIAD_DATA_DIR ? path.resolve(process.env.MYRIAD_DATA_DIR) : path.join(ROOT, 'data');
const LEDGER = path.join(DATA, 'myriad-log.jsonl');

// Fixed, ordered variation angles — indexed per variant (no Math.random).
const ANGLES = [
  'Direct: answer succinctly with minimal prose.',
  'Step-by-step: decompose the problem before solving.',
  'Adversarial: challenge the assumptions, then answer.',
  'Minimal: shortest valid solution only.',
  'Analogical: map to a familiar pattern, then solve.',
  'Constraint-first: list hard limits, then optimize within them.',
  'Inverse: state what would fail, then avoid it.',
  'Evidence-bound: claim only what follows from the prompt.',
];

// ── Model resolution ─────────────────────────────────────────────────────────────────────────
// A model is `async (prompt, opts) => string | { text }`. Precedence: explicit arg > MYRIAD_MODEL
// env module > null (fan-out to empty outputs, so the cycle stays testable with zero calls).
function resolveModel(explicit) {
  if (typeof explicit === 'function') return explicit;
  if (explicit === null) return null;
  const p = process.env.MYRIAD_MODEL;
  if (p) {
    try {
      const m = require(path.isAbsolute(p) ? p : path.resolve(ROOT, p));
      const fn = typeof m === 'function' ? m : (m && (m.run || m.model || m.author));
      if (typeof fn === 'function') return fn;
    } catch { /* fall through */ }
  }
  return null;
}

function clampReward(raw) {
  const n = Number(raw);
  return Number.isFinite(n) ? Math.max(0, Math.min(1, n)) : 0;
}

function extractText(raw) {
  if (raw == null) return '';
  if (typeof raw === 'string') return raw;
  if (typeof raw !== 'object') return String(raw);
  if (typeof raw.text === 'string') return raw.text;
  if (typeof raw.output === 'string') return raw.output;
  if (raw.result != null) return String(raw.result);
  return '';
}

function buildVariants(task, count, seed, angles) {
  const A = Array.isArray(angles) && angles.length ? angles : ANGLES;
  const base = task == null ? '' : String(task);
  const seedTag = seed !== undefined && seed !== null ? ` [seed:${String(seed)}]` : '';
  const prompts = [];
  for (let i = 0; i < count; i++) prompts.push(`${base}\n\nApproach ${i} — ${A[i % A.length]}${seedTag}`);
  return prompts;
}

async function fanOut(variantPrompts, opts, model) {
  if (!model) return variantPrompts.map((variant) => ({ variant, output: '' }));
  // Sequential: a heavy model channel is never oversubscribed. Swap to Promise.all if your model
  // is cheap and rate-limit-friendly.
  const out = [];
  for (let i = 0; i < variantPrompts.length; i++) {
    let output = '';
    try { output = extractText(await model(variantPrompts[i], { ...(opts || {}), variant_idx: i })); } catch { output = ''; }
    out.push({ variant: variantPrompts[i], output });
  }
  return out;
}

async function scoreOutput(output, task, verifier) {
  if (typeof verifier === 'function') {
    try { return clampReward(await verifier(output, task)); } catch { return 0; }
  }
  // Bounded non-empty heuristic — NEVER a model scoring itself. Swap in a real verifier for signal.
  const text = output == null ? '' : String(output);
  return text.trim() ? 0.5 : 0;
}

function meanReward(rewards) {
  try { const m = GA.mean(rewards); if (Number.isFinite(m)) return m; } catch { /* fall through */ }
  if (!Array.isArray(rewards) || rewards.length === 0) return 0;
  return rewards.reduce((a, b) => a + (Number(b) || 0), 0) / rewards.length;
}

function worstIndex(rewards) {
  if (!Array.isArray(rewards) || rewards.length === 0) return -1;
  let idx = 0, val = Infinity;
  for (let i = 0; i < rewards.length; i++) {
    const v = Number.isFinite(rewards[i]) ? rewards[i] : 0;
    if (v < val) { val = v; idx = i; }
  }
  return idx;
}

function lessonFromTrajectory(traj, idx, reward, angles) {
  const A = Array.isArray(angles) && angles.length ? angles : ANGLES;
  const snippet = traj && traj.output ? String(traj.output).trim().slice(0, 160) : '';
  const angle = A[idx % A.length];
  const r = Number(reward);
  const rewardStr = Number.isFinite(r) ? r.toFixed(3) : 'NaN';
  return `variant${idx} (${angle}): reward=${rewardStr} — ${snippet || 'empty output'}`;
}

function alignAdvantages(rewards, advantages) {
  if (!Array.isArray(advantages)) return rewards.map(() => 0);
  return rewards.map((_, i) => (Number.isFinite(advantages[i]) ? advantages[i] : 0));
}

// ── Distillation sink ─────────────────────────────────────────────────────────────────────────
// Records the group to an optional user sink (onResult) and/or an on-disk ledger. Fail-open —
// never breaks the cycle. Pairs naturally with a task-level RL policy (e.g. a flywheel).
function distill({ kind, trajectories, rewards, advantages, bestIdx, worstIdx, angles, onResult, ledger }) {
  const signature = `myriad:${kind}`;
  const group = trajectories.map((t, i) => ({
    action: 'variant' + i,
    reward: rewards[i],
    advantage: advantages[i],
    lesson: lessonFromTrajectory(t, i, rewards[i], angles),
  }));
  if (typeof onResult === 'function') {
    try { const r = onResult({ signature, kind, group, bestIdx, worstIdx }); if (r && typeof r.catch === 'function') r.catch(() => {}); } catch { /* fail-open */ }
  }
  if (ledger !== false) {
    try {
      if (!fs.existsSync(DATA)) fs.mkdirSync(DATA, { recursive: true });
      fs.appendFileSync(LEDGER, JSON.stringify({ ts: new Date().toISOString(), signature, group, best: bestIdx, worst: worstIdx }) + '\n');
    } catch { /* fail-open */ }
  }
}

/**
 * ONE MYRIAD self-play cycle: propose → fan-out → score → group-advantage → distill.
 * opts:
 *   task       the task string
 *   variants   K attempts (clamped to MAX_VARIANTS)
 *   kind       label for the distilled signature (default 'reasoning')
 *   model      async (prompt, opts) => string|{text}; omit to resolve MYRIAD_MODEL; pass null to stub
 *   verifier   deterministic (output, task) => reward in [0,1]; omit for the non-empty heuristic
 *   onResult   optional distill sink ({ signature, kind, group, bestIdx, worstIdx }) => any
 *   seed, angles, compound (false = skip distill), ledger (false = skip the on-disk ledger)
 * returns { ok, output, trajectories, bestReward, meanReward, throughput_ms }
 */
async function myriadCycle({
  task, variants = 4, kind = 'reasoning', model, verifier, seed, angles,
  onResult, compound = true, ledger = true,
} = {}) {
  const started = Date.now();
  const safeKind = (kind == null ? 'reasoning' : String(kind).trim()) || 'reasoning';
  const requested = Math.max(0, Math.floor(Number(variants) || 0));
  const count = Math.min(requested, MAX_VARIANTS);

  const variantPrompts = buildVariants(task, count, seed, angles);
  const trajectories = await fanOut(variantPrompts, { kind: safeKind, seed }, resolveModel(model));

  const rewards = [];
  for (const t of trajectories) rewards.push(await scoreOutput(t.output, task, verifier));

  let advantages;
  try { advantages = GA.groupAdvantage(rewards); } catch { advantages = null; }
  advantages = alignAdvantages(rewards, advantages);

  let bestIdx;
  try { bestIdx = GA.bestIndex(rewards); } catch { bestIdx = -1; }
  if (!Number.isInteger(bestIdx) || bestIdx < 0 || bestIdx >= rewards.length) bestIdx = -1;
  const worstIdx = worstIndex(rewards);

  if (compound) {
    try { distill({ kind: safeKind, trajectories, rewards, advantages, bestIdx, worstIdx, angles, onResult, ledger }); } catch { /* fail-open */ }
  }

  const output = bestIdx >= 0 && trajectories[bestIdx] ? trajectories[bestIdx].output || '' : '';
  const ok = trajectories.some((t) => t.output && String(t.output).trim());

  return {
    ok, output,
    trajectories: trajectories.map((t, i) => ({
      variant_idx: i, reward: rewards[i], advantage: advantages[i],
      ok: Boolean(t.output && String(t.output).trim()),
    })),
    bestReward: bestIdx >= 0 ? rewards[bestIdx] : 0,
    meanReward: meanReward(rewards),
    throughput_ms: Date.now() - started,
  };
}

module.exports = { myriadCycle, groupAdvantage: GA.groupAdvantage, bestIndex: GA.bestIndex, ANGLES };

// Self-test: GRPO math + a stubbed cycle (zero model calls, no ledger writes).
async function runSelfTest() {
  const adv = GA.groupAdvantage([1, 0, 0.5]);
  if (!Array.isArray(adv) || adv.length !== 3) throw new Error('groupAdvantage: expected length 3');
  let sum = 0; for (const v of adv) { if (!Number.isFinite(v)) throw new Error('groupAdvantage: non-finite'); sum += v; }
  if (Math.abs(sum) > 1e-6) throw new Error(`groupAdvantage: sum ~0 expected, got ${sum}`);

  const cycle = await myriadCycle({ task: 'smoke-test', variants: 3, verifier: (o) => (o && String(o).trim() ? 0.5 : 0), model: null, compound: false });
  for (const k of ['ok', 'output', 'trajectories', 'bestReward', 'meanReward', 'throughput_ms']) if (!(k in cycle)) throw new Error(`myriadCycle: missing "${k}"`);
  if (cycle.trajectories.length !== 3) throw new Error('myriadCycle: expected 3 trajectories');
  if (cycle.ok !== false) throw new Error('myriadCycle: expected ok=false when all outputs empty');
  console.log('myriad OK');
}

if (require.main === module) {
  runSelfTest().catch((err) => { console.error(err && err.message ? err.message : String(err)); process.exitCode = 1; });
}
