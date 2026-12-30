<!-- MYRIAD — white-label. No personal or company identifiers in this file by design. -->

<p align="center">
  <img src="assets/hero.svg" alt="MYRIAD" width="100%">
</p>

<h1 align="center">🎲 MYRIAD</h1>

Ask for several possible answers and let a rule you trust score each one. This works especially well when you can check a result with a calculation or a test.

## What if only three of the six answers pass?

The example asks for a prime number between 10 and 20. Of six guesses, `11`, `13` and `17` pass the check. The demo returns `11` and shows the score of every attempt, including the three failures.

- **Extract a structured record** — Score candidate answers against required fields and allowed values. See which attempts came closest when none satisfied every rule.
- **Check a calculation** — Recompute the expected total from the inputs and score each proposed answer against it. A confident explanation alone earns no credit under that rule.

> [!TIP]
> Run `node examples/demo.cjs` and compare `best output` with `mean reward` to see how often the sample answers passed.

The best candidate can still be wrong if all attempts fail. Check the winning score before accepting the answer.

## Pick a packing plan that meets both limits

A single chat answer can sound convincing even when its arithmetic is wrong. Asking another assistant which plan sounds best may leave the same mistake intact.

**Worked example** — You need 24 items in no more than four boxes. Available boxes hold four or six items and must be full. Score each candidate with a rule that checks box size, item total and box count. Feed the verifier six boxes of four, three boxes of six, and four boxes of six. Only the last plan satisfies every condition.

**What you gain** — Inspect the individual rewards and confirm the selected answer scores 1. If no proposal passes, treat the highest score as a draft.

**When to keep it simple** — Use arithmetic directly for this small example. Several model calls make more sense for complex proposals that are easy to test.

[Compare related tools](../../../genesis-suite/blob/codex/initial-release/TOOLS.md) · [Test against your current workflow](../../../genesis-suite/blob/codex/initial-release/WORKFLOWS.md)

<details>
<summary><strong>Technical overview</strong></summary>

<p align="center">
  <b>Propose K varied attempts at one task, score them with a deterministic verifier, and compound the group-relative advantage — critic-free self-play, no training run.</b><br>
  <sub>MYRIAD is self-play for LLM agents. Given a task, it proposes K attempts along fixed, distinct reasoning angles, fans them out through any model you inject, scores each with a DETERMINISTIC verifier you control (never a model grading its own work), and computes each attempt's group-relative advantage with critic-free GRPO. The best variant is the answer; the spread becomes a lesson you can distill into a policy. No gradient step, no training loop, no judge model — just structured variation plus grounded scoring, fail-open at every stage.</sub>
</p>

</details>

<p align="center">
<img src="https://img.shields.io/badge/license-MIT-F25C7A" alt="MIT">
<img src="https://img.shields.io/badge/node-%3E%3D18-F25C7A" alt="node >= 18">
<img src="https://img.shields.io/badge/self--hosted-%240%20to%20run-F25C7A" alt="$0 to run">
</p>

<p align="center">
<code>self-play</code> · <code>reinforcement-learning</code> · <code>grpo</code> · <code>verifier</code> · <code>llm-agents</code> · <code>zero-deps</code>
</p>

---

## Why MYRIAD

Sampling a model once gives you one draw from its distribution. MYRIAD turns one task into a small population: K attempts along fixed angles (direct, step-by-step, adversarial, minimal, …) so the variation is deliberate and reproducible, not random temperature. Each attempt is scored by a verifier YOU write — a unit test, a checker, an exact-match — so the reward is grounded, never a model judging itself. GRPO then normalizes the rewards into group-relative advantages (Â = (R−μ)/σ) with no learned critic, giving you a clean training signal you can distill into a policy (pairs beautifully with a task-level RL brain). The best variant is your answer; the worst is a labeled negative. It's the compounding core of self-improving agents, in two files, with no training infrastructure.

---

## What it does

| Module | What it does | Signal |
|---|---|---|
| **self-play cycle** | Propose K angle-varied attempts → fan-out → deterministic score → GRPO advantage → distill | one task, K draws |
| **group-advantage** | Critic-free GRPO normalization Â = (R−μ)/σ over the K rewards | pure, deterministic |

---

## Architecture

```mermaid
flowchart LR
    T["task"] --> P["propose K\nfixed angles"]
    P --> F["fan-out\n(your model)"]
    F --> S["deterministic\nverifier → reward"]
    S --> GA["GRPO advantage\nÂ = (R−μ)/σ"]
    GA --> B["best variant\n= answer"]
    GA --> D["distill\n(policy sink)"]
    classDef acc fill:#4a1f2b,stroke:#F25C7A,color:#fff;
    class S acc;
    class GA acc;
```

---

## Quickstart

```bash
# 1. no install needed — pure Node builtins
node lib/group-advantage.cjs        # GRPO self-test
node lib/myriad.cjs                  # self-play smoke test (stubbed model, no calls)

# 2. run a real self-play cycle with a deterministic verifier
node examples/demo.cjs

# 3. in your code
#   const { myriadCycle } = require('./lib/myriad.cjs');
#   const r = await myriadCycle({ task, variants: 6,
#     model: async (prompt) => callYourLLM(prompt),
#     verifier: (out, task) => scoreIt(out, task) });   // -> { output, bestReward, trajectories }
```

> MYRIAD only makes model calls when you inject a `model` function (or set MYRIAD_MODEL); with no model it fans out to empty outputs so the cycle logic stays testable and $0. An optional ./data ledger records cycles for a distill step; it's gitignored and auto-created. Every stage is fail-open — a cycle never crashes.

---

## See it run

<p align="center">
  <img src="assets/product.svg" alt="MYRIAD — product shot" width="100%">
</p>

---

## Repository layout

```
myriad/
├── lib/
│   ├── myriad.cjs           ← the self-play cycle (propose → fan-out → score → GRPO → distill)
│   └── group-advantage.cjs  ← critic-free GRPO advantage (pure math + self-test)
├── examples/
│   ├── demo.cjs             ← a real cycle with a deterministic verifier, best-variant selection
│   └── model-echo.cjs       ← a zero-dep example model function (swap for a real LLM)
└── data/                    ← optional cycle ledger for distillation (gitignored, auto-created)
```

---

## Concepts

| Concept | Meaning |
|---|---|
| **Self-play cycle** | Propose K attempts at one task → fan out → score deterministically → compute group advantage → distill the winners. |
| **Angle-varied proposals** | Each attempt approaches the task from a different declared angle, so the group explores instead of cloning itself. |
| **Deterministic verifier** | YOU supply the scorer — a test, a checker, a measurable outcome. The system never grades its own homework. |
| **Group advantage** | Critic-free GRPO normalization Â = (R−μ)/σ over the K rewards — relative signal with no critic model. |
| **Distill sink** | Winners (and their advantages) flow to an optional onResult sink plus a ./data ledger for downstream learning. |
| **Injectable model** | A model function or MYRIAD_MODEL env — the cycle runs end-to-end with an empty stub, $0. |

---

## Design principles

1. **Deliberate variation, not random.** K fixed angles make the population reproducible and meaningful — you can reason about what each attempt tried.
2. **Grounded reward, never self-judged.** The verifier is yours (a test, a checker); a model never scores its own work.
3. **A signal without a training run.** Critic-free GRPO turns the K rewards into advantages you can distill — no gradient step, no infra.
4. **Fail-open everywhere.** Missing model, broken verifier, absent sink — each degrades gracefully; a cycle never crashes.

---

<p align="center"><sub>MYRIAD · propose · verify · compound · MIT</sub></p>
