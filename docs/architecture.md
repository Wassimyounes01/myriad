# MYRIAD — Architecture

MYRIAD is self-play for LLM agents. Given a task, it proposes K attempts along fixed, distinct reasoning angles, fans them out through any model you inject, scores each with a DETERMINISTIC verifier you control (never a model grading its own work), and computes each attempt's group-relative advantage with critic-free GRPO. The best variant is the answer; the spread becomes a lesson you can distill into a policy. No gradient step, no training loop, no judge model — just structured variation plus grounded scoring, fail-open at every stage.

## Flow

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

## How it fits together

MYRIAD is a self-play cycle over a shared GRPO primitive. `lib/group-advantage.cjs` is a pure, dependency-free critic-free advantage: given K rewards it returns Â = (R−μ)/σ (guarded so it never emits NaN/Infinity), plus mean and bestIndex. `lib/myriad.cjs::myriadCycle({ task, variants, model, verifier, ... })` runs one round: PROPOSE builds K prompts by appending fixed ordered angles to the task (deterministic — no random temperature); FAN-OUT calls your injected `model` function per variant (sequentially, so a heavy model channel is never oversubscribed) or, if none is given, resolves MYRIAD_MODEL, else fans out to empty outputs; SCORE runs your deterministic `verifier(output, task)` clamped to [0,1] (default: a bounded non-empty heuristic — never a model grading itself); GROUP-ADVANTAGE normalizes the rewards; DISTILL records the group (advantages + best/worst lessons) through an optional sink you pass as `onResult`, and/or appends to a ./data ledger. It returns the best variant's output plus per-trajectory rewards and advantages. Every stage past the group-advantage require is lazy and fail-open: a missing model, throwing verifier, or absent sink degrades rather than crashing the cycle.

## Extending it

Every capability is a self-contained module. To add your own, follow the contract the existing
modules use and wire it into the entry point. Keep it portable — config via `.env`, no hardcoded
paths, no personal accounts.

## Design principles

1. **Deliberate variation, not random.** K fixed angles make the population reproducible and meaningful — you can reason about what each attempt tried.
2. **Grounded reward, never self-judged.** The verifier is yours (a test, a checker); a model never scores its own work.
3. **A signal without a training run.** Critic-free GRPO turns the K rewards into advantages you can distill — no gradient step, no infra.
4. **Fail-open everywhere.** Missing model, broken verifier, absent sink — each degrades gracefully; a cycle never crashes.
