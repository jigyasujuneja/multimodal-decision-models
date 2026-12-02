# A visual guide to Multimodal Decision Models

How calibration, conformal gating, trajectory pruning, and prompt fencing turn raw model weights into bounded decision systems. Snapshot: `v1.3.1` (`f8cba51`), metrics source: [metrics.yaml](metrics.yaml), updated `2026-12-02`.

Put the same model weights inside four different decision wrappers and you get four very different systems. One burns four seconds returning overconfident JSON. Another exits in 278 ms, flags ambiguous cases, blocks prompt injection, and leaves an audit receipt:

![fig01 four setups](assets/guide/fig01_four_setups.svg)

This visual guide walks through multimodal-decision-models (mdm) from the ground up in 12 diagrams. Every diagram reuses one color legend: pale mint for the harness, periwinkle for model weights, black bricks for core controls, teal for calibration, gold for state, purple for sets or pruned stubs, and dashed red for risk gates.

All numbers and file links are pinned to snapshot v1.3.1 (base commit f8cba51) and tagged by evidence bucket: Measured (live endpoint receipts), Replay (offline execution over locked receipts), or Modeled (controlled zero-RNG simulation).

## What is a decision harness?

By itself, a language or vision model maps pixels and tokens to uncalibrated logits. It has no notion of your false-allow cost, your subgroup error targets, or which part of the prompt came from an untrusted file:

![fig02 harness equation](assets/guide/fig02_harness_equation.svg)

The model weights score candidate options. The decision harness wraps those scores in three invariant layers: Calibrate (align probabilities), Gate (abstain or escalate when uncertain), and Guard (isolate untrusted input and log deterministic receipts).

You do not need every layer on day one. Each step in the ladder below answers one concrete production failure mode:

![fig03 complexity ladder](assets/guide/fig03_complexity_ladder.svg)

## 1. Tracing one request end to end

To make those five steps concrete, trace a single coding-agent tool call asking to run pytest tests/test_math.py. On the left is the harness pipeline; on the right is the exact payload at each stage:

![fig04 worked trace](assets/guide/fig04_worked_trace.svg)

Notice why the harness escalates instead of guessing. The raw score favors allow, yet after calibration both allow (0.58) and ask (0.39) remain inside the 90% conformal set C(x). Whenever |C(x)| exceeds 1, the router hands off to a stronger verifier.

```python
# Core entry points in src/multimodal_decision_models/ (v1.3.1)
envelope = wrap_canary_untrusted_envelope(raw_doc)           # security.py:L173
kept = prune_agent_context_blocks(blocks, budget=2048)       # context_pruner.py:L131
probs = pre_gated_bayesian_poe_fusion(model_logits, weights) # calibration.py:L113
cset = conformal_prediction_set(probs, q_hat=q_hat)          # conformal.py:L457
```

## 2. Calibration and dual-engine fusion

Raw model probabilities fail in two predictable ways: option-order bias (picking A over B just because A appears first) and overconfidence (printing 0.99 when right 80% of the time). mdm fixes both before gating:

![fig05 calibration ece](assets/guide/fig05_calibration_ece.svg)

Cyclic permutation debiasing (PriDe) removes order bias, out-of-fold temperature scaling softens overconfident logits, and pre-gated Product of Experts (PoE) fuses multiple backends in log-probability space. On the LocalLLaMA/typed-decisions replay slice (n=500), expected calibration error drops from 0.1655 to 0.0486.

## 3. Joint conformal sets and subgroup fairness

Real decisions rarely have one binary slot. If you grade five slots independently at 90% coverage, the chance that all five are right together plunges toward 0.9^5 (about 59%). Joint calibration scores the worst slot across the whole tuple:

![fig06 joint conformal](assets/guide/fig06_joint_conformal.svg)

On the same n=500 replay slice, five-slot joint coverage rises from 60.42% (independent) to 97.92% (joint). Adding Mondrian per-subgroup quantiles keeps easy classes from masking high error rates on rare classes: MDM-EpisodeBench replay (n=3,600 turns) reaches 89.72% against a 90.0% target.

## 4. Compressing multi-turn trajectories with MCKP

Multi-turn agent traces accumulate verbose tool logs quickly. Dropping old turns blindly loses critical constraints, while truncating the tail hides the failure message. mdm models pruning as a Multiple-Choice Knapsack Problem (MCKP) solved with exact dynamic programming:

![fig07 mckp compaction](assets/guide/fig07_mckp_compaction.svg)

Every pinned block stays intact (100.00% required-block recall), redundant blocks shrink to compact hesitation stubs, and exact DP matches the optimal subset on 202 of 202 trajectories (replay, p <= 7.45e-9). Context length drops by 58.85% while keeping 0.9412 of full-context utility.

## 5. Isolating untrusted text before scoring

When a classifier reads retrieved web pages, tickets, or source files, hostile text can mimic instructions or inject closing delimiter tags. A naive string replace breaks on nested tags; mdm uses a single-pass O(N) XML escape plus a random nonce canary:

![fig08 xml quarantine](assets/guide/fig08_xml_quarantine.svg)

On the Adversarial RAG Quarantine benchmark (n=220, measured on Gemini 3.8 Flash across 36 balanced cells), attack success at rank 1 drops from 28.18% unfenced to 0.00% fenced while holding 0.9727 F1. Caveat: prompt fencing only protects against data that enters the prompt; OS sandboxing is still required for unread hooks.

## 6. Comparing latency, cost, and stacks

First, compare measured single-request latency on a linear millisecond scale (Multi-Task Calibration, n=50, K from 2 to 26 classes). DecisionGemma matches Gemini 3.8 Flash accuracy at 92.0% while running 15.3x faster:

![fig09 latency bars](assets/guide/fig09_latency_bars.svg)

Next, compare a full multi-turn agent run on MDM-EpisodeBench Tier-2 (n=3,600 turns, 600 test episodes, replay). Routing 69.1% of turns on the fast path and escalating 30.9% cuts episode cost by 84.3% while lifting episode success by 17.7 percentage points:

![fig10 cost and success](assets/guide/fig10_cost_and_success.svg)

Because the harness sits cleanly outside model weights, mdm pairs with local dgem gateways, managed Decisions API endpoints, or any custom model backend. Here is how the four options compare structurally:

![fig11 visual matrix](assets/guide/fig11_visual_matrix.svg)

| Stack | Best fit | Main trade-off |
| :--- | :--- | :--- |
| **Raw LLM prompt** | Quick prototypes and open-ended text tasks | No calibration, slow (~4.2 s verbalized), vulnerable to prompt injection |
| **dgem** | Self-hosted local or Cloud Run single-pass serving | Requires hosting weights; no joint conformal tuples or MCKP pruner |
| **Managed Decisions API** | Turnkey hosted /v1beta/decisions without GPU ops | Managed surface only; client-side cascades and fencing live in mdm |
| **mdm (this repo)** | Production routing with bounded risk across Py, Go, TS, MCP | Needs a labeled calibration split to fit T and conformal q_hat |

## 7. Complete anatomy

Stepping back, every diagram in this guide snaps onto the same core box from Figure 2. The model weights stay pluggable in the center; the five numbered modules around it turn raw logits into calibrated, guarded decisions:

![fig12 complete anatomy](assets/guide/fig12_complete_anatomy.svg)

Limitations to keep in mind: n=50 multi-task latency spans 11 clusters, so treat wide confidence intervals cautiously; EpisodeBench and typed-decisions numbers are offline replays over locked receipts, not live traffic; and the v1.1.0 security suite (10/10 studies, n=1,000) is a zero-RNG modeled check. Re-calibrate thresholds on your own labeled slice before turning on auto-execution.

## What's next

- Read [quickstart-and-paradigms.md](quickstart-and-paradigms.md) to run a local offline example.
- Inspect [metrics.yaml](metrics.yaml) for full sample counts, clusters, and benchmark report links.
