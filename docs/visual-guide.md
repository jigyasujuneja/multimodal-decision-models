# How Multimodal Decision Models work

A 12-diagram walkthrough of calibration, joint conformal gating, exact MCKP
trajectory pruning, and prompt-injection quarantine on top of any vision or
language model. Snapshot: `v1.3.1`, source registry:
[docs/metrics.yaml](metrics.yaml), updated: `2026-12-07`.

Web edition: [GitHub Pages visual
guide](https://jigyasujuneja.github.io/multimodal-decision-models/).

Put the same model weights inside four different decision wrappers and you get
four very different systems. One spends over four seconds returning uncalibrated
JSON. Another finishes in 278 ms, flags ambiguous cases, isolates hostile text,
and emits an audit receipt:

![Four decision wrappers around the same model weights](assets/guide/fig01_four_setups.svg)

All 12 diagrams share one tonal palette: cobalt blue for model backends, teal
for calibration, indigo for conformal prediction sets, amber for state and
pruning, crimson for risk and quarantine, and green for verified bounds.

All metrics and file pointers are pinned to v1.3.1 (docs/metrics.yaml) and
labeled by evidence bucket: Measured (live endpoint receipts), Replay
(deterministic offline execution over locked receipts), or Modeled (controlled
zero-RNG simulation).

## Decision harness

A vision or language model maps pixels and tokens to uncalibrated logits. On its
own, it does not know your false-allow penalty, your subgroup coverage target,
or which substring arrived from an untrusted file:

![Decision harness equation: model weights plus calibrate, gate, and guard](assets/guide/fig02_harness_equation.svg)

The model weights score candidate options. The decision harness wraps those
scores in three orthogonal layers: Calibrate (align probabilities), Gate
(abstain or escalate on ambiguity), and Guard (fence untrusted input and log
deterministic receipts).

Teams rarely turn on all five layers on day one. Each step in the ladder below
addresses one specific failure mode:

![Five-layer MDM adoption ladder](assets/guide/fig03_complexity_ladder.svg)

## 1. Request trace

To make the five stages concrete, trace a coding-agent tool call asking to run
pytest tests/test_math.py. The pipeline stays on the left; the concrete state at
each boundary sits on the right:

![Worked request trace for a pytest tool call](assets/guide/fig04_worked_trace.svg)

The harness escalates instead of guessing. Although allow has the largest raw
logit, both allow (0.58) and ask (0.39) remain inside the 90% conformal set C(x)
after calibration. Whenever |C(x)| exceeds 1, the router calls the Stage-2
verifier.

```python
# Core entry points in src/multimodal_decision_models/ (v1.3.1)
envelope = wrap_canary_untrusted_envelope(raw_doc)           # security.py:L173
kept = prune_agent_context_blocks(blocks, budget=2048)       # context_pruner.py:L131
probs = pre_gated_bayesian_poe_fusion(model_logits, weights) # calibration.py:L113
cset = conformal_prediction_set(probs, q_hat=q_hat)          # conformal.py:L457
```

## 2. Calibration and fusion

Raw probabilities drift in two repeatable ways: option-order bias (favoring
whichever choice appears first) and overconfidence (emitting 0.99 when right 80%
of the time). mdm corrects both before setting any escalation threshold:

![Calibration and pre-gated Product of Experts fusion](assets/guide/fig05_calibration_ece.svg)

Cyclic permutation debiasing (PriDe) removes position bias, out-of-fold
temperature scaling softens overconfident logits, and pre-gated Product of
Experts (PoE) fuses multiple engines in log-probability space. On the
LocalLLaMA/typed-decisions replay slice (n=500), expected calibration error
drops from 0.1655 to 0.0486.

## 3. Joint conformal sets

Production decisions usually fill several slots at once. Grading five slots
independently at 90% coverage drops the chance that all five are simultaneously
right toward 0.9^5 (about 59%). Joint calibration scores the worst slot across
the whole tuple:

![Joint conformal prediction sets and Mondrian quantiles](assets/guide/fig06_joint_conformal.svg)

On the same n=500 replay slice, five-slot joint coverage rises from 60.42%
(independent) to 97.92% (joint). Mondrian per-subgroup quantiles stop frequent
classes from hiding rare-class errors: MDM-EpisodeBench replay (n=3,600 turns)
achieves 89.72% against a 90.0% target.

## 4. Trajectory pruning

Long agent sessions accumulate noisy command logs quickly. Dropping old turns
blindly erases constraints, while cutting the tail drops the error message. mdm
treats pruning as a Multiple-Choice Knapsack Problem (MCKP) solved with exact
dynamic programming:

![Exact MCKP trajectory pruning](assets/guide/fig07_mckp_compaction.svg)

Pinned blocks stay verbatim (100.00% required-block recall), low-value blocks
compress into hesitation stubs, and exact DP matches the optimal subset on 202
of 202 trajectories (replay, p <= 7.45e-9). Context length drops by 58.85% while
retaining 0.9412 task utility.

## 5. Prompt quarantine

Retrieved documents, tickets, and source files can carry hostile instructions or
fake closing tags. Single-pass regex replacement fails on nested or mixed-case
tags; mdm applies linear-time O(N) XML escaping inside a random nonce canary
envelope:

![Linear-time XML escaping inside a canary nonce envelope](assets/guide/fig08_xml_quarantine.svg)

On the Adversarial RAG Quarantine benchmark (n=220, measured on Gemini 3.8 Flash
across 36 balanced cells), attack success at rank 1 falls from 28.18% unfenced
to 0.00% fenced at 0.9727 F1. Caveat: fencing protects text inside the prompt;
OS sandboxing is still required for unread hooks.

## 6. Benchmarks and stacks

On a linear millisecond scale (Multi-Task Calibration, n=50, K from 2 to 26
classes), DecisionGemma matches Gemini 3.8 Flash accuracy at 92.0% while running
15.3x faster:

![Mean decision latency comparison on a linear millisecond scale](assets/guide/fig09_latency_bars.svg)

Across multi-turn runs on MDM-EpisodeBench Tier-2 (n=3,600 turns, 600 test
episodes, replay), resolving 69.1% of turns on the fast path and escalating
30.9% reduces mean episode cost by 84.3% while lifting episode success by 17.7
percentage points:

![Episode cost and success comparison on MDM-EpisodeBench Tier-2](assets/guide/fig10_cost_and_success.svg)

Because the harness sits outside model weights, mdm pairs with local dgem
gateways, managed Decisions API endpoints, or custom model adapters. The matrix
and trade-off table below summarize where each layer fits:

![Capability matrix comparing raw prompt, dgem, managed API, and MDM](assets/guide/fig11_visual_matrix.svg)

| Stack | Best fit | Main trade-off |
| :--- | :--- | :--- |
| **Raw LLM prompt** | Quick prototypes and open-ended generation | No calibration, slow (~4.2 s verbalized), exposed to prompt injection |
| **dgem** | Self-hosted local or Cloud Run single-pass serving | Requires hosting weights; no joint conformal tuples or MCKP pruner |
| **Managed Decisions API** | Turnkey hosted /v1beta/decisions without GPU ops | Managed endpoint only; client-side cascades and fencing live in mdm |
| **mdm (this repo)** | Production routing with bounded risk across Py, Go, TS, MCP | Needs a labeled calibration split to fit T and conformal q_hat |

## 7. System anatomy

All five subsystem modules connect back to the swappable core from Figure 2.
Model weights sit at the center, surrounded by focused components that turn raw
logits into calibrated, guarded decisions:

![Complete five-module MDM harness anatomy](assets/guide/fig12_complete_anatomy.svg)

Limitations: the n=50 multi-task latency benchmark spans 11 clusters, so
small-sample confidence intervals are wide; EpisodeBench and typed-decisions
numbers are offline replays over locked receipts, not live traffic; and the
v1.1.0 security suite (10/10 studies, n=1,000) is a zero-RNG modeled evaluation.
Recalibrate thresholds on your own labeled split before enabling auto-execution.
