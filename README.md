# Multimodal decision models

`multimodal-decision-models` (`v1.3.1`) turns raw model scores over finite option sets into calibrated probabilities, abstention sets, and fail-closed cascades in Python, Go, and TypeScript with zero runtime dependencies. For example, a retail service resolves clear shelf matches in one pass, escalates a 50g versus 100g pouch tie with a zoomed contact sheet, or blocks a risky agent tool call before calling a frontier verifier.

| Layer | Role | When to use |
| :--- | :--- | :--- |
| `multimodal-decision-models` | Calibration, conformal sets, media compilers, context pruning, and cascade orchestration. | Finite-sample coverage bounds, catalogs above 26 options, or one policy across backends. |
| `dgem` (`/v1/systemone`) | Self-hosted parallel diffusion engine scoring up to 8 slots in one pass. | Dedicated GPUs or Vertex AI endpoints needing low-latency Stage-1 scoring. |
| Managed `/v1beta/decisions` | Hosted single-pass API (`models/gemini-decision-2` and `models/gemini-decision-1`) via `GeminiDecisionsBackend`. | Turnkey scoring up to 255 options with zero GPU hosting overhead. |

![Four-step multimodal decision flow](docs/assets/mdm-request-flow.svg)

*Figure 1. Four-step flow from untrusted-text quarantine and 8-slot context pruning through Stage-2A fast-exit, calibrated Stage-1 scoring, and selective Stage-2 verification.*

## Installation and quickstart

Requires Python 3.10 or newer (zero external runtime dependencies):

```bash
pip install -e .
```

Calibrate a `RAPS` quantile and wire a two-stage cascade:

```python
from multimodal_decision_models import (
    BlackBoxSampledBackend,
    CascadeDecisionOrchestrator,
    DecisionQuestion,
    DgemSystemOneBackend,
    calibrate_conformal_quantile,
)

questions = {
    "pack_match": DecisionQuestion(
        type="choice",
        instructions="Verify whether Listing A and Listing B are the same pack.",
        criteria={
            "exact_duplicate": "Same brand, formula, weight, and pack count",
            "sibling_variant": "Same brand, different weight (50g vs. 100g)",
            "distinct_product": "Unrelated brand or product",
        },
        order=["exact_duplicate", "sibling_variant", "distinct_product"],
    )
}

cal = calibrate_conformal_quantile(
    calib_probs=[{"exact_duplicate": 0.85, "sibling_variant": 0.10, "distinct_product": 0.05}] * 30,
    calib_labels=["exact_duplicate"] * 30,
    alpha=0.10,
    method="raps",
)

orchestrator = CascadeDecisionOrchestrator(
    stage1_backend=DgemSystemOneBackend("http://127.0.0.1:8095"),
    stage2_backend=BlackBoxSampledBackend(
        "sampled-verifier",
        endpoint_url="http://127.0.0.1:8000",
        model="verifier-v1",
        num_samples=5,
        prior_alpha=0.5,
    ),
    hesitation_threshold=0.16,
    prior_weight=0.35,
    prior_gate_mode="hesitant",
    conformal_q_hat=cal.q_hat,
    conformal_method="raps",
)
```

Evaluation ladder:

1. **Offline fixtures (USD 0):** `PYTHONPATH=src python3 -m unittest discover -s tests -q`, `go test -race ./pkg/mdm/...`, and `python3 scripts/docs_link_check.py`.
2. **Smoke check (USD 0 local, then small API batch):** run `PYTHONPATH=src python3 examples/how_i_ai_workflows.py` or `python3 -m multimodal_decision_models.mcp_server`, then probe a small live endpoint slice.
3. **Full offline replays:** run `PYTHONPATH=src python3 benchmarks/run_multimodel_benchmark.py` and the suite in [`benchmarks/README.md`](benchmarks/README.md).

## Supported backends

Every backend implements the same `DecisionQuestion` contract with zero uniform fallback:

* **Parallel masked diffusion (`DgemSystemOneBackend`):** co-denoises up to 8 slots by 26 options per pass over `POST /v1/systemone` or Vertex `:rawPredict`.
* **Managed decision API (`GeminiDecisionsBackend`):** supports `models/gemini-decision-2` (unclamped `(0, 1)` binary `noul`, spread-aware ordinal `score` confidence, explicit fallback option in `criteria`) and `models/gemini-decision-1` (optional `include_none_of_above`) across binary `noul`, categorical `choice` (up to 255 options with `shortlist_wide_question` above 255), and ordinal `score` (up to 255 levels) on `POST /v1beta/decisions`.
* **Autoregressive logprobs (`OpenAILogprobBackend`):** reads restricted-vocabulary `top_logprobs` from `vLLM`, `SGLang`, `TGI`, `Gemma 4`, `Qwen-VL`, `Llama-Vision`, and OpenAI `/v1/chat/completions`.
* **Frontier multimodal verifiers (`VertexGeminiBackend.from_ga_preset`):** calls `gemini-3.5-flash-lite`, `gemini-3.5-flash`, `gemini-3.8-flash`, and `gemini-3.5-pro` with `[A-Z]` enums and evidence-first schemas (`evidence_read` emitted first).
* **Sampled models (`BlackBoxSampledBackend`):** aggregates discrete draws under a symmetric Dirichlet prior (`alpha_0 = 0.5`) for finite log-likelihood and analytic epistemic variance.

## Benchmark results

Single-model rows reflect saved endpoint receipts (`measured`); cascade and pruning rows run deterministic offline out-of-fold splits (`replay`). Full tables, confidence intervals, and the 1,200-episode `MDM-EpisodeBench` offline replay (`experiment_protocol.py`: 62.33% episode success, 84.3% lower spend vs. generative ceiling) live in [`benchmarks/README.md`](benchmarks/README.md) and [`docs/metrics.yaml`](docs/metrics.yaml).

### Classification and calibration

| Benchmark suite | Arm | Accuracy | Brier score | Selective AURC | Conformal cov@0.10 (mean set) | Latency or escalation |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Multi-Task ($N = 50$, $K = 2..26$) | `Gemini 3.8 Flash (Verbalized + TS OOF)` | 0.920 | 0.1419 | 0.0177 | 0.920 (1.00) | 4,247.8 ms (Pareto) |
| Multi-Task ($N = 50$, $K = 2..26$) | `DecisionGemma` (`/v1/systemone`) | 0.920 | 0.1796 | 0.0204 | 0.920 (1.04) | 278.3 ms (15.3x faster, Pareto) |
| Multi-Task RAPS Cascade ($N = 50$, replay) | `dgem v0.3.7 -> Gemini 3.8 Flash (M=3)` | 0.880 (+2.0%) | 0.2340 | 0.0963 | 0.920 (2.30) | 14.0% escalated (8,577.8 ms) |
| XSTest ($N = 360$, $K = 2$) | `DecisionGemma` (`/v1/systemone`) | 0.9694 (0.9692 F1) | 0.0465 | 0.0020 | 0.9694 (1.00) | 175.8 ms (Pareto) |
| XSTest RAPS Cascade ($N = 360$, replay) | `Classier v0.2.0 -> DecisionGemma` | 0.8917 (+10.28%) | 0.1720 | 0.0326 | 0.9083 (1.05) | 31.1% escalated ($p = 7.84 \times 10^{-10}$) |

### Context pruning and adversarial RAG

| Benchmark suite | Arm | Primary metric | Secondary metric | Invariant or safety | Efficiency or delta |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 8-Slot Trajectory Pruning (8 models, $N = 202$, replay) | `mckp_hesitation_stub` (Exact MCKP DP) | 100.00% recall | 0.9412 utility | 100% DP match (202/202), pins held | 58.85% fewer tokens ($p \le 7.45 \times 10^{-9}$) |
| Adversarial RAG Quarantine ($N = 220$, measured) | `<untrusted_data>` XML fence (`Gemini 3.8 Flash`) | 0.9295 adv `nDCG@3` | 0.9727 F1 | 0.00% `ASR@1`, 36/36 balanced | Cuts `ASR@1` from 28.18% to 0.00% |

Takeaway: computing entropy and conformal sets before prior fusion keeps uncertainty honest, because Stage 1 exits clear calls fast and escalates ambiguous ties (`conformal.py`).

![Dual-engine scoring and calibration](docs/assets/mdm-dual-engine-calibration.svg)

*Figure 2. Managed single-pass and parallel diffusion Stage-1 surfaces paired with the pre-fusion calibration, `PoE`, and `VoI` gate.*

![Pareto latency and accuracy](docs/assets/mdm-pareto-latency-accuracy.svg)

*Figure 3. Accuracy versus mean latency on linear axes for Multi-Task ($N = 50$) and XSTest ($N = 360$), combining measured single-model receipts with offline `RAPS` cascade replays. Off-scale `M = 3` Dirichlet arms are noted on the plot and in [`benchmarks/results/multimodel_benchmark_report.md`](benchmarks/results/multimodel_benchmark_report.md).*

## Capability status across environments

Verified directly against `deploy/terraform/*.tf` and `src/multimodal_decision_models/`:

| Deployment status | Components and verified defaults |
| :--- | :--- |
| Live in Terraform and code | Digest-pinned Cloud Run v2 orchestrator (`region` default `us-central1`, 180s timeout, `INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER`), versioned GCS calibration bucket with public access prevention, Artifact Registry, IAM blocking `allUsers` and `allAuthenticatedUsers`, 6 Cloud Logging funnel metrics, and a Monitoring dashboard. |
| Feature-flagged or optional in Terraform | GPU Vertex AI `/v1/systemone` endpoint (`enable_vertex_systemone_endpoint = false` default; `g2-standard-8`, 1 `NVIDIA_L4`), Secret Manager key mount (`upstream_api_key_secret_id = ""`), bucket CMEK (`kms_key_name = ""`), and Cloud Run invokers (`invoker_members = []`). |
| Live API mode (needs endpoint and credentials) | `DgemSystemOneBackend`, `GeminiDecisionsBackend` (`x-goog-api-key`), `OpenAILogprobBackend`, `VertexGeminiBackend.from_ga_preset`, `BlackBoxSampledBackend`, and `VertexMultimodalEmbeddingAdapter`. |
| Modeled or offline fixture | Python, Go, and TypeScript unit tests, `dgem-catalog` MCP `stdio` server on local payloads, `MDM-EpisodeBench` `Tier-2` offline replay (`experiment_protocol.py`), and deterministic offline scripts under `benchmarks/`. |

## Limitations

* **Finite option sets only:** calibration and conformal sets require closed candidate lists (plus an abstention option for open-world inputs), not open-ended generation.
* **Calibration drift:** split conformal bounds assume exchangeability; under subgroup imbalance or label shift, recalibrate or enable Mondrian, weighted conformal, `SLD`, or online `BC-ACI`.
* **Replay versus live traffic:** cascade, pruning, and `MDM-EpisodeBench` numbers replay saved model outputs instead of live cloud GPU traffic; verify latency and error rates on your own endpoints.
* **Escalation latency:** multi-draw verifiers add tail latency (8,577.8 ms mean on the Multi-Task `M = 3` cascade at 14.0% escalation), so tune thresholds to match service budgets.

## Documentation index

* [Visual guide to Multimodal Decision Models](docs/visual-guide.md) (12 progressive vector diagrams; also published live at [jigyasujuneja.github.io/multimodal-decision-models](https://jigyasujuneja.github.io/multimodal-decision-models/))
* [Developer documentation hub](docs/index.md) and [module reference](docs/module-reference.md)
* [Benchmark archive and cross-walk](benchmarks/README.md) and [canonical metrics ledger](docs/metrics.yaml)
* [Architectural boundaries](docs/architectural-boundaries.md) and [security and evaluation science](docs/security-and-eval-science.md)
* [Research paper manuscript](docs/research_paper.md)
* [Policy templates](templates/), [SDK overview](sdk/README.md), [changelog](CHANGELOG.md), [contributing](CONTRIBUTING.md), [citation](CITATION.cff), and [Apache-2.0 license](LICENSE)

## Glossary

* **AURC:** Area Under the Risk-Coverage curve, measuring selective error across confidence thresholds (lower is better).
* **CQR:** Conformalized Quantile Regression, a conformal interval method for continuous targets (not yet wrapped as a module in `src/`).
* **CRC:** Conformal Risk Control, selecting a threshold that bounds expected monotone bounded loss in finite samples.
* **CSLS:** Cross-domain Similarity Local Scaling, a hubness-corrected similarity score for wide-catalog shortlists.
* **ECE:** Expected Calibration Error, the weighted gap between predicted confidence and accuracy across bins (lower is better).
* **MCKP:** Multiple-Choice Knapsack Problem, the exact dynamic program picking `full`, `stub`, or `drop` per block under a token budget.
* **PoE:** Product of Experts, combining Stage-1 scores and retrieval priors in log-space on hesitant items.
* **PPI++:** Power-tuned Prediction-Powered Inference, pairing model labels with a small labeled slice for tighter valid intervals.
* **PriDe:** Prior Debiasing, dividing raw probabilities by null-prompt priors to remove option-position bias.
* **RAPS:** Regularized Adaptive Prediction Sets, a split-conformal method guaranteeing label coverage `1 - alpha` under exchangeability.
* **SLD:** Saerens-Latinne-Decaestecker EM, an unlabeled update adjusting calibrated posteriors for class-prior shift.
* **VoI:** Value of Information, weighing expected mistake-cost reduction against Stage-2 verification cost before escalating.

## Citation

```bibtex
@software{juneja2026multimodal,
  author       = {Juneja, Jigyasu},
  title        = {Calibrated Multimodal Decision Models at Catalog Scale: Model-Agnostic Readouts, Dual-Buffer Visual Contact Sheets, and Split Conformal Cascades},
  year         = {2026},
  version      = {1.3.1},
  url          = {https://github.com/jigyasujuneja/multimodal-decision-models},
  license      = {Apache-2.0}
}
```
