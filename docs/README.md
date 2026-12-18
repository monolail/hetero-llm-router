# HeteroLLM Router v0.3.0 — Routing Calculation Pipeline & Architecture Guide

**English** | [한국어](./README.ko.md)

This document details the complete mathematical and algorithmic pipeline of `HeteroLLM Router (v0.3.0)`—from semantic embedding extraction and non-linear RBF Kernel Ridge scoring to Dynamic N-Tier Soft-Zone utility optimization, quality-preserving Smart Fallback, real-model local self-calibration, and online feedback retraining.

---

## 1. End-to-End Routing Pipeline

```mermaid
flowchart TD
    S0["Step 0: Startup Setup - Dynamic N-Tier Auto-Zoning + RBF Kernel Ridge Fit"]
    Q["Incoming User Query - POST /v1/chat/completions"]
    C{"Step 1: Redis Exact Cache - SHA-256 Lookup"}
    HIT["Return Cached Response - 0 USD Cost"]
    EMB["Step 2: 256-Dim Semantic Embedding - text-embedding-3-small + 7-Day Cache"]
    KRR["Step 3: RBF Kernel Ridge Prediction - P(win_strong | q) & Target Tokens"]
    BLEND{"Nearest D_pref Similarity >= 0.90?"}
    BL["High-Similarity Feedback Blend - 55% to 75% Reference Weight"]
    UTIL["Step 4: Dynamic N-Tier Utility U(m, q) - Soft Zone Margin + Queue Overflow"]
    INFER["Step 5: Guarded Inference + Smart Fallback - Retry, Upward Escalation, Local Survival"]
    POST["Step 6: Telemetry & Online Retraining - TPS EMA, Prometheus, Instant Classifier Refit"]

    S0 -.-> KRR
    S0 -.-> UTIL
    Q --> C
    C -- "Hit" --> HIT
    C -- "Miss" --> EMB
    EMB --> KRR
    KRR --> BLEND
    BLEND -- "Yes" --> BL
    BLEND -- "No" --> UTIL
    BL --> UTIL
    UTIL --> INFER
    INFER --> POST
```

---

## 2. Step-by-Step Calculation Process

### Step 0. One-Time Startup Initialization

#### 2.1 Dynamic N-Tier Auto-Zoning (`v0.2.0+`)
Any number of models (`1` to `N`) registered in `config.yaml` are sorted ascending by `(params_b, cost_per_1m_tokens)` and automatically assigned non-overlapping difficulty zones via a logarithmic physical capability ceiling:

$$\text{ceiling}(p) = \text{clamp}\!\left(\frac{\ln(1 + p)}{\ln(1 + 100)},\; 0.08,\; 0.95\right)$$

* The strongest tier always extends to `1.00`, while lower tiers respect both their physical ceiling and minimum headroom for upper tiers.
* Default 3-tier reference pool:
  * `tier_1` (`qwen2.5:0.5b`, `0.5B`): `0.00 ~ 0.09` (ultra-simple edge tier & offline survival fallback)
  * `tier_2` (`gpt-6-luna`, `12.0B`): `0.09 ~ 0.56` (general explanations, translation, intermediate reasoning)
  * `tier_3` (`gpt-6.2-sol`, `250.0B`): `0.56 ~ 1.00` (complex coding, architecture, deep reasoning)
* Relative model capability score `capability_score` is mapped onto `[0.25, 0.95]` in log-parameter space:

$$\text{capability}_m = 0.25 + 0.70 \times \frac{\ln(1 + p_m) - \ln(1 + p_{\min})}{\ln(1 + p_{\max}) - \ln(1 + p_{\min})}$$

#### 2.2 Non-Linear RBF Kernel Ridge Training (`v0.2.1+`) & In-Memory Cache
On startup (and on `POST /v1/models/refresh`, which also live-reloads `config.yaml`), `data/d_pref_train.json` (~1,124 records: 1,004 multilingual Arena records + local self-calibration records) is loaded into `D_PREF_CACHE` and used to fit two closed-form RBF Kernel Ridge heads simultaneously:

* Gaussian RBF kernel on L2-normalized 256-dim embeddings ($\|x_i\|_2 = 1$):
  $$K(x_i, x_j) = \exp\!\left(-\gamma \cdot \|x_i - x_j\|_2^2\right) = \exp\!\left(-\gamma \cdot 2(1 - x_i^\top x_j)\right)$$
* Exact unpenalized-bias closed-form solution via Schur Complement on symmetric positive-definite $A = K + \lambda I_N$:
  $$A u_y = y, \qquad A u_1 = \mathbf{1}, \qquad b = \frac{\mathbf{1}^\top u_y}{\mathbf{1}^\top u_1}, \qquad \alpha = u_y - b u_1$$
* Two targets trained in one matrix solve:
  1. Difficulty head (`alpha_score`, `b_score`): $y_{\text{score}} = \text{label\_win\_s}$
  2. Token-length head (`alpha_tokens`, `b_tokens`): $y_{\text{tok}} = \ln(1 + \text{ideal\_tokens})$
* Default hyperparameters: `rbf_gamma = 0.50`, `kernel_lambda = 0.25` (`~82ms` fit, `~0.13ms` per-query inference with `numpy`).
* Supports 1-line mode switching in `config.yaml` (`"kernel_ridge"` | `"ridge"` | `"sw_ranking"`) for ablation experiments, with automatic fallback to linear Ridge if `numpy` is absent on large datasets (`N > 400`).

#### 2.3 Target Local Model Self-Calibration (`scripts/calibrate_local_tier.py`, `v0.3.0`)
Open-source preference benchmarks (`routellm/gpt4_dataset`) lack short elementary queries (`< 15` chars) and reflect 46B-class reference labels rather than sub-1B edge models. To close this domain gap without hardcoding rules in `main.py`, `scripts/calibrate_local_tier.py`:
1. Generates multilingual elementary candidates across 4 categories (symbolic arithmetic, verbal arithmetic, elementary word problems, greetings/basic facts).
2. Runs every candidate directly on the configured lowest local tier (`qwen2.5:0.5b` via Ollama).
3. Strictly grades actual outputs: empirically passed queries receive `label_win_s = 0.02` (`tier_1`), failed queries receive `label_win_s = 0.35` (`tier_2`), and merges them idempotently into `data/d_pref_train.json`.

---

### Step 1. Redis Exact Cache Lookup
Lowercases and whitespace-normalizes the incoming prompt, hashes it via SHA-256 (`cache:{hash}:{token_mode}`), and returns immediately on hit (`0 USD` cost, single-digit ms latency).

---

### Step 2. 256-Dim Query Embedding Extraction
Extracts semantic vector $q \in \mathbb{R}^{256}$ via OpenAI `text-embedding-3-small` with 7-day Redis embedding caching (local hash fallback if API is unreachable).

---

### Step 3. Difficulty Score & Target Token Prediction
1. Computes cosine similarities against all cached normalized training vectors $\hat{X}$ in one matrix-vector product, evaluates the RBF kernel vector $k(q)$, and predicts:
   $$P_{\text{krr}} = k(q)^\top \alpha_{\text{score}} + b_{\text{score}}, \qquad \hat{L}_{\text{krr}} = \exp\!\left(k(q)^\top \alpha_{\text{tokens}} + b_{\text{tokens}}\right) - 1$$
2. **High-Similarity Feedback Blend:** If the nearest `D_pref` vector has cosine similarity $\ge 0.90$, blends the nearest label with weight $\alpha_{\text{fb}} = \min(0.75,\; 0.55 + 2.0(\text{sim} - 0.90))$ so live `/ui` feedback takes immediate effect.
3. Clamps $P(\text{win}_{\text{strong}} \mid q) \in [0.001, 0.999]$ and `target_tokens` $\in [64, 2048]$, then sets `hard_limit_tokens = target_tokens * 1.25`.

---

### Step 4. Soft-Zone Utility Scoring $U(m, q)$ & Dynamic Overflow (`v0.3.0`)
For each registered model $m \in \{1, \dots, N\}$, the router reads real-time Redis `queue_tokens` and measured `measured_tps`:

1. **Qualification Check:** $P(\text{win}_{\text{strong}} \mid q) \le \text{tier\_max}_m$. Disqualified models receive `-100.0` penalty.
2. **Model Win Probability:**
   $$P(\text{win}_m \mid q) = \frac{1}{1 + \exp\!\left(-6.0 \cdot \left(\text{capability}_m - P(\text{win}_{\text{strong}} \mid q)\right)\right)}$$
3. **Estimated Latency & Cost:**
   $$\text{est\_latency}_m = \frac{\text{queued\_tokens}_m + \text{target\_tokens}}{\max(\text{measured\_tps}_m,\; 1.0)}, \qquad \text{est\_cost}_m = \frac{\text{cost\_per\_1M}_m \times \text{target\_tokens}}{1000.0}$$
4. **Proportional Soft Zone Margin Bonus (`v0.3.0`):**
   For non-strongest tiers inside `[tier_min, tier_max]`, defines an effective upper margin proportional to zone width:
   $$m_{\text{eff}} = \min\!\left(\text{zone\_soft\_margin},\; 0.15 \cdot (\text{tier\_max} - \text{tier\_min})\right)$$
   When $\text{tier\_max} - P_{\text{win\_s}} < m_{\text{eff}}$, `zone_bonus` decays linearly from `zone_match_bonus` (`0.75`) down to `zone_overflow_bonus` (`0.20`):
   $$\text{zone\_bonus}_m = 0.20 + (0.75 - 0.20) \cdot \frac{\text{tier\_max}_m - P_{\text{win\_s}}}{m_{\text{eff}}}$$
5. **Composite Utility:**
   $$U(m, q) = \text{zone\_bonus}_m + P(\text{win}_m \mid q) - \lambda_{\text{lat}} \cdot \text{est\_latency}_m - \lambda_{\text{cost}} \cdot \text{est\_cost}_m$$
   With $\lambda_{\text{lat}} = 0.035$ and $\lambda_{\text{cost}} = 0.060$, borderline high-difficulty prompts escalate smoothly to upper tiers and burst queues dynamically overflow to idle stronger models.

---

### Step 5. Guarded Inference & Quality-Preserving Smart Fallback (`v0.3.0`)
1. **Reasoning Token Buffer:** Non-strongest reasoning models use `max(hard_limit_tokens * 3, 2048)` with `reasoning_effort="low"`, eliminating `1024`-token reasoning starvation retries; empty `finish_reason="length"` responses trigger a single `max(cap * 2, 4096)` guardrail retry.
2. **Dynamic N-Tier Smart Fallback (`invoke_with_smart_fallback`):**
   * On transient errors (`408`, `429`, `500`, `502`, `503`, `504`, timeout, connection reset): waits `0.8s` and retries the **same tier once** to preserve cost and quality.
   * If retry fails (or non-transient error): traverses `upward + reversed(downward)`—**escalating to the closest stronger tier first** to protect answer quality, and downgrading to lower/local tiers (`tier_1`) only if all stronger API tiers fail.

---

### Step 6. Post-Inference Telemetry & Online Feedback Retraining
* Decrements original tier's `queue_tokens`, updates `measured_tps` via EMA (`0.7 * old + 0.3 * instant`), exports Prometheus `/metrics`, and caches non-empty responses in Redis.
* On `POST /v1/feedback`, updates `D_pref` via Dynamic N-Tier escalation (`min(curr_idx + 1, N - 1)`) and **immediately refits the full RBF Kernel Ridge classifier in memory**.

---

## 3. Version Evolution Benchmark (`v0.1.7` to `v0.3.0`)

Measured on the identical 90-query multilingual test set (`en_original` 30 + `ko_clean` 30 + `ko_noisy` 30, concurrency 5, cache bypassed) against standalone `gpt-6.2-sol` baseline:

| Version & Key Upgrade | Avg Quality (10) | Pass Rate (>=7) | API Cost Saving | Avg Latency (vs Baseline) | P95 Latency | Cross-Lang Consistency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.1.7` (Top-4 SW Ranking, 360) | `8.02` | — | `-73.6%` | `6.69s` (`+14.6%`) | `21.59s` | `23.3%` |
| `v0.2.0` (Linear Ridge, 1,004) | `8.40` | `85.6%` | `-75.2%` | `6.54s` (`-22.3%`) | `16.55s` | `50.0%` |
| `v0.2.1` (RBF Kernel + Smart Fallback) | `8.52+` | `87.8%` | **`-81.4%`** | `5.57s` (`-23.0%`) | **`13.92s`** | **`70.0%`** |
| **`v0.3.0`** (+ Soft Zone, Overflow & Self-Calibration) | **`8.97`** | **`94.4%`** | **`-71.0%`** | **`5.35s` (`-25.2%`)** | **`19.43s` (`-17.3%`)** | `56.7%` (dynamic overflow) |

---

## 4. Configuration Reference (`config.yaml`)

```yaml
routellm_params:
  scoring_mode: "kernel_ridge"  # "kernel_ridge" | "ridge" | "sw_ranking"
  rbf_gamma: 0.50               # RBF kernel bandwidth gamma
  kernel_lambda: 0.25           # L2 regularization for RBF Kernel Ridge
  ridge_lambda: 0.45            # L2 regularization for Linear Ridge
  gamma: 15.0                   # Similarity base (sw_ranking only)
  top_k_neighbors: 4            # Neighbor count (sw_ranking only)
  zone_match_bonus: 0.75        # In-zone utility bonus
  zone_overflow_bonus: 0.20     # Upper-tier overflow bonus
  zone_soft_margin: 0.05        # Upper-boundary soft decay margin (capped at 15% of zone width)
  lambda_latency: 0.035         # Latency penalty weight (seconds)
  lambda_cost: 0.060            # Cost penalty weight
  safety_buffer_ratio: 1.25     # Hard token limit multiplier
  min_tokens: 64                # Minimum target tokens
  max_tokens: 2048              # Maximum target tokens
```
