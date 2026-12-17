# HeteroLLM Router v0.2.0 — Routing Calculation Pipeline & Architecture Guide

**English** | [한국어](./README.ko.md)

This document details the end-to-end mathematical and algorithmic pipeline of `HeteroLLM Router (v0.2.0)`—from query embedding and difficulty/token prediction to dynamic N-Tier utility scoring, guarded inference, and online feedback retraining—along with key upgrades introduced over `v0.1.7`.

---

## 1. End-to-End Routing Pipeline

```mermaid
flowchart TD
    S0["Step 0: One-Time Startup Setup<br/>Dynamic N-Tier Auto-Zoning + Closed-Form Ridge Training"]
    Q["Incoming User Query<br/>POST /v1/chat/completions"]
    C{"Step 1: Redis Exact Cache<br/>SHA-256 Lookup"}
    HIT["Return Cached Response<br/>0 USD Cost / Single-Digit ms Latency"]
    EMB["Step 2: 256-Dim Semantic Embedding<br/>text-embedding-3-small + 7-Day Redis Cache"]
    RIDGE["Step 3: Closed-Form Ridge Prediction<br/>Predict P(win_strong | q) & Target Tokens"]
    BLEND{"Nearest D_pref Similarity >= 0.90?"}
    BL["High-Similarity Feedback Blend<br/>(55%~75% Weight on Feedback Reference)"]
    UTIL["Step 4: Dynamic N-Tier Candidate Evaluation<br/>Qualification + Latency + Cost Utility U(m, q)"]
    INFER["Step 5: Guarded Model Inference<br/>Queue Tracking + Reasoning Buffer (>=2048) + Fallback"]
    POST["Step 6: Telemetry & Online Learning<br/>TPS EMA + Prometheus Metrics + Instant Ridge Refit on Feedback"]

    S0 -.-> RIDGE
    S0 -.-> UTIL
    Q --> C
    C -- "Hit" --> HIT
    C -- "Miss" --> EMB
    EMB --> RIDGE
    RIDGE --> BLEND
    BLEND -- "Yes" --> BL
    BLEND -- "No" --> UTIL
    BL --> UTIL
    UTIL --> INFER
    INFER --> POST
```

---

## 2. Step-by-Step Calculation Process

### Step 0. One-Time Startup Initialization

#### 2.1 Dynamic N-Tier Auto-Zoning `[Improved in v0.2.0]`
* **Previous (`v0.1.7`):** Hardcoded 3-tier structure with manual zone boundaries (`0.00~0.30`, `0.30~0.65`, `0.65~1.00`) in `config.yaml`.
* **Improved (`v0.2.0`):** Supports any number of models (`1` to `N`) listed in `config.yaml`. On startup, models are automatically sorted by `(params_b, cost_per_1m_tokens)` and assigned difficulty zones using a logarithmic physical capability ceiling:

$$\text{ceiling}(p) = \text{clamp}\!\left(\frac{\ln(1 + p)}{\ln(1 + 100)},\; 0.08,\; 0.95\right)$$

* The strongest tier always extends to `1.00`, while lower tiers are bounded by their physical capability ceiling while preserving minimum headroom for upper tiers.
* Example with the default 3-model pool:
  * `tier_1` (`qwen2.5:0.5b`, `0.5B`): `0.00 ~ 0.09` (protects the ultra-small local model for trivial greetings and short lookups only)
  * `tier_2` (`gpt-6-luna`, `12.0B`): `0.09 ~ 0.56` (general explanations, translation, intermediate reasoning)
  * `tier_3` (`gpt-6.2-sol`, `250.0B`): `0.56 ~ 1.00` (complex coding, architecture, deep reasoning)
* Each model's relative `capability_score` is mapped onto `[0.25, 0.95]` on a log-parameter scale:

$$\text{capability}_m = 0.25 + 0.70 \times \frac{\ln(1 + p_m) - \ln(1 + p_{\min})}{\ln(1 + p_{\max}) - \ln(1 + p_{\min})}$$

#### 2.2 Closed-Form L2 Ridge Training & In-Memory Caching `[Improved in v0.2.0]`
* **Previous (`v0.1.7`):** No trained classifier; every incoming request fetched and parsed the full `D_pref` JSON list from Redis.
* **Improved (`v0.2.0`):** At startup, `data/d_pref_train.json` (360 augmented preference samples, 256-dim embeddings) is cached in memory (`D_PREF_CACHE`) and used to fit two closed-form L2 Ridge regression heads simultaneously:
  * Objective (with L2 regularization $\lambda = 0.45$ on mean-centered $X_c, y_c$):
    $$\min_w \|X_c w - y_c\|_2^2 + \lambda \|w\|_2^2$$
  * **Difficulty Head (`w_score`, `b_score`):** target $y_{\text{score}} = \text{label\_win\_s}$
  * **Token-Length Head (`w_tokens`, `b_tokens`):** target $y_{\text{tok}} = \ln(1 + \text{ideal\_tokens})$
  * Automatically selects the **Primal** form ($(X_c^\top X_c + \lambda I_D)^{-1}$) when $D \le N$ or the **Dual** form ($(X_c X_c^\top + \lambda I_N)^{-1}$) when $N < D$.
  * Uses `numpy` BLAS acceleration when available and falls back seamlessly to a built-in pure-Python Cholesky solver (`A = L L^T`) with machine-precision parity (`~1e-16` difference) and zero mandatory numerical dependencies.

---

### Step 1. Redis Exact Cache Lookup
* The incoming prompt is lowercased, whitespace-normalized, and hashed with SHA-256 (`cache:{hash}:{token_mode}`).
* **Cache Hit:** Returns immediately without calling any LLM (`0 USD` cost, single-digit millisecond latency).
* **Cache Miss:** Proceeds to Step 2.

---

### Step 2. Query Embedding Extraction
* Calls OpenAI `text-embedding-3-small` (`dimensions = 256`) to extract the semantic vector $q \in \mathbb{R}^{256}$.
* Embeddings are cached in Redis for 7 days to eliminate redundant embedding API calls (with local hash-based fallback if the API is unreachable).

---

### Step 3. Difficulty Score & Target Token Prediction `[Core Upgrade in v0.2.0]`
* **Previous (`v0.1.7`, SW Ranking):** Computed a similarity-weighted average over only the `Top-4` nearest neighbors in `D_pref`. Because predictions depended heavily on 1–2 noisy neighbors, equivalent English and Korean prompts frequently routed to different tiers (`23.3%` cross-language consistency; `6` high-difficulty `tier_3` queries misrouted to `tier_1`).
* **Improved (`v0.2.0`, Closed-Form Ridge + Feedback Blend):**
  1. Predicts query difficulty and expected output length via single dot products against L2-normalized $\hat{q}$:
     $$P_{\text{ridge}} = w_{\text{score}}^\top \hat{q} + b_{\text{score}}, \qquad \hat{L}_{\text{ridge}} = \exp\!\left(w_{\text{tokens}}^\top \hat{q} + b_{\text{tokens}}\right) - 1$$
  2. **High-Similarity Feedback Blend:** If a near-identical reference exists in `D_pref` with cosine similarity $\ge 0.90$ (for example, a query just corrected via `/ui`), blends the nearest reference label with the Ridge prediction using $\alpha = \min(0.75,\; 0.55 + 2.0 \cdot (\text{sim} - 0.90))$:
     $$P(\text{win}_{\text{strong}} \mid q) = \alpha \cdot y_{\text{nearest}} + (1 - \alpha) \cdot P_{\text{ridge}}$$
  3. Clamps $P(\text{win}_{\text{strong}} \mid q)$ to `[0.001, 0.999]` and `target_tokens` to `[min_tokens(64), max_tokens(2048)]`, then computes `hard_limit_tokens = target_tokens * safety_buffer_ratio` (`1.25`).

---

### Step 4. Candidate Utility Scoring $U(m, q)$ & Model Selection
For every registered model $m \in \{1, \dots, N\}$, the router reads real-time Redis telemetry (`queue_tokens`, measured `measured_tps`) and computes four quantities:

1. **Qualification Check (`qualified`):** Checks whether $P(\text{win}_{\text{strong}} \mid q) \le \text{tier\_max}_m$.
   * Disqualified models receive a `-100.0` penalty so underpowered tiers cannot be selected for difficult queries.
2. **Model Win Probability (`p_win_m`):** Estimates the probability that model $m$ satisfactorily handles the query:
   $$P(\text{win}_m \mid q) = \frac{1}{1 + \exp\!\left(-6.0 \cdot \left(\text{capability}_m - P(\text{win}_{\text{strong}} \mid q)\right)\right)}$$
3. **Estimated Latency (`est_latency_sec`):** Combines current in-flight queued tokens and the incoming request's target tokens:
   $$\text{est\_latency}_m = \frac{\text{queued\_tokens}_m + \text{target\_tokens}}{\max(\text{measured\_tps}_m,\; 1.0)}$$
4. **Estimated Cost (`est_cost`):** Scales model unit price (USD per 1M tokens) by predicted output length:
   $$\text{est\_cost}_m = \frac{\text{cost\_per\_1M}_m \times \text{target\_tokens}}{1000.0}$$

Qualified models are ranked by the composite utility function $U(m, q)$, and the **highest-scoring model** is selected:

$$U(m, q) = \text{zone\_bonus}_m + P(\text{win}_m \mid q) - \lambda_{\text{lat}} \cdot \text{est\_latency}_m - \lambda_{\text{cost}} \cdot \text{est\_cost}_m$$

* `zone_bonus_m`: `+1.0` when $P(\text{win}_{\text{strong}} \mid q)$ falls inside `[tier_min, tier_max]`, or `+0.2` when an upper tier absorbs a lower-zone query.
* Default weights: $\lambda_{\text{lat}} = 0.020$, $\lambda_{\text{cost}} = 0.060$.

---

### Step 5. Guarded Inference & Reasoning Token Buffer `[Improved in v0.2.0]`
* Increments Redis `queue_tokens:{tier_id}` by `target_tokens` and dispatches the request to Ollama (local) or OpenAI-compatible APIs.
* Dynamically scales `reasoning_effort` (`low` / `medium`) for OpenAI reasoning models based on $P(\text{win}_{\text{strong}} \mid q)$.
* **Reasoning Token Starvation Fix (`v0.2.0`):**
  * **Previous:** Mid-tier `gpt-6-luna` used a `1024`-token minimum cap, causing internal `reasoning_tokens` to exhaust the budget and trigger `4096`-token retries (inflating P95 latency to `21.93s`).
  * **Improved:** Raised the non-strongest reasoning model cap to `max(hard_limit_tokens * 3, 2048)` across all tiers generically, preventing premature reasoning exhaustion.
* Retains an automatic single-retry guardrail (`max(cap * 2, 4096)`) if an empty response (`content == ""`, `finish_reason == "length"`) still occurs, plus automatic fallback to `tier_1` if an external API call fails.

---

### Step 6. Post-Inference Telemetry & Online Retraining `[Improved in v0.2.0]`
* **Telemetry & State Update:**
  * Decrements `queue_tokens` upon completion.
  * Updates real-time node throughput via exponential moving average: `updated_tps = 0.7 * old_tps + 0.3 * instant_tps`.
  * Exports request counts, latency histograms, token breakdowns (prompt / visible completion / reasoning), and USD savings to Prometheus `/metrics`, and caches non-empty responses in Redis.
* **Real-Time Feedback Retraining (`POST /v1/feedback`):**
  * **Previous (`v0.1.7`):** Relied on a hardcoded 3-tier escalation dictionary (`tier_1 -> tier_2 -> tier_3`) and only updated Redis records.
  * **Improved (`v0.2.0`):** Dynamically escalates via `next_idx = min(curr_idx + 1, len(AUTO_TIERS) - 1)` for any N-Tier configuration and **immediately refits the full Ridge classifier in memory (tens of milliseconds)** so feedback generalizes across semantically related queries right away.

---

## 3. Summary of Upgrades (`v0.1.7` vs `v0.2.0`)

| Component | `v0.1.7` (Baseline Prototype) | `v0.2.0` (Upgraded Architecture) | Impact |
| :--- | :--- | :--- | :--- |
| Tier Pool | Fixed 3 tiers + manual zone thresholds | Fully dynamic N-Tier + `params_b` auto-zoning | Zero code changes for 1–N models; shields ultra-small (`0.5B`) tiers from hard prompts |
| Difficulty & Token Scoring | `Top-4` cosine similarity average (`SW Ranking`) | Full-dataset Closed-Form L2 Ridge + high-similarity feedback blend | Reduces neighbor noise, improves cross-language consistency and tier accuracy |
| Preference Dataset Access | Redis `lrange` + JSON parsing per request | In-memory `D_PREF_CACHE` synced on refresh/feedback | Eliminates per-request Redis deserialization overhead |
| Mid-Tier Reasoning Cap | Hardcoded `tier_2` cap at `1024` tokens | Generalized non-strongest reasoning cap at `>= 2048` | Eliminates `reasoning_tokens=1024` retry latency spikes |
| Online Feedback Loop | Fixed 3-tier escalation table; record append only | Dynamic N-Tier escalation + instant Ridge retraining | Generalizes user corrections beyond exact-match prompts |

---

## 4. Key Hyperparameters (`config.yaml`)

```yaml
routellm_params:
  scoring_mode: "ridge"      # "ridge" (trained Ridge) | "sw_ranking" (legacy Top-K ablation)
  ridge_lambda: 0.45         # L2 regularization strength (recommended: 0.3~0.6)
  gamma: 15.0                # Similarity weighting base (sw_ranking mode only)
  top_k_neighbors: 4         # Neighbor count (sw_ranking mode only)
  lambda_latency: 0.020      # Estimated latency (seconds) penalty weight
  lambda_cost: 0.060         # Estimated cost penalty weight
  safety_buffer_ratio: 1.25  # Safety multiplier applied to predicted target tokens
  min_tokens: 64             # Minimum target token budget
  max_tokens: 2048           # Maximum target token budget
```
