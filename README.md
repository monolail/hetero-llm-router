# HeteroLLM Router (v0.4.0)

**English** | [한국어](./README.ko.md)

**Dynamic N-Tier Multi-Model LLM Routing Middleware**

An OpenAI-compatible routing proxy middleware (supporting both non-streaming and real-time SSE `stream: true`) that predicts incoming query difficulty and target output tokens in sub-millisecond time, then routes each request across a heterogeneous pool of local edge and cloud LLMs based on parameter scale, unit cost, real-time Redis queue depth, and measured throughput (`TPS`) to jointly minimize API cost and response latency.

* Detailed Routing Math & Pipeline Guide: [English](./docs/README.md) | [한국어](./docs/README.ko.md)

---

## 1. Key Features

* **Dynamic N-Tier Auto-Zoning:** Register any number of models (`1` to `N`) across Ollama and OpenAI-compatible APIs in `config.yaml`. The router automatically sorts models by `(params_b, cost_per_1m_tokens)` and derives difficulty zones via a logarithmic physical capability ceiling.
* **Non-Linear RBF Kernel Ridge Classifier (`scoring_mode: "kernel_ridge"`):** Trained in closed form (Schur Complement exact unpenalized bias, `~0.13ms` inference with `numpy`) over 1,004 multilingual/noisy `routellm/gpt4_dataset` samples combined with real-model local self-calibration data on 256-dim embeddings.
* **Soft Zone Margin & Dynamic Queue Overflow (`U(m, q)`):** Applies a zone-width-proportional soft bonus decay (`eff_margin`) near tier ceilings to smoothly escalate borderline hard queries, while increasing latency sensitivity (`lambda_latency = 0.035`) to overflow burst traffic to idle upper tiers.
* **OpenAI-Compatible Real-Time SSE Streaming (`stream: true`, `v0.4.0`):** Supports live token-by-token `text/event-stream` delivery across OpenAI API, local Ollama, and Redis cache hits, with `X-Router-*` pre-stream headers, live `TTFT` (Time To First Token) measurement, and pre-first-token Smart Fallback.
* **Quality-Preserving Smart Fallback:** On transient API failures (`503`/`429`/timeout), retries the same tier once after `0.8s`, then escalates to the closest stronger tier first to protect response quality, falling back to local `tier_1` only if all external API tiers fail.
* **Reasoning Token Buffer Guardrail:** Protects GPT-5/6 reasoning models from silent empty responses (`reasoning_tokens` starvation) with a `>= 2048` token floor for non-strongest reasoning tiers and single-retry automatic recovery (`>= 4096`).
* **Real-Time Observability & Online Retraining:** Exports Prometheus metrics (`/metrics`) with a pre-provisioned Grafana dashboard and refits the classifier immediately on live user feedback via `/ui` or `POST /v1/feedback`.

---

## 2. System Architecture

```mermaid
flowchart LR
    Client["Client App / Web UI (SSE)"] --> API["HeteroLLM Router (FastAPI :8000)"]
    API --> Cache{"Redis Exact Cache"}
    Cache -- "Hit" --> Client
    Cache -- "Miss" --> Emb["Embedding (256-dim)"]
    Emb --> KRR["RBF Kernel Ridge Classifier"]
    KRR --> Util["Dynamic N-Tier Utility U(m, q)"]
    Util --> T1["tier_1: Local Ollama (qwen2.5:0.5b)"]
    Util --> T2["tier_2: Mid API (gpt-6-luna)"]
    Util --> T3["tier_3: Strong API (gpt-6.2-sol)"]
    T1 --> Metrics["Prometheus /metrics + Grafana"]
    T2 --> Metrics
    T3 --> Metrics
```

---

## 3. Benchmark Results & Version Evolution

Evaluated on the identical 90-query multilingual test set (30 English originals + 30 clean Korean + 30 noisy/colloquial Korean, cache bypassed) against standalone `gpt-6.2-sol` (Baseline). Answer quality was scored from 1 to 10 by `gpt-6.2-sol` (LLM-as-a-Judge).

### 3.1 Version & Stress-Test Progression

| Version & Experiment | Avg Quality (10) | Pass Rate (>=7) | API Cost Saving | Avg Latency (vs Baseline) | P95 Latency (vs Baseline) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v0.1.7` (Top-4 SW Ranking, 360, `c=5`) | `8.02` | — | `-73.6%` | `6.69s` (`+14.6%` slower) | `21.59s` (`+11.1%` slower) |
| `v0.2.0` (Linear Ridge, 1,004, `c=5`) | `8.40` | `85.6%` | `-75.2%` | `6.54s` (`-22.3%`) | `16.55s` (`-46.0%`) |
| `v0.2.1` (RBF Kernel + Smart Fallback, `c=5`) | `8.52+` | `87.8%` | **`-81.4%`** | `5.57s` (`-23.0%`) | **`13.92s` (`-46.4%`)** |
| **`v0.3.0`** (+ Soft Zone, Overflow & Calibration, `c=5`) | **`8.97`** | **`94.4%`** | **`-71.0%`** | **`5.35s` (`-25.2%`)** | **`19.43s` (`-17.3%`)** |
| **`v0.3.0 / v0.4.0` Stress** (`3x` Burst, `c=15`) | **`8.82`** | **`91.1%`** | **`-68.7%`** (`-85.8%` w/ cache) | **`4.49s` (`-23.9%`)** | **`15.67s` (`-17.3%`)** |

* **`c=5` Quality by Language (`v0.3.0`):** English `9.20 / 10`, Noisy Korean `9.00 / 10`, Clean Korean `8.70 / 10` (`83/90 = 92.2%` scored `>= 8`, `70/90 = 77.8%` scored `9–10`, zero `1–3` failures).
* **`3x` High-Concurrency Stress (`c=15`):** Zero errors and zero empty responses under 15 concurrent requests; `9` deep-zone `tier_2` queries (`p_win <= 0.51`) dynamically overflowed to idle `tier_3` during the 4,000-token queue spike, holding `tier_2` P95 latency to `10.02s` (overall median `2.92s`) while preserving `8.82 / 10` quality (`38/90` scored `10/10`) and `-68.7%` uncached (`-85.8%` with 50% Redis cache hit) API cost savings.
* **Configurable Operating Profiles:** Tuning `zone_soft_margin` and `lambda_latency` in `config.yaml` lets operators switch without code changes between a **Cost-First Profile (`-81.4%` cost)** and a **Quality & Speed Profile (`8.97/10`, `-71.0%` cost, `-25.2%` latency)**.

### 3.2 Cost & Quality Charts

```mermaid
xychart-beta
    title "90-Query API Cost Comparison (USD)"
    x-axis ["Baseline (Sol)", "v0.1.7 (Top-4)", "v0.2.0 (Ridge)", "v0.2.1 (RBF)", "v0.3.0 (c5)", "Stress (c15)"]
    y-axis "Total Cost (USD)" 0 --> 0.17
    bar [0.1555, 0.0414, 0.0384, 0.0290, 0.0451, 0.0483]
```

```mermaid
xychart-beta
    title "Average LLM-as-a-Judge Quality Score (out of 10)"
    x-axis ["v0.1.7 (Top-4)", "v0.2.0 (Ridge)", "v0.2.1 (RBF)", "v0.3.0 (c5)", "Stress (c15)"]
    y-axis "Score" 7.0 --> 9.5
    bar [8.02, 8.40, 8.52, 8.97, 8.82]
```

### 3.3 Live Grafana Monitoring Dashboard

![Grafana Dashboard](results/grafana_dashboard.png)

---

## 4. Repository Structure

```text
hetero-llm-router/
├── main.py                        # FastAPI router engine (RBF Kernel Ridge, Dynamic N-Tier, Smart Fallback, SSE Streaming)
├── config.yaml                    # Model pool & routing hyperparameters
├── docker-compose.yml             # Prometheus + Grafana observability stack
├── pyproject.toml                 # uv dependencies & package version
├── .env.example                   # API key template (.env excluded via .gitignore)
├── data/
│   ├── d_pref_train.json          # Multilingual preference + local self-calibration training set
│   └── d_pref_test.json           # Held-out 90-query group-split test set
├── scripts/
│   ├── build_dataset.py           # routellm/gpt4_dataset augmentation & --keep-test builder
│   ├── calibrate_local_tier.py    # Real-model self-calibration against local Ollama tier
│   └── benchmark.py               # Baseline vs Router benchmark & LLM-as-a-Judge evaluator
├── monitoring/                    # Prometheus scrape config & Grafana auto-provisioned dashboard
├── results/                       # Benchmark CSVs (c5, c15), language-split Q&A JSONs, dashboard capture
└── docs/
    ├── README.md                  # Detailed routing math & pipeline guide (English)
    └── README.ko.md               # Detailed routing math & pipeline guide (Korean)
```

---

## 5. Quick Start

### 5.1 Prerequisites
* Python 3.11+ and `uv`
* Redis server (`127.0.0.1:6379`)
* Ollama for the local `tier_1` edge model (e.g., `ollama pull qwen2.5:0.5b`)
* OpenAI API key (or any OpenAI-compatible API endpoint)
* (Optional) Docker & Docker Compose for Prometheus + Grafana monitoring

### 5.2 Install & Run
```bash
git clone https://github.com/monolail/hetero-llm-router.git
cd hetero-llm-router

cp .env.example .env
# Add your OPENAI_API_KEY inside .env

uv sync
uv run uvicorn main:app --host 0.0.0.0 --port 8000
```

* Interactive Web UI (Live SSE Streaming + Feedback Loop): `http://localhost:8000/ui`
* Swagger OpenAPI Docs: `http://localhost:8000/docs`
* Prometheus Metrics Endpoint: `http://localhost:8000/metrics`

### 5.3 Launch Monitoring Stack (Optional)
```bash
docker compose up -d
# Grafana: http://localhost:3000 (default admin / admin)
# Prometheus: http://localhost:9090
```

### 5.4 Dataset Augmentation, Self-Calibration & Benchmarking
```bash
# 1. Build multilingual augmented dataset (use --keep-test to preserve the held-out test set)
uv run python scripts/build_dataset.py --keep-test

# 2. Run real-model local tier self-calibration (optional)
uv run python scripts/calibrate_local_tier.py

# 3. Live-reload config.yaml and refit classifier without server restart
curl -X POST http://127.0.0.1:8000/v1/models/refresh

# 4. Run Baseline vs Router benchmark (c5 standard or c15 stress) with LLM-as-a-Judge
uv run python scripts/benchmark.py --mode compare --concurrency 5 --judge
uv run python scripts/benchmark.py --mode compare --concurrency 15 --judge
```

### 5.5 Drop-In OpenAI SDK Integration (Streaming & Non-Streaming)
Point any existing OpenAI client to the router `base_url` with `model="auto"`:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="router-local",
)

# Real-time SSE streaming (v0.4.0)
stream = client.chat.completions.create(
    model="auto",
    stream=True,
    messages=[{"role": "user", "content": "Explain the difference between cloud and on-premise servers."}],
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

---

## 6. Reference
* Ong et al., *RouteLLM: Learning to Route LLMs with Preference Data*, ICLR 2025 (`arXiv:2406.18665`)
