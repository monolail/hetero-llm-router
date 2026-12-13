# HeteroLLM Router

<p align="center">
  <strong>English</strong> | <a href="README.ko.md">한국어</a>
</p>

A multi-tier LLM routing middleware prototype that extends the [RouteLLM (arXiv:2406.18665)](https://arxiv.org/abs/2406.18665) preference-scoring formulation with real-time latency estimation, dynamic reasoning effort (`reasoning_effort`), token budget control, and Redis caching.

Rather than acting as a standalone end-user application, HeteroLLM Router sits in front of existing OpenAI SDK-compatible AI services as a **sidecar proxy**, reducing the cost and latency bottlenecks of routing every request to a single expensive flagship model.

## Monitoring Dashboard

![Grafana Dashboard](results/grafana_dashboard.png)

## Architecture

```mermaid
flowchart LR
    Client["Client Service (OpenAI SDK)"] --> GW["LLM Router Gateway (FastAPI)"]
    GW --> Cache{"Redis Cache"}
    Cache -->|Hit| Fast["Instant Response (0 USD)"]
    Cache -->|Miss| Score["RouteLLM Eq.9-12 + Latency & Token Engine"]
    Score --> T1["Tier 1: Local Edge (qwen2.5:0.5b)"]
    Score --> T2["Tier 2: Cloud Light (gpt-6-luna)"]
    Score --> T3["Tier 3: Cloud Strong (gpt-6.2-sol)"]
    GW --> Prom["Prometheus /metrics"] --> Graf["Grafana Dashboard"]
```

### How It Works
1. **Embedding & Preference-Based Difficulty Scoring:** Encodes incoming prompts with `text-embedding-3-small` and computes cosine-similarity-weighted scores against a 360-sample Korean/noisy augmented reference dataset (`data/d_pref_train.json`, derived from `routellm/gpt4_dataset`) to estimate the strong-model requirement probability `P(win_strong | q)` and target output token budget.
2. **Multi-Tier Eligibility Gating & Routing:** Enforces tier-specific difficulty zones to prevent under-routing complex queries to weaker models, then selects the optimal tier by balancing predicted win rate, expected latency from live per-node throughput (TPS), and token cost.
3. **Reasoning-Token Exhaustion Recovery & Online Feedback:** Automatically detects and recovers from empty responses caused by internal thinking tokens (`reasoning_tokens`) in GPT-6 reasoning models, while updating the preference dataset (`D_pref`) online via the `/ui` feedback banner.

## Benchmark Results (Prototype v0.5)

### 1. API Cost Reduction (90 Multilingual Queries, Concurrency 5, No Cache)

```mermaid
xychart-beta
    title "90-Query Total API Cost Comparison (USD)"
    x-axis ["Baseline (gpt-6.2-sol)", "3-Tier Router (No Cache)", "3-Tier Router (+25% Cache)"]
    y-axis "Total Cost (USD)" 0 --> 0.18
    bar [0.1567, 0.0414, 0.0379]
```

| Configuration | Completed (Empty Responses) | Total API Cost (USD) | Cost Reduction | Avg. Latency | Avg. Quality (LLM-as-a-Judge) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (`gpt-6.2-sol` only) | 90 / 90 (0) | $0.15666 | - | 5.84s | Reference (10.0) |
| 3-Tier Router (No Cache) | 90 / 90 (0) | $0.04138 | **-73.6%** | 6.69s | 8.02 / 10 |
| 3-Tier Router (Live + 25% Cache, 136 reqs) | 136 / 136 (0) | - ($0.21989 saved) | **-75.8%** | - | - |

### 2. Breakdown by Tier & Language (90 Queries: 30 EN / 30 Clean KO / 30 Noisy KO)

| Tier / Language | Requests | Cost Reduction | Avg. Quality Score (1–10) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `tier_2` (`gpt-6-luna`) | 55 (61.1%) | - | **8.71 / 10** | 92.7% pass rate (≥ 7/10); 8.89/10 on noisy Korean |
| `tier_3` (`gpt-6.2-sol`) | 24 (26.7%) | - | **9.33 / 10** | 95.8% pass rate (≥ 7/10) |
| `tier_1` (`qwen2.5:0.5b`) | 11 (12.2%) | - | 1.73 / 10 | Limited by ultra-small CPU model; scheduled for replacement |
| Original English (`en_original`) | 30 | **-71.7%** | 8.43 / 10 | - |
| Standard Korean (`ko_clean`) | 30 | **-76.9%** | 7.53 / 10 | - |
| Noisy Korean (`ko_noisy`) | 30 | **-71.6%** | 8.10 / 10 | Includes colloquialisms, typos, and Korean–English code-switching |

## Project Structure

```text
hetero-llm-router/
├── main.py                # FastAPI router gateway, RouteLLM scoring engine, and /metrics endpoint
├── config.yaml            # 3-tier model pool and routing hyperparameter configuration
├── docker-compose.yml     # Prometheus + Grafana monitoring stack
├── .env.example           # Environment variable template for API keys
├── data/                  # Augmented datasets based on routellm/gpt4_dataset (Train 360 / Test 90)
├── scripts/               # build_dataset.py (augmentation), benchmark.py (evaluation & LLM judge)
├── results/               # Benchmark CSVs, per-language Q&A JSON logs, and dashboard screenshots
└── monitoring/            # Prometheus configuration and auto-provisioned Grafana dashboard JSON
```

## Quick Start

### 1. Prerequisites
- Python 3.11+ and `uv`
- Redis (`redis-server`)
- Ollama (optional, for local Tier 1: `ollama pull qwen2.5:0.5b`)
- Docker & Docker Compose (optional, for the Grafana monitoring stack)

### 2. Installation & Configuration
```bash
git clone https://github.com/monolail/hetero-llm-router.git
cd hetero-llm-router

cp .env.example .env
# Add your actual OPENAI_API_KEY to .env

uv sync
```

### 3. Start the Router Server
```bash
uv run uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```
- Interactive Test & Feedback UI: `http://localhost:8000/ui`
- API Documentation (Swagger): `http://localhost:8000/docs`
- Prometheus Metrics: `http://localhost:8000/metrics`

### 4. Integrate with Existing Services (OpenAI SDK Compatible)
Point `base_url` to the router gateway and set `model="auto"`:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-required"
)

response = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Explain the difference between cloud computing and on-premises infrastructure."}]
)
print(response.choices[0].message.content)
```

### 5. Launch Monitoring & Run Benchmarks
```bash
# Start Prometheus (:9090) and Grafana (:3000, default credentials: admin/admin)
docker compose up -d

# Run the 90-query comparison benchmark, save per-language Q&A logs, and score with LLM-as-a-Judge
uv run python scripts/benchmark.py --mode compare --concurrency 5 --judge
```

## Current Limitations & Roadmap (v0.6)
- **Tier 1 Lightweight Model Upgrade:** Address the quality (1.73/10) and latency (12.38s) bottleneck observed with the local `0.5B` model in v0.5 by replacing it with an ultra-lightweight cloud model or a stronger local model and applying short-query-only filtering.
- **Reasoning Token Buffer Optimization:** Raise the `tier_2` minimum reasoning token cap from `1024` to `2048` to eliminate retry overhead.
- **Learned Routing Classifier:** Upgrade from simple Top-K embedding similarity to a lightweight trained classifier (Ridge / Logistic Regression) to improve multilingual routing consistency.
- **Streaming & Packaging:** Add `stream: true` support along with Docker image and PyPI packaging.

## References
- Ong et al., *RouteLLM: Learning to Route LLMs with Preference Data*, ICLR 2025 ([arXiv:2406.18665](https://arxiv.org/abs/2406.18665))
