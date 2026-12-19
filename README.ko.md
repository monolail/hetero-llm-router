# HeteroLLM Router (v0.4.0)

[English](./README.md) | **한국어**

**Dynamic N-Tier Multi-Model LLM Routing Middleware**

들어오는 사용자 질의의 난이도와 적정 출력 토큰 수를 밀리초(ms) 단위로 예측하고, 등록된 이기종(Local Edge + Cloud API) LLM 풀의 파라미터 체급·단가·실시간 대기열(`Redis Queue`)·실측 속도(`TPS`)를 종합해 최적의 모델로 자동 라우팅하는 OpenAI 호환 프록시 미들웨어(일반 응답 및 실시간 SSE `stream: true` 지원)입니다.

* 상세 계산 파이프라인 및 수식 문서: [English Guide](./docs/README.md) | [한국어 가이드](./docs/README.ko.md)

---

## 1. 주요 특징

* **완전 동적 N-Tier 자동화 (`Dynamic N-Tier Auto-Zoning`):** `config.yaml`에 1개부터 N개까지 임의의 모델(Ollama, OpenAI 호환 API 등)을 등록하면 파라미터 규모(`params_b`)와 단가 순으로 자동 정렬하고, 물리적 체급 상한식을 통해 담당 구역(Zone)을 자동 산출합니다.
* **비선형 RBF Kernel Ridge 분류기 (`scoring_mode: "kernel_ridge"`):** `routellm/gpt4_dataset` 기반 다국어·노이즈 증강 데이터(1,004건)와 타깃 로컬 모델 자가 캘리브레이션 데이터를 결합해 256차원 의미 임베딩 공간에서 난이도 승률과 목표 토큰 수를 폐형식(Closed-Form, `numpy` 기준 추론 약 `0.13ms`)으로 예측합니다.
* **Soft Zone Margin & 실시간 과부하 분산 (`U(m, q)`):** 티어 상한선 직전 구간에서 보너스를 비례 감쇠(`eff_margin`)시켜 경계선 고난도 질의를 자연스럽게 승격하고, 동시 트래픽 폭주 시 실시간 대기열(`queue_tokens`)과 실측 `TPS`를 반영해 유휴 상위 티어로 부하를 분산합니다.
* **OpenAI 호환 실시간 SSE 스트리밍 (`stream: true`, `v0.4.0`):** OpenAI API·로컬 Ollama·Redis 캐시 히트 모두 토큰 단위 실시간 스트리밍(`text/event-stream`)을 지원하며, `X-Router-*` 사전 헤더·첫 토큰 응답시간(`TTFT`) 측정·첫 토큰 이전 스마트 폴백을 내장했습니다.
* **품질 보존형 스마트 폴백 (`Smart Fallback`):** 외부 API 일시 오류(`503`/`429`/타임아웃) 감지 시 동일 티어 1회 짧은 재시도 후 상위 티어로 우선 우회하여 품질을 보호하고, 모든 외부 API 장애 시에만 최후의 안전망으로 로컬 티어(`tier_1`)에 폴백합니다.
* **추론 모델 토큰 버퍼 가드레일:** GPT-5/6 계열 추론 모델의 내부 사고 토큰(`reasoning_tokens`) 고갈로 인한 빈 응답을 방지하기 위해 비최상위 추론 모델 최소 상한(`>= 2048`)과 자동 재시도 복구 로직을 내장했습니다.
* **실시간 관제 및 온라인 피드백 학습:** Prometheus(`/metrics`) + Grafana 대시보드로 비용 절감률·P95 지연·토큰 분해·대기열을 실시간 시각화하며, `/ui` 및 `/v1/feedback`을 통해 사용자 피드백 수신 즉시 분류기 가중치를 재학습합니다.

---

## 2. 시스템 아키텍처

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

## 3. 실험 결과 및 버전별 성능 진화

동일한 90문항 다국어 테스트셋(영어 원문 30 + 표준 한국어 30 + 노이즈·오타 한국어 30, 캐시 미사용)에서 단일 최상위 모델(`gpt-6.2-sol` 단독, Baseline) 대비 성능을 측정했습니다. 답변 품질은 `gpt-6.2-sol` 심판 모델(LLM-as-a-Judge, 1~10점)으로 평가했습니다.

### 3.1 버전별 진화 및 고동시성 폭주 비교표

| 버전 및 실험 조건 | 평균 품질 (10점) | 통과율 (7점 이상) | API 비용 절감률 | 평균 지연 (Baseline 대비) | P95 지연 (Baseline 대비) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v0.1.7` (Top-4 SW Ranking, 360건, `c=5`) | `8.02` | — | `-73.6%` | `6.69s` (`+14.6%` 느림) | `21.59s` (`+11.1%` 느림) |
| `v0.2.0` (선형 Ridge, 1,004건, `c=5`) | `8.40` | `85.6%` | `-75.2%` | `6.54s` (`-22.3%`) | `16.55s` (`-46.0%`) |
| `v0.2.1` (RBF 커널 + 스마트 폴백, `c=5`) | `8.52+` | `87.8%` | **`-81.4%`** | `5.57s` (`-23.0%`) | **`13.92s` (`-46.4%`)** |
| **`v0.3.0`** (+ Soft Zone, Overflow & 자가 캘리브레이션, `c=5`) | **`8.97`** | **`94.4%`** | **`-71.0%`** | **`5.35s` (`-25.2%`)** | **`19.43s` (`-17.3%`)** |
| **`v0.3.0 / v0.4.0` 폭주** (3배 동시성, `c=15`) | **`8.82`** | **`91.1%`** | **`-68.7%`** (캐시 포함 `-85.8%`) | **`4.49s` (`-23.9%`)** | **`15.67s` (`-17.3%`)** |

* **`c=5` 언어별 답변 품질 (`v0.3.0`):** 영어 원문 `9.20 / 10`, 노이즈 한국어 `9.00 / 10`, 표준 한국어 `8.70 / 10` (전체 90문항 중 8점 이상 `83건 = 92.2%`, 9~10점 `70건 = 77.8%`, 1~3점 `0건`).
* **3배 고동시성 폭주 테스트 (`c=15`):** 오류·빈 응답 `0건`, 4,000토큰 대기열 피크 시 `tier_2` 고유 구역(`p_win <= 0.51`) 질문 `9건`이 유휴 `tier_3`로 실시간 분산(Pure Queue Overflow)되며 `tier_2` P95 `10.02s`·전체 중앙 지연 `2.92s`로 방어. 품질 `8.82 / 10` (`10점 만점` `38건`), 비캐시 `-68.7%` (50% 캐시 히트 기준 누적 **`-85.8%`**) 비용 절감.
* **운영 프로파일 선택 가능:** `config.yaml`의 `zone_soft_margin`과 `lambda_latency` 조정만으로 **비용 극대화 모드(`-81.4%` 절감)** 와 **품질·속도 극대화 모드(`8.97/10`, `-71.0%` 절감, `-25.2%` 지연 단축)** 를 코드 수정 없이 전환할 수 있습니다.

### 3.2 비용 및 품질 비교 차트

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

### 3.3 실시간 Grafana 관제 대시보드

![Grafana Dashboard](results/grafana_dashboard.png)

---

## 4. 프로젝트 구조

```text
hetero-llm-router/
├── main.py                        # FastAPI 라우터 엔진 (RBF Kernel Ridge, Dynamic N-Tier, Smart Fallback, SSE 스트리밍)
├── config.yaml                    # 모델 풀 및 라우팅 하이퍼파라미터 설정
├── docker-compose.yml             # Prometheus + Grafana 관제 스택
├── pyproject.toml                 # uv 의존성 및 버전 관리
├── .env.example                   # API 키 환경변수 템플릿 (.env는 Git 제외)
├── data/
│   ├── d_pref_train.json          # 학습용 다국어 선호도 + 로컬 캘리브레이션 데이터셋
│   └── d_pref_test.json           # 평가용 90문항 테스트셋 (그룹 분할로 누수 차단)
├── scripts/
│   ├── build_dataset.py           # routellm/gpt4_dataset 증강 및 --keep-test 구축기
│   ├── calibrate_local_tier.py    # 타깃 로컬 모델(Ollama) 실측 자가 캘리브레이션
│   └── benchmark.py               # Baseline vs Router 비교 및 LLM-as-a-Judge 평가기
├── monitoring/                    # Prometheus 설정 및 Grafana 대시보드 템플릿
├── results/                       # 벤치마크 CSV(c5, c15), 언어별 Q&A JSON, 대시보드 캡처
└── docs/
    ├── README.md                  # 영문 상세 아키텍처 및 수식 설명서
    └── README.ko.md               # 국문 상세 아키텍처 및 수식 설명서
```

---

## 5. 빠른 시작 (Quick Start)

### 5.1 사전 요구사항
* Python 3.11+ 및 `uv`
* Redis 서버 (`127.0.0.1:6379`)
* Ollama (로컬 `tier_1` 모델, 예: `ollama pull qwen2.5:0.5b`)
* OpenAI API 키 (또는 OpenAI 호환 API)
* (선택) Docker & Docker Compose (Prometheus + Grafana 관제용)

### 5.2 설치 및 실행
```bash
git clone https://github.com/monolail/hetero-llm-router.git
cd hetero-llm-router

cp .env.example .env
# .env 파일에 OPENAI_API_KEY 입력

uv sync
uv run uvicorn main:app --host 0.0.0.0 --port 8000
```

* 웹 테스트 UI (실시간 SSE 스트리밍 + 피드백 학습): `http://localhost:8000/ui`
* Swagger API 문서: `http://localhost:8000/docs`
* Prometheus 메트릭: `http://localhost:8000/metrics`

### 5.3 모니터링 대시보드 실행 (선택)
```bash
docker compose up -d
# Grafana: http://localhost:3000 (기본 계정 admin / admin)
# Prometheus: http://localhost:9090
```

### 5.4 데이터 구축, 로컬 캘리브레이션 및 벤치마크
```bash
# 1. 다국어 증강 데이터셋 구축 (기존 테스트셋 유지 시 --keep-test)
uv run python scripts/build_dataset.py --keep-test

# 2. 타깃 로컬 모델 실측 자가 캘리브레이션 (선택)
uv run python scripts/calibrate_local_tier.py

# 3. 서버 재시작 없이 설정 및 분류기 즉시 재학습
curl -X POST http://127.0.0.1:8000/v1/models/refresh

# 4. Baseline vs Router 비교 벤치마크 (c5 일반 및 c15 폭주) + 자동 품질 평가
uv run python scripts/benchmark.py --mode compare --concurrency 5 --judge
uv run python scripts/benchmark.py --mode compare --concurrency 15 --judge
```

### 5.5 기존 앱에 연동 (OpenAI 호환 API — 스트리밍 지원)
기존 OpenAI 클라이언트 코드에서 `base_url`만 라우터 주소로 변경하고 `model="auto"`를 전달하면 일반 응답과 실시간 SSE 스트리밍 모두 즉시 동작합니다.

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="router-local",
)

# 실시간 SSE 스트리밍 (v0.4.0)
stream = client.chat.completions.create(
    model="auto",
    stream=True,
    messages=[{"role": "user", "content": "클라우드와 온프레미스 서버의 차이를 설명해줘"}],
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

---

## 6. 참고 문헌
* Ong et al., *RouteLLM: Learning to Route LLMs with Preference Data*, ICLR 2025 (`arXiv:2406.18665`)
