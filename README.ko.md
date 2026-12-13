# HeteroLLM Router

<p align="center">
  <a href="README.md">English</a> | <strong>한국어</strong>
</p>

RouteLLM(arXiv:2406.18665) 기반 선호도 점수 산출 공식에 실시간 지연 시간(Latency), 동적 추론 강도(`reasoning_effort`), 토큰 예산 제어, Redis 캐싱을 결합한 다중 티어(Multi-Tier) LLM 라우팅 미들웨어 프로토타입입니다.

독립된 최종 서비스가 아니라, 기존 AI 애플리케이션(OpenAI SDK 호환)의 앞단에 사이드카 프록시 형태로 연결되어 모든 요청을 고비용 단일 모델로 보내는 비효율을 줄이고 API 비용과 병목을 최적화하는 것을 목표로 합니다.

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

### 핵심 동작 방식
1. **임베딩 및 선호도 기반 난이도 산출:** 입력 쿼리를 `text-embedding-3-small` 벡터로 변환한 뒤, `routellm/gpt4_dataset` 기반 한국어/노이즈 증강 기준 데이터(`data/d_pref_train.json`, 360건)와의 코사인 유사도 가중치로 강한 모델 필요 확률 `P(win_strong | q)`와 목표 토큰 수를 계산합니다.
2. **다중 티어 자격 심사 및 라우팅:** 티어별 담당 난이도 구역(Zone)으로 하위 모델 오배정을 차단하고, 품질 승률, 노드별 실측 속도(TPS) 기반 예상 지연 시간, 토큰 비용을 종합해 최적 모델을 선택합니다.
3. **추론 토큰 고갈 방지 및 온라인 피드백:** GPT-6 계열 추론 모델의 내부 사고 토큰(`reasoning_tokens`)으로 인한 빈 응답을 자동 복구하며, `/ui` 피드백 배너를 통해 선호도 데이터셋(`D_pref`)을 실시간 보정합니다.

## Benchmark Results (Prototype v0.5)

### 1. API 비용 절감 비교 (90건 멀티언어 테스트셋, 동시성 5, 캐시 미적용)

```mermaid
xychart-beta
    title "90-Query Total API Cost Comparison (USD)"
    x-axis ["Baseline (gpt-6.2-sol)", "3-Tier Router (No Cache)", "3-Tier Router (+25% Cache)"]
    y-axis "Total Cost (USD)" 0 --> 0.18
    bar [0.1567, 0.0414, 0.0379]
```

| 구분 | 처리 건수 (빈 응답) | 총 API 비용 (USD) | 비용 절감률 | 평균 지연 시간 | 평균 품질 (LLM-as-a-Judge) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (`gpt-6.2-sol` 단독) | 90 / 90 (0건) | $0.15666 | - | 5.84s | 기준 (10.0) |
| 3-Tier Router (캐시 미적용) | 90 / 90 (0건) | $0.04138 | **-73.6%** | 6.69s | 8.02 / 10 |
| 3-Tier Router (Live + 25% 캐시, 136건) | 136 / 136 (0건) | - ($0.21989 절감) | **-75.8%** | - | - |

### 2. 티어 및 언어별 세부 성과 (90건: 영어 30 / 표준 한국어 30 / 노이즈 한국어 30)

| 티어 / 언어 | 요청 수 | 비용 절감률 | 평균 품질 점수 (1~10) | 비고 |
| :--- | :---: | :---: | :---: | :--- |
| `tier_2` (`gpt-6-luna`) | 55건 (61.1%) | - | **8.71 / 10** | 7점 이상 합격률 92.7%, 노이즈 한국어 8.89/10 |
| `tier_3` (`gpt-6.2-sol`) | 24건 (26.7%) | - | **9.33 / 10** | 7점 이상 합격률 95.8% |
| `tier_1` (`qwen2.5:0.5b`) | 11건 (12.2%) | - | 1.73 / 10 | 초소형 CPU 모델 한계로 추후 경량 모델 교체 예정 |
| 영어 원문 (`en_original`) | 30건 | **-71.7%** | 8.43 / 10 | - |
| 표준 한국어 (`ko_clean`) | 30건 | **-76.9%** | 7.53 / 10 | - |
| 노이즈 한국어 (`ko_noisy`) | 30건 | **-71.6%** | 8.10 / 10 | 구어체, 오타, 한영 혼용 쿼리 포함 |

## Project Structure

```text
hetero-llm-router/
├── main.py                # FastAPI 라우터 게이트웨이, RouteLLM 수식 및 /metrics 엔드포인트
├── config.yaml            # 3단 모델 풀 및 라우팅 하이퍼파라미터 설정
├── docker-compose.yml     # Prometheus + Grafana 관제 스택 실행 파일
├── .env.example           # API 키 환경변수 템플릿
├── data/                  # routellm/gpt4_dataset 기반 증강 데이터 (Train 360 / Test 90)
├── scripts/               # build_dataset.py (데이터 증강), benchmark.py (비교 및 품질 평가)
├── results/               # 벤치마크 CSV, 언어별 Q&A JSON 로그 및 대시보드 이미지
└── monitoring/            # Prometheus 설정 및 Grafana 자동 프로비저닝 대시보드 JSON
```

## Quick Start

### 1. 사전 요구사항
- Python 3.11+ 및 `uv`
- Redis (`redis-server`)
- Ollama (로컬 Tier 1 사용 시: `ollama pull qwen2.5:0.5b`)
- Docker & Docker Compose (Grafana 대시보드 사용 시 선택)

### 2. 설치 및 환경 설정
```bash
git clone https://github.com/monolail/hetero-llm-router.git
cd hetero-llm-router

cp .env.example .env
# .env 파일에 실제 OPENAI_API_KEY 입력

uv sync
```

### 3. 라우터 서버 실행
```bash
uv run uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```
- 테스트 및 피드백 배너 UI: `http://localhost:8000/ui`
- API 문서 (Swagger): `http://localhost:8000/docs`
- Prometheus 메트릭: `http://localhost:8000/metrics`

### 4. 기존 서비스에서 사용하기 (OpenAI SDK 호환)
기존 코드에서 `base_url`만 라우터 주소로 변경하고 `model="auto"`로 호출합니다.

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-required"
)

response = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "클라우드 컴퓨팅과 온프레미스의 차이를 설명해줘"}]
)
print(response.choices[0].message.content)
```

### 5. 관제 대시보드 및 벤치마크 실행
```bash
# Prometheus(:9090) 및 Grafana(:3000, admin/admin) 실행
docker compose up -d

# 90건 비교 벤치마크 + 언어별 Q&A 로그 저장 + LLM-as-a-Judge 품질 채점
uv run python scripts/benchmark.py --mode compare --concurrency 5 --judge
```

## Current Limitations & Roadmap (v0.6)
- **Tier 1 경량 모델 고도화:** 1차 벤치마크에서 확인된 로컬 `0.5B` 모델의 품질(1.73/10) 및 지연 시간(12.38s) 병목 해소를 위해 초경량 클라우드 모델 또는 상위 로컬 모델 교체 및 단문 전용 필터링 적용
- **추론 토큰 버퍼 최적화:** `tier_2` 최소 추론 토큰 상한을 `1024 -> 2048`로 상향하여 재시도 오버헤드 제거
- **라우팅 분류기 정교화:** 단순 Top-K 임베딩 유사도에서 학습 기반 경량 분류기(Ridge / Logistic Regression)로 확장하여 다국어 라우팅 일관성 개선
- **스트리밍(`stream: true`) 지원 및 Docker/PyPI 배포 패키징**

## References
- Ong et al., *RouteLLM: Learning to Route LLMs with Preference Data*, ICLR 2025 (arXiv:2406.18665)
