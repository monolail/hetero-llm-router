# HeteroLLM Router v0.3.0 — 라우팅 계산 파이프라인 및 아키텍처 설명서

[English](./README.md) | **한국어**

이 문서는 `HeteroLLM Router (v0.3.0)`가 사용자 질문을 입력받아 **의미 임베딩 추출 -> 비선형 RBF Kernel Ridge 난이도·토큰 예측 -> Dynamic N-Tier Soft-Zone 효용 점수 산출 및 과부하 분산 -> 품질 보존형 스마트 폴백 추론 -> 실시간 피드백 재학습**에 이르기까지 수행하는 전체 계산 과정과 `v0.1.7` ~ `v0.3.0` 진화 결과를 정리한 기술 문서입니다.

---

## 1. 전체 라우팅 파이프라인 흐름

```mermaid
flowchart TD
    S0["0단계: 서버 기동 시 1회 준비 - Dynamic N-Tier 자동 구역 + RBF Kernel Ridge 학습"]
    Q["사용자 질문 입력 - POST /v1/chat/completions"]
    C{"1단계: Redis 캐시 조회 - SHA-256 Exact Cache"}
    HIT["캐시 히트 응답 반환 - 비용 0 USD"]
    EMB["2단계: 256차원 의미 임베딩 추출 - text-embedding-3-small + 7일 캐시"]
    KRR["3단계: 비선형 RBF Kernel Ridge 추론 - 난이도 승률 및 목표 토큰 산출"]
    BLEND{"최근접 D_pref 유사도 >= 0.90?"}
    BL["고유사도 피드백 블렌딩 - 55%~75% 피드백 라벨 우선 반영"]
    UTIL["4단계: Dynamic N-Tier 효용 점수 U(m, q) - Soft Zone 감쇠 + 과부하 분산"]
    INFER["5단계: 가드레일 추론 + 스마트 폴백 - 1회 재시도, 상위 티어 우회, 최후 로컬 폴백"]
    POST["6단계: 사후 지표 갱신 및 온라인 재학습 - TPS EMA, Prometheus, 피드백 즉시 재학습"]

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

## 2. 단계별 상세 계산 과정

### 0단계. 서버 기동 시 사전 준비 (최초 1회 실행)

#### 2.1 Dynamic N-Tier 담당 구역(Zone) 자동 산출 (`v0.2.0+`)
`config.yaml`에 1개부터 N개까지 임의의 모델을 등록하면 파라미터 규모(`params_b`)와 단가(`cost_per_1m_tokens`) 순으로 자동 정렬하고, 물리적 체급 상한식으로 각 모델의 담당 구역을 자동 할당합니다.

$$\text{ceiling}(p) = \text{clamp}\!\left(\frac{\ln(1 + p)}{\ln(1 + 100)},\; 0.08,\; 0.95\right)$$

* 최상위 티어 상한은 항상 `1.00`으로 고정되며, 하위 티어는 상위 티어 여유 구간을 보존하면서 자신의 체급 상한까지만 담당합니다.
* 기본 3모델 구성 기준:
  * `tier_1` (`qwen2.5:0.5b`, `0.5B`): `0.00 ~ 0.09` (초단순 질의 무료 처리 및 외부 API 전면 장애 시 최후 생존 노드)
  * `tier_2` (`gpt-6-luna`, `12.0B`): `0.09 ~ 0.56` (일반 개념 설명·번역·중간 난이도)
  * `tier_3` (`gpt-6.2-sol`, `250.0B`): `0.56 ~ 1.00` (고난도 코딩·아키텍처·심층 추론)
* 모델별 상대 역량 점수 `capability_score`는 로그 파라미터 스케일로 `0.25 ~ 0.95`에 자동 매핑됩니다.

$$\text{capability}_m = 0.25 + 0.70 \times \frac{\ln(1 + p_m) - \ln(1 + p_{\min})}{\ln(1 + p_{\max}) - \ln(1 + p_{\min})}$$

#### 2.2 비선형 RBF Kernel Ridge 학습 (`v0.2.1+`) 및 메모리 캐싱
서버 기동 시(및 `POST /v1/models/refresh` 호출 시 `config.yaml` 리로드와 함께) `data/d_pref_train.json`(~1,124건: 다국어 Arena 1,004건 + 로컬 자가 캘리브레이션 데이터)을 메모리(`D_PREF_CACHE`)에 적재하고, 두 개의 비선형 RBF Kernel Ridge 헤드를 폐형식(Closed-Form)으로 동시 학습합니다.

* L2 정규화된 256차원 임베딩($\|x_i\|_2 = 1$) 기반 가우시안 RBF 커널:
  $$K(x_i, x_j) = \exp\!\left(-\gamma \cdot \|x_i - x_j\|_2^2\right) = \exp\!\left(-\gamma \cdot 2(1 - x_i^\top x_j)\right)$$
* 대칭 양정치 행렬 $A = K + \lambda I_N$ 에 대한 Schur Complement 정확 비정규화 편향(Exact Unpenalized Bias) 해법:
  $$A u_y = y, \qquad A u_1 = \mathbf{1}, \qquad b = \frac{\mathbf{1}^\top u_y}{\mathbf{1}^\top u_1}, \qquad \alpha = u_y - b u_1$$
* 1회 행렬 풀이로 두 타깃을 동시 학습:
  1. 난이도 예측 헤드 (`alpha_score`, `b_score`): $y_{\text{score}} = \text{label\_win\_s}$
  2. 목표 토큰 예측 헤드 (`alpha_tokens`, `b_tokens`): $y_{\text{tok}} = \ln(1 + \text{ideal\_tokens})$
* 기본 하이퍼파라미터: `rbf_gamma = 0.50`, `kernel_lambda = 0.25` (`numpy` 기준 학습 약 `82ms`, 질문당 추론 약 `0.13ms`).
* `config.yaml`에서 `"kernel_ridge"` / `"ridge"` / `"sw_ranking"` 한 줄 전환으로 Ablation 비교가 가능하며, 대용량(`N > 400`) 환경에서 `numpy` 미설치 시 선형 Ridge로 안전 자동 폴백합니다.

#### 2.3 타깃 로컬 모델 자가 캘리브레이션 (`scripts/calibrate_local_tier.py`, `v0.3.0`)
오픈소스 데이터셋(`routellm/gpt4_dataset`)에는 15자 미만 짧은 질의와 기초 산수 샘플이 비어 있어(`MIN_PROMPT_CHARS=15`) 도메인 공백이 발생합니다. `main.py`에 규칙 하드코딩을 넣지 않고 이를 해결하기 위해 `scripts/calibrate_local_tier.py`는 다음을 수행합니다.
1. 기호 사칙연산·서술형 산수·초등 문장제·일상 인사/상식 4개 카테고리 후보를 3개 언어(EN/KO/노이즈)로 자동 생성합니다.
2. 등록된 최하위 로컬 모델(`qwen2.5:0.5b`, Ollama)에 모든 후보를 실제로 풀이시킵니다.
3. 엄격 채점 결과 실제로 정확히 맞춘 문항만 `label_win_s = 0.02` (`tier_1`), 실패 문항은 `label_win_s = 0.35` (`tier_2`)로 자동 라벨링해 `data/d_pref_train.json`에 중복 없이 병합합니다.

---

### 1단계. Redis 캐시 조회 (Exact Cache)
프롬프트 소문자 변환 및 공백 정규화 후 SHA-256 해시(`cache:{hash}:{token_mode}`)로 Redis를 조회합니다. 캐시 히트 시 LLM 호출 없이 즉시 반환합니다(비용 `0 USD`, 지연 수 ms).

---

### 2단계. 256차원 의미 임베딩 추출
OpenAI `text-embedding-3-small` (`dimensions = 256`)으로 의미 벡터 $q \in \mathbb{R}^{256}$ 를 추출하며, 동일 질문 임베딩은 Redis에 7일간 캐싱됩니다.

---

### 3단계. 난이도 승률 및 목표 토큰 수 산출
1. 캐싱된 정규화 학습 행렬 $\hat{X}$ 와의 내적 1회로 코사인 유사도 벡터와 RBF 커널 벡터 $k(q)$ 를 동시 계산해 예측합니다.
   $$P_{\text{krr}} = k(q)^\top \alpha_{\text{score}} + b_{\text{score}}, \qquad \hat{L}_{\text{krr}} = \exp\!\left(k(q)^\top \alpha_{\text{tokens}} + b_{\text{tokens}}\right) - 1$$
2. **고유사도 실시간 피드백 블렌딩:** 최근접 `D_pref` 유사도가 `0.90` 이상이면 가중치 $\alpha_{\text{fb}} = \min(0.75,\; 0.55 + 2.0(\text{sim} - 0.90))$ 로 피드백 라벨을 우선 반영합니다.
3. 난이도 승률은 `[0.001, 0.999]`, 목표 토큰 수 `target_tokens`는 `[64, 2048]`으로 클램핑하고 안전 여유율 `1.25`를 곱해 `hard_limit_tokens`를 산출합니다.

---

### 4단계. Soft-Zone 효용 점수 $U(m, q)$ 및 실시간 과부하 분산 (`v0.3.0`)
등록된 모든 모델 $m \in \{1, \dots, N\}$ 에 대해 Redis의 `queue_tokens`와 실측 `measured_tps`를 읽어 평가합니다.

1. **자격 심사 (`qualified`):** $P(\text{win}_{\text{strong}} \mid q) \le \text{tier\_max}_m$ 미충족 시 `-100.0` 페널티로 제외합니다.
2. **모델 품질 승률:**
   $$P(\text{win}_m \mid q) = \frac{1}{1 + \exp\!\left(-6.0 \cdot \left(\text{capability}_m - P(\text{win}_{\text{strong}} \mid q)\right)\right)}$$
3. **예상 지연시간 및 비용:**
   $$\text{est\_latency}_m = \frac{\text{queued\_tokens}_m + \text{target\_tokens}}{\max(\text{measured\_tps}_m,\; 1.0)}, \qquad \text{est\_cost}_m = \frac{\text{cost\_per\_1M}_m \times \text{target\_tokens}}{1000.0}$$
4. **비례형 Soft Zone Margin 보너스 (`v0.3.0`):**
   최상위 외 티어가 자기 담당 구역 내부에 있을 때, 티어 폭에 비례한 상한 감쇠 폭 $m_{\text{eff}}$ 를 적용합니다.
   $$m_{\text{eff}} = \min\!\left(\text{zone\_soft\_margin},\; 0.15 \cdot (\text{tier\_max} - \text{tier\_min})\right)$$
   상한선 직전($\text{tier\_max} - P_{\text{win\_s}} < m_{\text{eff}}$)에서는 보너스가 `zone_match_bonus`(`0.75`)에서 `zone_overflow_bonus`(`0.20`)로 선형 감쇠됩니다.
   $$\text{zone\_bonus}_m = 0.20 + (0.75 - 0.20) \cdot \frac{\text{tier\_max}_m - P_{\text{win\_s}}}{m_{\text{eff}}}$$
5. **최종 효용 점수:**
   $$U(m, q) = \text{zone\_bonus}_m + P(\text{win}_m \mid q) - \lambda_{\text{lat}} \cdot \text{est\_latency}_m - \lambda_{\text{cost}} \cdot \text{est\_cost}_m$$
   $\lambda_{\text{lat}} = 0.035$, $\lambda_{\text{cost}} = 0.060$ 조합으로 경계선 고난도 질문은 상위 티어로 자연 승격되고, 동시 폭주 시 누적 대기열을 피해 유휴 상위 티어로 실시간 분산됩니다.

---

### 5단계. 가드레일 추론 및 품질 보존형 스마트 폴백 (`v0.3.0`)
1. **추론 토큰 버퍼 가드레일:** 비최상위 추론 모델에 `max(hard_limit_tokens * 3, 2048)` 상한과 `reasoning_effort="low"`를 적용해 내부 사고 토큰 고갈 재시도 병목을 제거했습니다. 빈 응답(`finish_reason == "length"`) 감지 시 `max(cap * 2, 4096)`으로 1회 자동 복구합니다.
2. **동적 N-Tier 스마트 폴백 (`invoke_with_smart_fallback`):**
   * 일시 오류(`408`, `429`, `500`, `502`, `503`, `504`, 타임아웃, 연결 오류) 감지 시 `0.8초` 대기 후 **동일 티어를 1회 재시도**해 비용과 품질을 유지합니다.
   * 재시도 실패(또는 비일시 오류) 시 `상위 티어 오름차순 + 하위 티어 내림차순` 체인을 실행해 **가까운 상위 티어로 우선 우회(품질 보호)** 하고, 모든 상위 API가 불가할 때만 최후로 로컬 `tier_1`에 폴백합니다.

---

### 6단계. 사후 지표 갱신 및 온라인 피드백 재학습
* 추론 완료 시 최초 배정 티어의 `queue_tokens`를 정확히 차감하고, 실측 `TPS`를 지수이동평균(`0.7 * 기존 + 0.3 * 실측`)으로 갱신하며, Prometheus `/metrics` 기록 및 정상 응답 Redis 캐싱을 수행합니다.
* `POST /v1/feedback` 수신 시 동적 N-Tier 승격(`min(curr_idx + 1, N - 1)`)으로 `D_pref`를 갱신하고 **즉시 RBF Kernel Ridge 전체 가중치를 재학습**합니다.

---

## 3. 버전별 실험 진화 결과 (`v0.1.7` ~ `v0.3.0`)

동일 90문항 다국어 테스트셋(영어 30 + 표준 한국어 30 + 노이즈 한국어 30, 동시 5요청, 캐시 미사용)에서 단독 `gpt-6.2-sol` Baseline 대비 측정 결과입니다.

| 버전 및 핵심 개선 | 평균 품질 (10점) | 통과율 (7점 이상) | API 비용 절감률 | 평균 지연 (Baseline 대비) | P95 지연 | 다국어 일관성 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.1.7` (Top-4 SW Ranking, 360건) | `8.02` | — | `-73.6%` | `6.69s` (`+14.6%`) | `21.59s` | `23.3%` |
| `v0.2.0` (선형 Ridge, 1,004건) | `8.40` | `85.6%` | `-75.2%` | `6.54s` (`-22.3%`) | `16.55s` | `50.0%` |
| `v0.2.1` (RBF 커널 + 스마트 폴백) | `8.52+` | `87.8%` | **`-81.4%`** | `5.57s` (`-23.0%`) | **`13.92s`** | **`70.0%`** |
| **`v0.3.0`** (+ Soft Zone, Overflow & 자가 캘리브레이션) | **`8.97`** | **`94.4%`** | **`-71.0%`** | **`5.35s` (`-25.2%`)** | **`19.43s` (`-17.3%`)** | `56.7%` (동적 분산 반영) |

---

## 4. 주요 하이퍼파라미터 참조 (`config.yaml`)

```yaml
routellm_params:
  scoring_mode: "kernel_ridge"  # "kernel_ridge" | "ridge" | "sw_ranking"
  rbf_gamma: 0.50               # RBF 커널 감마
  kernel_lambda: 0.25           # RBF Kernel Ridge L2 정규화 계수
  ridge_lambda: 0.45            # 선형 Ridge L2 정규화 계수
  gamma: 15.0                   # sw_ranking 전용 유사도 지수
  top_k_neighbors: 4            # sw_ranking 전용 이웃 수
  zone_match_bonus: 0.75        # 담당 구역 기본 보너스
  zone_overflow_bonus: 0.20     # 상위 티어 우회 처리 기본 보너스
  zone_soft_margin: 0.05        # 상한선 소프트 감쇠 폭 (티어 폭의 최대 15% 비례 제한)
  lambda_latency: 0.035         # 예상 지연시간(초) 페널티 가중치
  lambda_cost: 0.060            # 예상 비용 페널티 가중치
  safety_buffer_ratio: 1.25     # 예측 토큰 대비 호출 상한 여유율
  min_tokens: 64                # 최소 목표 토큰 수
  max_tokens: 2048              # 최대 목표 토큰 수
```
