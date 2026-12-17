# HeteroLLM Router v0.2.0 — 라우팅 계산 파이프라인 및 아키텍처 설명서

[English](./README.md) | **한국어**

이 문서는 `HeteroLLM Router (v0.2.0)`가 사용자 질문을 입력받아 **임베딩 추출 -> 난이도 및 목표 토큰 예측 -> 동적 N-Tier 자격 심사 및 효용 점수 산출 -> 모델 추론 -> 실시간 피드백 재학습**에 이르기까지 수행하는 전체 계산 과정과 `v0.1.7` 대비 개선 사항을 정리한 기술 문서입니다.

---

## 1. 전체 라우팅 파이프라인 흐름

```mermaid
flowchart TD
    S0["0단계: 서버 기동 시 1회 준비<br/>Dynamic N-Tier 구역 자동 산출 + Ridge 분류기 학습"]
    Q["사용자 질문 입력<br/>POST /v1/chat/completions"]
    C{"1단계: Redis 캐시 조회<br/>SHA-256 Exact Cache"}
    HIT["캐시 히트 응답 반환<br/>비용 0 USD / 지연 수 ms"]
    EMB["2단계: 256차원 의미 임베딩 추출<br/>text-embedding-3-small + 7일 Redis 캐시"]
    RIDGE["3단계: Closed-Form Ridge 분류기 추론<br/>난이도 승률 P(win_strong | q) 및 목표 토큰 산출"]
    BLEND{"최근접 D_pref 유사도 >= 0.90?"}
    BL["고유사도 피드백 블렌딩 적용<br/>(55%~75% 피드백 라벨 우선 반영)"]
    UTIL["4단계: Dynamic N-Tier 후보 평가<br/>자격 심사 + 지연시간 + 비용 효용 점수 U(m, q)"]
    INFER["5단계: 최적 모델 추론 및 가드레일<br/>대기열 반영 + 추론 토큰 버퍼(>=2048) + 폴백"]
    POST["6단계: 사후 지표 갱신 및 온라인 학습<br/>TPS EMA 갱신 + Prometheus 메트릭 + 피드백 시 Ridge 즉시 재학습"]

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

## 2. 단계별 상세 계산 과정

### 0단계. 서버 기동 시 사전 준비 (최초 1회 실행)

#### 2.1 Dynamic N-Tier 담당 구역(Zone) 자동 산출 `[v0.2.0 개선]`
* **기존 (`v0.1.7`):** 3개 티어 고정 구조였으며, `config.yaml`에 각 티어의 담당 구간(`0.00~0.30`, `0.30~0.65`, `0.65~1.00`)을 수동으로 지정해야 했습니다.
* **개선 (`v0.2.0`):** `config.yaml`에 1개부터 N개까지 임의의 모델을 등록하면 파라미터 규모(`params_b`)와 단가(`cost_per_1m_tokens`) 순으로 자동 정렬하고, 물리적 체급 상한식을 통해 담당 구역을 자동 할당합니다.

$$\text{ceiling}(p) = \text{clamp}\!\left(\frac{\ln(1 + p)}{\ln(1 + 100)},\; 0.08,\; 0.95\right)$$

* 최상위 티어의 상한은 항상 `1.00`으로 고정되며, 하위 티어는 상위 티어를 위한 최소 여유 구간을 보존하면서 자신의 물리적 체급 상한까지만 담당합니다.
* 현재 3모델 구성 예시:
  * `tier_1` (`qwen2.5:0.5b`, `0.5B`): `0.00 ~ 0.09` (초단순 인사·단답 전용으로 자동 보호)
  * `tier_2` (`gpt-6-luna`, `12.0B`): `0.09 ~ 0.56` (일반 개념 설명·번역·중간 난이도)
  * `tier_3` (`gpt-6.2-sol`, `250.0B`): `0.56 ~ 1.00` (고난도 코딩·아키텍처·심층 추론)
* 각 모델의 상대 역량 점수 `capability_score`는 파라미터 로그 스케일로 `0.25 ~ 0.95` 사이에 자동 매핑됩니다.

$$\text{capability}_m = 0.25 + 0.70 \times \frac{\ln(1 + p_m) - \ln(1 + p_{\min})}{\ln(1 + p_{\max}) - \ln(1 + p_{\min})}$$

#### 2.2 Closed-Form L2 Ridge 분류기 학습 및 메모리 캐싱 `[v0.2.0 개선]`
* **기존 (`v0.1.7`):** 별도 학습 단계 없이 매 요청마다 Redis에서 `D_pref` 전체 JSON을 반복 조회·파싱했습니다.
* **개선 (`v0.2.0`):** 기동 시 `data/d_pref_train.json`(360건, 256차원 임베딩)을 메모리(`D_PREF_CACHE`)에 캐싱하고, 전체 데이터셋에 대해 두 개의 선형 회귀 헤드를 폐형식(Closed-Form)으로 동시 학습합니다.
  * 목적 함수 (L2 정규화 계수 $\lambda = 0.45$, 평균 중심화된 $X_c, y_c$ 기준):
    $$\min_w \|X_c w - y_c\|_2^2 + \lambda \|w\|_2^2$$
  * **난이도 예측 헤드 (`w_score`, `b_score`):** 타깃 $y_{\text{score}} = \text{label\_win\_s}$
  * **목표 토큰 예측 헤드 (`w_tokens`, `b_tokens`):** 타깃 $y_{\text{tok}} = \ln(1 + \text{ideal\_tokens})$
  * 샘플 수 $N$과 차원 수 $D=256$을 비교해 $D \le N$이면 Primal 해법($(X_c^\top X_c + \lambda I_D)^{-1}$), $N < D$이면 Dual 해법($(X_c X_c^\top + \lambda I_N)^{-1}$)을 자동 선택합니다.
  * `numpy`가 설치되어 있으면 BLAS로 가속하고, 없더라도 내장 순수 파이썬 Cholesky 분해(`A = L L^T`)로 외부 의존성 없이 머신 정밀도(오차 `~1e-16`)의 동일한 해를 계산합니다.

---

### 1단계. Redis 캐시 조회 (Exact Cache)
* 입력 프롬프트의 소문자 변환 및 연속 공백 정규화 후 SHA-256 해시 키(`cache:{hash}:{token_mode}`)로 Redis를 조회합니다.
* **캐시 히트 시:** LLM 호출 없이 즉시 응답을 반환합니다(API 비용 `0 USD`, 지연 수 ms).
* **캐시 미스 시:** 2단계로 넘어갑니다.

---

### 2단계. 질문 의미 임베딩 추출
* OpenAI `text-embedding-3-small` (`dimensions = 256`)을 호출해 질문의 256차원 의미 벡터 $q \in \mathbb{R}^{256}$ 를 추출합니다.
* 추출된 임베딩은 Redis에 7일간 캐싱되어 동일 질문에 대한 임베딩 API 중복 호출을 방지합니다. (API 호출 실패 시 로컬 폴백 임베딩으로 전환)

---

### 3단계. 난이도 승률 및 목표 토큰 수 산출 `[v0.2.0 핵심 개선]`
* **기존 (`v0.1.7`, SW Ranking):** `D_pref`에서 코사인 유사도 상위 4개 이웃(`Top-4`)만 가중 평균했습니다. 이 방식은 이웃 1~2개의 노이즈에 민감해 같은 의미의 영어/한국어 질문도 서로 다른 티어로 갈라지는 문제(언어 일관성 `23.3%`, `tier_3 -> tier_1` 오분류 `6건`)가 발생했습니다.
* **개선 (`v0.2.0`, Closed-Form Ridge + Feedback Blend):**
  1. L2 정규화된 질문 벡터 $\hat{q}$ 와 학습된 가중치의 내적으로 난이도와 목표 길이를 예측합니다.
     $$P_{\text{ridge}} = w_{\text{score}}^\top \hat{q} + b_{\text{score}}, \qquad \hat{L}_{\text{ridge}} = \exp\!\left(w_{\text{tokens}}^\top \hat{q} + b_{\text{tokens}}\right) - 1$$
  2. **고유사도 실시간 피드백 블렌딩:** `D_pref` 중 코사인 유사도가 `0.90` 이상인 거의 동일한 레퍼런스(예: 방금 웹 UI에서 피드백을 보낸 질문)가 존재하면, 유사도에 비례한 가중치 $\alpha = \min(0.75,\; 0.55 + 2.0 \cdot (\text{sim} - 0.90))$ 로 최근접 라벨과 Ridge 예측치를 블렌딩합니다.
     $$P(\text{win}_{\text{strong}} \mid q) = \alpha \cdot y_{\text{nearest}} + (1 - \alpha) \cdot P_{\text{ridge}}$$
  3. 산출된 난이도 승률은 `[0.001, 0.999]`, 목표 토큰 수 `target_tokens`는 `[min_tokens(64), max_tokens(2048)]` 범위로 보정한 뒤, 안전 버퍼 비율(`safety_buffer_ratio = 1.25`)을 곱해 호출 상한 `hard_limit_tokens`를 결정합니다.

---

### 4단계. 후보 모델별 효용 점수 $U(m, q)$ 계산 및 최종 모델 선택
등록된 모든 후보 모델 $m \in \{1, \dots, N\}$ 에 대해 Redis의 실시간 운영 지표(`queue_tokens`, 실측 `measured_tps`)를 불러와 아래 4개 항목을 계산합니다.

1. **자격 심사 (`qualified`):** $P(\text{win}_{\text{strong}} \mid q) \le \text{tier\_max}_m$ 여부를 판정합니다.
   * 자격 미달 모델은 `-100.0` 페널티를 부여해 선택 후보에서 제외합니다.
2. **모델 품질 승률 (`p_win_m`):** 해당 모델이 질문을 충분히 해결할 확률을 시그모이드 함수로 추정합니다.
   $$P(\text{win}_m \mid q) = \frac{1}{1 + \exp\!\left(-6.0 \cdot \left(\text{capability}_m - P(\text{win}_{\text{strong}} \mid q)\right)\right)}$$
3. **예상 응답 지연시간 (`est_latency_sec`):** 현재 대기열과 이번 요청의 목표 토큰을 실측 처리 속도로 나눕니다.
   $$\text{est\_latency}_m = \frac{\text{queued\_tokens}_m + \text{target\_tokens}}{\max(\text{measured\_tps}_m,\; 1.0)}$$
4. **예상 API 비용 (`est_cost`):** 모델 단가(100만 토큰당 USD)와 목표 토큰 수로 상대 비용을 산출합니다.
   $$\text{est\_cost}_m = \frac{\text{cost\_per\_1M}_m \times \text{target\_tokens}}{1000.0}$$

자격을 통과한 후보 모델들의 최종 효용 점수 $U(m, q)$ 를 계산하고, **가장 높은 점수를 얻은 모델 1개**를 최종 선택합니다.

$$U(m, q) = \text{zone\_bonus}_m + P(\text{win}_m \mid q) - \lambda_{\text{lat}} \cdot \text{est\_latency}_m - \lambda_{\text{cost}} \cdot \text{est\_cost}_m$$

* `zone_bonus_m`: 질문 난이도가 해당 티어의 담당 구역(`tier_min ~ tier_max`) 내부에 있으면 `+1.0`, 상위 티어가 하위 난이도를 대신 처리하면 `+0.2`
* 기본 가중치: $\lambda_{\text{lat}} = 0.020$, $\lambda_{\text{cost}} = 0.060$

---

### 5단계. 모델 추론 및 추론 토큰 가드레일 `[v0.2.0 개선]`
* 선택된 모델의 Redis 대기열(`queue_tokens:{tier_id}`)에 `target_tokens`를 가산한 뒤 Ollama(로컬) 또는 OpenAI 호환 API를 호출합니다.
* OpenAI 추론 모델은 질문 난이도에 따라 `reasoning_effort` (`low` / `medium`)를 동적으로 조절합니다.
* **추론 토큰 고갈 방지 (`v0.2.0` 개선):**
  * **기존:** `tier_2` (`gpt-6-luna`)에 최소 상한 `1024` 토큰을 적용해, 내부 사고 토큰(`reasoning_tokens`)이 `1024`에 도달하면 빈 응답이 반환되고 `4096`으로 재시도하는 지연 병목(P95 `21.93초`)이 발생했습니다.
  * **개선:** 최상위 외 추론 모델의 기본 상한을 `max(hard_limit_tokens * 3, 2048)`으로 확장해 불필요한 재시도 오버헤드를 제거했습니다.
* 만약 여전히 빈 응답(`content == ""`, `finish_reason == "length"`)이 감지되면 `max(cap * 2, 4096)`으로 1회 자동 재시도하며, 외부 API 장애 시에는 최하위 로컬 모델(`tier_1`)로 폴백합니다.

---

### 6단계. 사후 상태 갱신 및 온라인 자가 학습 `[v0.2.0 개선]`
* **실시간 메트릭 및 상태 갱신:**
  * 추론 종료 시 `queue_tokens`에서 `target_tokens`를 차감합니다.
  * 실측 처리 속도(`measured_tps`)를 지수이동평균(EMA)으로 업데이트합니다: `updated_tps = 0.7 * old_tps + 0.3 * instant_tps`.
  * 요청 수, 지연시간, 토큰(입력/가시 출력/내부 추론), 비용 절감액을 Prometheus `/metrics`에 기록하고, 빈 응답이 아닐 때만 Redis 캐시에 저장합니다.
* **사용자 피드백 기반 온라인 재학습 (`POST /v1/feedback`):**
  * **기존 (`v0.1.7`):** 3티어 고정 승격 테이블(`tier_1 -> tier_2 -> tier_3`)에 의존하고, `D_pref`만 수정했습니다.
  * **개선 (`v0.2.0`):** `next_idx = min(curr_idx + 1, len(AUTO_TIERS) - 1)`로 임의의 N-Tier 구조에서 동적 승격을 수행하며, `D_pref` 갱신 직후 **Ridge 분류기 전체 가중치를 즉시 재학습(수십 ms)** 하여 이후 들어오는 유사 질문들의 라우팅 정확도를 실시간으로 개선합니다.

---

## 3. 버전별 개선 요약 (`v0.1.7` vs `v0.2.0`)

| 구성 요소 | `v0.1.7` (기존 프로토타입) | `v0.2.0` (개선 버전) | 개선 효과 |
| :--- | :--- | :--- | :--- |
| 티어 구조 | 3티어 고정 + 구역 수동 기입 | 완전 동적 N-Tier + `params_b` 체급 비례 자동 구역 | 모델 수(1~N개) 변경 시 코드 수정 불필요, 초경량 모델(`0.5B`) 과부하 차단 |
| 난이도·토큰 예측 | `Top-4` 이웃 코사인 유사도 평균 (`SW Ranking`) | 전체 `D_pref` Closed-Form L2 Ridge + 고유사도 피드백 블렌딩 | 이웃 노이즈 감소, 다국어 일관성 및 오분류 개선 |
| 데이터셋 로딩 | 매 요청 Redis `lrange` + JSON 파싱 | 메모리 캐싱 (`D_PREF_CACHE`) + 피드백 시 동기화 | 요청당 라우팅 I/O 오버헤드 제거 |
| 중간 추론 모델 버퍼 | 최소 상한 `1024` (`tier_2` 하드코딩) | 최상위 외 추론 모델 최소 상한 `2048` 일반화 | `reasoning_tokens` 고갈로 인한 빈 응답 재시도 병목 완화 |
| 온라인 피드백 학습 | 고정 3티어 승격표 + 레코드 추가만 수행 | 동적 N-Tier 승격 + Ridge 가중치 즉시 재학습 | 피드백 효과가 단일 질문을 넘어 유사 질문군 전체로 일반화 |

---

## 4. 주요 하이퍼파라미터 참조 (`config.yaml`)

```yaml
routellm_params:
  scoring_mode: "ridge"      # "ridge" (학습형 Ridge) | "sw_ranking" (기존 Top-K 비교용)
  ridge_lambda: 0.45         # L2 정규화 계수 (0.3~0.6 권장)
  gamma: 15.0                # sw_ranking 모드 사용 시 유사도 가중 지수
  top_k_neighbors: 4         # sw_ranking 모드 사용 시 참조 이웃 수
  lambda_latency: 0.020      # 예상 지연시간(초) 페널티 가중치
  lambda_cost: 0.060         # 예상 비용 페널티 가중치
  safety_buffer_ratio: 1.25  # 예측 목표 토큰 대비 호출 상한 여유율
  min_tokens: 64             # 최소 목표 토큰 수
  max_tokens: 2048           # 최대 목표 토큰 수
```
