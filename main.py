import asyncio
import hashlib
import json
import math
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator, List, Literal, Optional

import httpx
import redis.asyncio as redis
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

try:
    import numpy as np
except ImportError:
    np = None

with open("config.yaml", "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)


def load_dotenv_file(filepath: str = ".env"):
    """외부 패키지 없이 .env 파일에서 OPENAI_API_KEY 등 환경변수를 안전하게 로드"""
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_dotenv_file()

redis_client = redis.from_url(CONFIG["router"]["redis_url"], decode_responses=True)
AUTO_TIERS: List[dict] = []
EMBED_DIM = 256

# =====================================================================
# 0. Prometheus 실시간 관제 메트릭 정의 (/metrics 엔드포인트용)
# =====================================================================
METRIC_REQUESTS = Counter(
    "router_requests_total",
    "Total LLM requests routed by tier, model, provider, and cache status",
    ["tier", "model", "provider", "cache_hit"],
)
METRIC_LATENCY = Histogram(
    "router_latency_seconds",
    "End-to-end request latency in seconds",
    ["tier", "model"],
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0],
)
METRIC_TOKENS = Counter(
    "router_tokens_total",
    "Total tokens consumed separated by prompt, visible_completion, and reasoning",
    ["tier", "model", "token_type"],
)
METRIC_COST_USD = Counter(
    "router_cost_usd_total",
    "Actual estimated USD cost incurred by routed requests",
    ["tier", "model"],
)
METRIC_BASELINE_COST_USD = Counter(
    "router_baseline_cost_usd_total",
    "Estimated USD cost if all requests had gone to the strongest Tier 3 model",
)
METRIC_COST_SAVED_USD = Counter(
    "router_cost_saved_usd_total",
    "Total USD saved compared to always calling the strongest Tier 3 model",
)
METRIC_CACHE_EVENTS = Counter(
    "router_cache_events_total",
    "Redis cache hit and miss counts",
    ["result"],
)
METRIC_QUEUE_TOKENS = Gauge(
    "router_queue_tokens",
    "Current in-flight queued tokens per tier",
    ["tier", "model"],
)
METRIC_NODE_TPS = Gauge(
    "router_node_tps",
    "Real-time measured tokens per second (TPS) per tier",
    ["tier", "model"],
)
METRIC_FEEDBACK = Counter(
    "router_feedback_total",
    "User satisfaction feedback counts from banner or API",
    ["satisfied"],
)


def estimate_usd_cost(cost_per_1m: float, prompt_tokens: int, completion_tokens: int) -> float:
    """입력/출력 토큰과 모델 단가(100만 토큰당 USD)로 추정 비용($) 산출"""
    # OpenAI 표준 비율(출력 단가가 입력의 약 4~5배)을 근사해 혼합 평균 단가(cost_per_1m) 적용
    total_tokens = max(prompt_tokens + completion_tokens, 0)
    return (total_tokens / 1_000_000.0) * float(cost_per_1m)

# RouteLLM 선호도 기준 데이터셋 D_pref (쉬운 단답 / 중간 개념 설명 / 고난도 코딩·아키텍처 3단계 분포)
INITIAL_PREFERENCE_SEED = [
    # Tier 1 영역 (0.00 ~ 0.30: 단순 인사, 단답, 짧은 일상 대화)
    {"q": "안녕 반가워 오늘 기분 어때", "label_win_s": 0.05, "ideal_tokens": 80},
    {"q": "고마워 잘 알겠어 네 아니오로 짧게 대답해줘", "label_win_s": 0.05, "ideal_tokens": 64},
    {"q": "오늘 날짜와 요일을 간단히 인사말과 함께 알려줘", "label_win_s": 0.10, "ideal_tokens": 90},
    {"q": "대한민국의 수도가 어디인지 한 문장으로 말해줘", "label_win_s": 0.12, "ideal_tokens": 80},
    {"q": "1더하기 1은 무엇인지 숫자만 답해줘", "label_win_s": 0.05, "ideal_tokens": 64},
    # Tier 2 영역 (0.30 ~ 0.65: 일반 개념 설명, 요약, 번역, 비교 질의응답)
    {"q": "클라우드 컴퓨팅이 무엇이고 온프레미스와 어떤 차이가 있는지 설명해줘", "label_win_s": 0.45, "ideal_tokens": 350},
    {"q": "인공지능과 머신러닝 딥러닝의 개념과 차이점을 요약해서 알려줘", "label_win_s": 0.48, "ideal_tokens": 360},
    {"q": "TCP와 UDP 프로토콜의 특징과 장단점을 비교해서 설명해줘", "label_win_s": 0.52, "ideal_tokens": 400},
    {"q": "다음 영어 기사를 자연스러운 한국어로 번역하고 핵심을 3줄로 요약해줘", "label_win_s": 0.42, "ideal_tokens": 320},
    {"q": "REST API와 GraphQL의 차이점과 각각 언제 사용하면 좋은지 알려줘", "label_win_s": 0.55, "ideal_tokens": 420},
    # Tier 3 영역 (0.65 ~ 1.00: 고난도 코딩, 버그/데드락 분석, 시스템 아키텍처 설계, 알고리즘 증명)
    {"q": "파이썬 비동기 서버에서 데드락이 발생하는 원인을 분석하고 리팩토링 코드를 구현해줘", "label_win_s": 0.92, "ideal_tokens": 900},
    {"q": "분산 시스템에서 멀티 티어 LLM 라우팅과 캐시 일관성을 보장하는 백엔드 아키텍처를 설계해줘", "label_win_s": 0.95, "ideal_tokens": 1000},
    {"q": "다익스트라 최단 경로 알고리즘을 러스트와 파이썬 코드로 각각 구현하고 시간 복잡도를 증명해줘", "label_win_s": 0.96, "ideal_tokens": 950},
    {"q": "쿠버네티스 환경에서 무중단 배포와 오토스케일링 파이프라인 코드를 작성하고 병목 지점을 분석해줘", "label_win_s": 0.90, "ideal_tokens": 880},
    {"q": "멀티스레드 환경에서 레이스 컨디션을 방지하는 락프리 큐 자료구조 코드를 작성하고 최적화해줘", "label_win_s": 0.97, "ideal_tokens": 1024},
]


# =====================================================================
# 1. 임베딩 벡터 추출 (OpenAI text-embedding-3-small 우선 + 로컬 백업)
# =====================================================================
def local_fallback_embedding(text: str) -> List[float]:
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    vec = [0.0] * EMBED_DIM
    tokens = cleaned.split(" ")
    features = list(tokens)
    for i in range(len(cleaned) - 1):
        features.append(cleaned[i:i + 2])
    for i in range(len(cleaned) - 2):
        features.append(cleaned[i:i + 3])

    for feat in features:
        h = int(hashlib.md5(feat.encode("utf-8")).hexdigest()[:8], 16)
        idx = h % (EMBED_DIM - 4)
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sign

    length = max(len(cleaned), 1)
    vec[EMBED_DIM - 4] = math.log1p(length) * 2.0
    vec[EMBED_DIM - 2] = math.log1p(len(tokens)) * 1.5
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 6) for v in vec]


async def get_query_embedding(text: str) -> List[float]:
    """
    RouteLLM 논문(Section 5)과 동일하게 OpenAI의 text-embedding-3-small을 호출하여
    문장의 실제 시맨틱 임베딩 벡터를 추출하고 Redis에 캐싱합니다.
    """
    cleaned = re.sub(r"\s+", " ", text.strip())
    emb_cache_key = "emb_v2:" + hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
    cached = await redis_client.get(emb_cache_key)
    if cached:
        return json.loads(cached)

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if api_key and not api_key.startswith("sk-여기에"):
        try:
            base_url = CONFIG["router"].get("openai_base_url", "https://api.openai.com/v1")
            emb_model = CONFIG["router"].get("embedding_model", "text-embedding-3-small")
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.post(
                    f"{base_url}/embeddings",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={"model": emb_model, "input": cleaned, "dimensions": EMBED_DIM},
                )
                resp.raise_for_status()
                vec = resp.json()["data"][0]["embedding"]
                await redis_client.setex(emb_cache_key, 86400 * 7, json.dumps(vec))
                return vec
        except Exception as e:
            print(f"[WARN] OpenAI 임베딩 호출 실패 (로컬 폴백 사용): {e}")

    return local_fallback_embedding(cleaned)


def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    if len(v1) != len(v2):
        return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1)) or 1.0
    n2 = math.sqrt(sum(b * b for b in v2)) or 1.0
    return dot / (n1 * n2)


# =====================================================================
# 2. 학습형 Ridge 회귀 난이도·토큰 분류기 (Closed-Form L2) + SW Ranking 폴백
# =====================================================================
def _l2_normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return list(vec)
    return [v / norm for v in vec]


def _cholesky_solve_multi(mat: List[List[float]], rhs_list: List[List[float]]) -> List[List[float]]:
    """순수 파이썬 Cholesky 분해 (A = L L^T)로 대칭 양정치 행렬의 다중 우변 연립방정식 해 계산"""
    n = len(mat)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row_i = L[i]
        for j in range(i):
            row_j = L[j]
            s = sum(row_i[k] * row_j[k] for k in range(j))
            row_i[j] = (mat[i][j] - s) / row_j[j]
        diag = mat[i][i] - sum(row_i[k] * row_i[k] for k in range(i))
        row_i[i] = math.sqrt(max(diag, 1e-12))

    solutions = []
    for b in rhs_list:
        # Forward substitution: L z = b
        z = [0.0] * n
        for i in range(n):
            row_i = L[i]
            s = sum(row_i[k] * z[k] for k in range(i))
            z[i] = (b[i] - s) / row_i[i]
        # Backward substitution: L^T x = z
        x = [0.0] * n
        for i in range(n - 1, -1, -1):
            s = sum(L[k][i] * x[k] for k in range(i + 1, n))
            x[i] = (z[i] - s) / L[i][i]
        solutions.append(x)
    return solutions


class RouteLLMRidgeModel:
    """
    전체 선호도 데이터셋(D_pref)의 256차원 임베딩 공간에서 난이도 승률 P(win_strong | q)와
    목표 토큰 수 log1p(ideal_tokens)를 동시에 학습하는 Closed-Form 분류기.
    - mode="kernel_ridge": 비선형 RBF 커널 K(x, y) = exp(-gamma * ||x - y||^2) + 정확 비정규화 편향(Schur Complement)
    - mode="ridge":        선형 L2 Ridge 회귀 (Primal/Dual 자동 선택)
    - numpy가 설치되어 있으면 BLAS 가속(~30ms), 없으면 순수 파이썬 Cholesky 분해로 폴백
    """

    def __init__(self):
        self.is_fitted: bool = False
        self.active_mode: str = "unfitted"  # "kernel_ridge" | "ridge"
        self.w_score: List[float] = []
        self.b_score: float = 0.5
        self.w_tokens: List[float] = []
        self.b_tokens: float = math.log1p(256.0)
        # RBF Kernel Ridge 전용 듀얼 계수 (N차원)
        self.alpha_score = None
        self.alpha_tokens = None
        self.rbf_gamma: float = 0.50
        self.ridge_lambda: float = 0.25
        self.train_samples: int = 0
        self.fit_time_ms: float = 0.0
        self.solver_backend: str = "unfitted"
        self._norm_matrix = None  # (N, D) 정규화 임베딩 캐시

    def fit(
        self,
        d_pref: List[dict],
        mode: str = "kernel_ridge",
        ridge_lambda: float = 0.45,
        kernel_lambda: float = 0.25,
        rbf_gamma: float = 0.50,
    ) -> bool:
        t0 = time.perf_counter()
        valid = [r for r in d_pref if isinstance(r.get("vec"), list) and len(r["vec"]) > 0]
        n = len(valid)
        if n < 3:
            self.is_fitted = False
            self._norm_matrix = None
            return False

        d = len(valid[0]["vec"])
        req_mode = str(mode or "kernel_ridge").strip().lower()
        if req_mode not in ("kernel_ridge", "ridge"):
            req_mode = "ridge"

        # numpy 없이 N > 400인 상태에서 RBF Kernel(N x N)을 순수 파이썬 Cholesky로 풀면 기동이 느려지므로 선형 Ridge로 안전 폴백
        if req_mode == "kernel_ridge" and np is None and n > 400:
            print(
                f"[WARN] N={n}개 비선형 RBF Kernel Ridge는 numpy가 필요합니다 ('uv add numpy'). "
                f"현재는 선형 Ridge로 자동 폴백합니다."
            )
            req_mode = "ridge"

        y_score = [float(r["label_win_s"]) for r in valid]
        y_tok = [math.log1p(max(float(r.get("ideal_tokens", 256)), 1.0)) for r in valid]

        if req_mode == "kernel_ridge":
            lam = max(float(kernel_lambda), 1e-4)
            gam = max(float(rbf_gamma), 1e-4)
            self.ridge_lambda = lam
            self.rbf_gamma = gam

            if np is not None:
                X = np.asarray([r["vec"] for r in valid], dtype=np.float64)
                norms = np.linalg.norm(X, axis=1, keepdims=True)
                norms = np.where(norms > 1e-12, norms, 1.0)
                X = X / norms
                self._norm_matrix = X

                # 단위 벡터 유클리드 거리 제곱: ||xi - xj||^2 = 2 - 2(xi . xj)
                d2 = np.maximum(0.0, 2.0 - 2.0 * (X @ X.T))
                A = np.exp(-gam * d2) + lam * np.eye(n, dtype=np.float64)

                # Schur Complement로 비정규화 편향(b) 포함 정확 해 산출:
                # (K + lam I) alpha + b * 1 = y,  1^T alpha = 0
                ones = np.ones(n, dtype=np.float64)
                Y_rhs = np.column_stack([
                    np.asarray(y_score, dtype=np.float64),
                    np.asarray(y_tok, dtype=np.float64),
                    ones,
                ])
                U = np.linalg.solve(A, Y_rhs)
                u_s, u_t, u_1 = U[:, 0], U[:, 1], U[:, 2]
                denom = float(np.sum(u_1)) or 1.0
                b_s = float(np.sum(u_s)) / denom
                b_t = float(np.sum(u_t)) / denom
                self.alpha_score = u_s - b_s * u_1
                self.alpha_tokens = u_t - b_t * u_1
                self.b_score = b_s
                self.b_tokens = b_t
                self.solver_backend = "numpy_rbf_kernel"
            else:
                X = [_l2_normalize(r["vec"]) for r in valid]
                self._norm_matrix = X
                A = [[0.0] * n for _ in range(n)]
                for i in range(n):
                    xi = X[i]
                    for j in range(i, n):
                        dot = sum(a * b for a, b in zip(xi, X[j]))
                        d2 = max(0.0, 2.0 - 2.0 * dot)
                        val = math.exp(-gam * d2)
                        A[i][j] = val
                        A[j][i] = val
                    A[i][i] += lam
                ones = [1.0] * n
                u_s, u_t, u_1 = _cholesky_solve_multi(A, [y_score, y_tok, ones])
                denom = sum(u_1) or 1.0
                b_s = sum(u_s) / denom
                b_t = sum(u_t) / denom
                self.alpha_score = [u_s[i] - b_s * u_1[i] for i in range(n)]
                self.alpha_tokens = [u_t[i] - b_t * u_1[i] for i in range(n)]
                self.b_score = b_s
                self.b_tokens = b_t
                self.solver_backend = "pure_python_rbf_kernel"

            self.active_mode = "kernel_ridge"
        else:
            lam = max(float(ridge_lambda), 1e-4)
            self.ridge_lambda = lam
            self.alpha_score = None
            self.alpha_tokens = None

            if np is not None:
                X = np.asarray([r["vec"] for r in valid], dtype=np.float64)
                norms = np.linalg.norm(X, axis=1, keepdims=True)
                norms = np.where(norms > 1e-12, norms, 1.0)
                X = X / norms
                self._norm_matrix = X

                mu_x = X.mean(axis=0)
                Xc = X - mu_x
                ys = np.asarray(y_score, dtype=np.float64)
                yt = np.asarray(y_tok, dtype=np.float64)
                mu_ys = float(ys.mean())
                mu_yt = float(yt.mean())
                Y_c = np.column_stack([ys - mu_ys, yt - mu_yt])

                if d <= n:
                    A = Xc.T @ Xc + lam * np.eye(d, dtype=np.float64)
                    W = np.linalg.solve(A, Xc.T @ Y_c)
                else:
                    K = Xc @ Xc.T + lam * np.eye(n, dtype=np.float64)
                    Alpha = np.linalg.solve(K, Y_c)
                    W = Xc.T @ Alpha

                w_s = W[:, 0]
                w_t = W[:, 1]
                self.w_score = w_s.tolist()
                self.b_score = float(mu_ys - float(np.dot(mu_x, w_s)))
                self.w_tokens = w_t.tolist()
                self.b_tokens = float(mu_yt - float(np.dot(mu_x, w_t)))
                self.solver_backend = "numpy_linear_ridge"
            else:
                X = [_l2_normalize(r["vec"]) for r in valid]
                self._norm_matrix = X

                mu_x = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
                Xc = [[X[i][j] - mu_x[j] for j in range(d)] for i in range(n)]
                mu_ys = sum(y_score) / n
                mu_yt = sum(y_tok) / n
                ys_c = [v - mu_ys for v in y_score]
                yt_c = [v - mu_yt for v in y_tok]

                if d <= n:
                    A = [[0.0] * d for _ in range(d)]
                    rhs_s = [0.0] * d
                    rhs_t = [0.0] * d
                    for i in range(n):
                        xi = Xc[i]
                        ysi = ys_c[i]
                        yti = yt_c[i]
                        for j in range(d):
                            xij = xi[j]
                            rhs_s[j] += xij * ysi
                            rhs_t[j] += xij * yti
                            row_j = A[j]
                            for k in range(j, d):
                                row_j[k] += xij * xi[k]
                    for j in range(d):
                        A[j][j] += lam
                        for k in range(j + 1, d):
                            A[k][j] = A[j][k]
                    w_s, w_t = _cholesky_solve_multi(A, [rhs_s, rhs_t])
                else:
                    K = [[0.0] * n for _ in range(n)]
                    for i in range(n):
                        xi = Xc[i]
                        for j in range(i, n):
                            val = sum(a * b for a, b in zip(xi, Xc[j]))
                            K[i][j] = val
                            K[j][i] = val
                        K[i][i] += lam
                    alpha_s, alpha_t = _cholesky_solve_multi(K, [ys_c, yt_c])
                    w_s = [sum(Xc[i][j] * alpha_s[i] for i in range(n)) for j in range(d)]
                    w_t = [sum(Xc[i][j] * alpha_t[i] for i in range(n)) for j in range(d)]

                self.w_score = w_s
                self.b_score = mu_ys - sum(mu_x[j] * w_s[j] for j in range(d))
                self.w_tokens = w_t
                self.b_tokens = mu_yt - sum(mu_x[j] * w_t[j] for j in range(d))
                self.solver_backend = "pure_python_linear_ridge"

            self.active_mode = "ridge"

        self.train_samples = n
        self.fit_time_ms = round((time.perf_counter() - t0) * 1000, 2)
        self.is_fitted = True
        return True

    def predict(self, q_vec: List[float], d_pref: List[dict], params: dict) -> dict:
        start_t = time.perf_counter()
        q_norm = _l2_normalize(q_vec)

        # 유사도 벡터 1회 계산으로 RBF 커널 추론 + 최근접 D_pref 조회를 동시에 처리
        best_sim = -1.0
        nearest_sample = None
        sims_vec = None

        if d_pref and self._norm_matrix is not None and len(self._norm_matrix) == len(d_pref):
            if np is not None:
                sims_vec = self._norm_matrix @ np.asarray(q_norm, dtype=np.float64)
                best_idx = int(np.argmax(sims_vec))
                best_sim = float(sims_vec[best_idx])
                nearest_sample = d_pref[best_idx]
            else:
                sims_vec = [sum(a * b for a, b in zip(q_norm, vec_norm)) for vec_norm in self._norm_matrix]
                best_idx = max(range(len(sims_vec)), key=lambda i: sims_vec[i])
                best_sim = float(sims_vec[best_idx])
                nearest_sample = d_pref[best_idx]
        elif d_pref:
            for sample in d_pref:
                sim = cosine_similarity(q_norm, sample["vec"])
                if sim > best_sim or nearest_sample is None:
                    best_sim = sim
                    nearest_sample = sample
        if best_sim < 0.0 and nearest_sample is None:
            best_sim = 0.0

        if self.active_mode == "kernel_ridge" and self.alpha_score is not None and sims_vec is not None:
            if np is not None:
                k_q = np.exp(-self.rbf_gamma * np.maximum(0.0, 2.0 - 2.0 * sims_vec))
                model_p = float(np.dot(k_q, self.alpha_score)) + self.b_score
                model_log_tok = float(np.dot(k_q, self.alpha_tokens)) + self.b_tokens
            else:
                k_q = [math.exp(-self.rbf_gamma * max(0.0, 2.0 - 2.0 * s)) for s in sims_vec]
                model_p = sum(k * a for k, a in zip(k_q, self.alpha_score)) + self.b_score
                model_log_tok = sum(k * a for k, a in zip(k_q, self.alpha_tokens)) + self.b_tokens
            base_method = "rbf_kernel_ridge"
        else:
            model_p = sum(w * x for w, x in zip(self.w_score, q_norm)) + self.b_score
            model_log_tok = sum(w * x for w, x in zip(self.w_tokens, q_norm)) + self.b_tokens
            base_method = "linear_ridge"

        model_tokens = max(1.0, math.expm1(max(0.0, min(model_log_tok, 10.0))))

        # 직전 피드백(/v1/feedback) 등으로 거의 동일한 질문(sim >= 0.90)이 존재하면 즉시 우선 반영
        scoring_method = base_method
        p_win_strong = model_p
        pred_tokens_float = model_tokens
        if best_sim >= 0.90 and nearest_sample is not None:
            blend_w = min(0.75, 0.55 + (best_sim - 0.90) * 2.0)
            p_win_strong = blend_w * float(nearest_sample["label_win_s"]) + (1.0 - blend_w) * model_p
            pred_tokens_float = blend_w * float(nearest_sample["ideal_tokens"]) + (1.0 - blend_w) * model_tokens
            scoring_method = f"{base_method}+feedback_blend"

        p_win_strong = max(0.001, min(0.999, p_win_strong))
        bt_logit_diff = math.log(p_win_strong / (1.0 - p_win_strong))

        predicted_tokens = int(round(pred_tokens_float))
        predicted_tokens = max(params["min_tokens"], min(predicted_tokens, params["max_tokens"]))

        calc_ms = round((time.perf_counter() - start_t) * 1000, 3)
        return {
            "p_win_strong": round(p_win_strong, 4),
            "bt_logit_diff": round(bt_logit_diff, 4),
            "predicted_target_tokens": predicted_tokens,
            "max_similarity": round(best_sim, 4),
            "nearest_reference_query": nearest_sample["q"] if nearest_sample else "",
            "scoring_method": scoring_method,
            "calc_overhead_ms": calc_ms,
        }


D_PREF_CACHE: List[dict] = []
RIDGE_MODEL = RouteLLMRidgeModel()


def _fit_ridge_from_config(d_pref: List[dict]) -> bool:
    params = CONFIG.get("routellm_params", {})
    mode = str(params.get("scoring_mode", "kernel_ridge")).strip().lower()
    ridge_lam = float(params.get("ridge_lambda", 0.45))
    kernel_lam = float(params.get("kernel_lambda", 0.25))
    rbf_gam = float(params.get("rbf_gamma", 0.50))
    return RIDGE_MODEL.fit(
        d_pref,
        mode=mode,
        ridge_lambda=ridge_lam,
        kernel_lambda=kernel_lam,
        rbf_gamma=rbf_gam,
    )


async def load_preference_dataset(force_reload: bool = False) -> List[dict]:
    """
    build_dataset.py로 생성된 증강 데이터셋(d_pref_train.json)을 우선 로드해 메모리에 캐싱하고,
    설정된 분류기(RBF Kernel Ridge 또는 Linear Ridge)를 자동 학습합니다.
    """
    global D_PREF_CACHE
    if D_PREF_CACHE and not force_reload and RIDGE_MODEL.is_fitted:
        return D_PREF_CACHE

    raw_list = await redis_client.lrange("routellm:d_pref_v2", 0, -1)

    if os.path.exists("data/d_pref_train.json"):
        with open("data/d_pref_train.json", "r", encoding="utf-8") as f:
            file_records = json.load(f)
        if not raw_list or len(raw_list) < len(file_records):
            await redis_client.delete("routellm:d_pref_v2")
            pipe = redis_client.pipeline()
            for rec in file_records:
                pipe.rpush("routellm:d_pref_v2", json.dumps(rec, ensure_ascii=False))
            await pipe.execute()
            print(f"=== [D_pref 로드 완료] data/d_pref_train.json에서 총 {len(file_records)}개 증강 데이터 적재 ===")
            raw_list = await redis_client.lrange("routellm:d_pref_v2", 0, -1)
    elif not raw_list:
        for item in INITIAL_PREFERENCE_SEED:
            vec = await get_query_embedding(item["q"])
            record = {
                "q": item["q"],
                "vec": vec,
                "label_win_s": item["label_win_s"],
                "ideal_tokens": item["ideal_tokens"],
            }
            await redis_client.rpush("routellm:d_pref_v2", json.dumps(record, ensure_ascii=False))
        raw_list = await redis_client.lrange("routellm:d_pref_v2", 0, -1)

    D_PREF_CACHE = [json.loads(r) for r in raw_list]
    if _fit_ridge_from_config(D_PREF_CACHE):
        extra = f", γ={RIDGE_MODEL.rbf_gamma}" if RIDGE_MODEL.active_mode == "kernel_ridge" else ""
        print(
            f"=== [분류기 학습 완료: {RIDGE_MODEL.active_mode}] 샘플 {RIDGE_MODEL.train_samples}개, "
            f"λ={RIDGE_MODEL.ridge_lambda}{extra}, 소요 {RIDGE_MODEL.fit_time_ms}ms ({RIDGE_MODEL.solver_backend}) ==="
        )
    return D_PREF_CACHE


def routellm_sw_ranking_and_token_predict(q_vec: List[float], d_pref: List[dict]) -> dict:
    start_t = time.perf_counter()
    params = CONFIG["routellm_params"]
    gamma = float(params.get("gamma", 15.0))
    k = int(params.get("top_k_neighbors", 4))

    scored_samples = []
    for sample in d_pref:
        sim = cosine_similarity(q_vec, sample["vec"])
        scored_samples.append((sim, sample))

    scored_samples.sort(key=lambda x: x[0], reverse=True)
    top_k = scored_samples[:k]

    best_sim, nearest_sample = top_k[0] if top_k else (0.0, None)
    max_s = max(best_sim, 1e-6)

    weighted_win_s_sum = 0.0
    weighted_token_sum = 0.0
    weight_total = 0.0

    for sim, sample in top_k:
        scaled_sim = max(-1.0, min(1.0, sim / max_s))
        omega = math.pow(gamma, 1.0 + scaled_sim * 2.5)

        weighted_win_s_sum += omega * float(sample["label_win_s"])
        weighted_token_sum += omega * float(sample["ideal_tokens"])
        weight_total += omega

    p_win_strong = (weighted_win_s_sum / weight_total) if weight_total > 0 else 0.5
    p_win_strong = max(0.001, min(0.999, p_win_strong))
    bt_logit_diff = math.log(p_win_strong / (1.0 - p_win_strong))

    predicted_tokens = int(round(weighted_token_sum / weight_total)) if weight_total > 0 else 256
    predicted_tokens = max(params["min_tokens"], min(predicted_tokens, params["max_tokens"]))

    calc_ms = round((time.perf_counter() - start_t) * 1000, 3)
    return {
        "p_win_strong": round(p_win_strong, 4),
        "bt_logit_diff": round(bt_logit_diff, 4),
        "predicted_target_tokens": predicted_tokens,
        "max_similarity": round(best_sim, 4),
        "nearest_reference_query": nearest_sample["q"] if nearest_sample else "",
        "scoring_method": "sw_ranking",
        "calc_overhead_ms": calc_ms,
    }


def predict_query_difficulty_and_tokens(q_vec: List[float], d_pref: List[dict]) -> dict:
    """config.yaml의 scoring_mode에 따라 비선형 RBF Kernel Ridge, 선형 Ridge, 또는 기존 SW Ranking을 실행"""
    params = CONFIG["routellm_params"]
    mode = str(params.get("scoring_mode", "kernel_ridge")).strip().lower()
    if mode in ("kernel_ridge", "ridge") and RIDGE_MODEL.is_fitted:
        return RIDGE_MODEL.predict(q_vec, d_pref, params)
    return routellm_sw_ranking_and_token_predict(q_vec, d_pref)


def routellm_matrix_factorization_win_prob(model_capability: float, sw_p_win_s: float) -> float:
    margin = (model_capability - sw_p_win_s) * 6.0
    return round(1.0 / (1.0 + math.exp(-margin)), 4)


# =====================================================================
# 3. 완전 동적 N-Tier 모델 풀 자동 검증 및 체급 비례 담당 구역 계산
# =====================================================================
def compute_physical_capability_ceiling(params_b: float) -> float:
    """
    모델의 실제 파라미터 규모(params_b)에 기반한 물리적 난이도 상한선(0.0 ~ 1.0) 산출
    - 0.5B  -> ~0.09 (초단순 인사/단답 전용으로 자동 보호)
    - 3.0B  -> ~0.30 (간단한 요약/일상 질문)
    - 12.0B -> ~0.56 (일반 개념 설명/번역/중간 난이도)
    - 100B+ -> 1.00  (고난도 코딩/아키텍처/심층 추론)
    """
    return round(min(0.95, max(0.08, math.log1p(max(params_b, 0.1)) / math.log1p(100.0))), 2)


async def discover_and_build_tiers():
    """
    config.yaml에 등록된 N개(1개~무제한)의 모델을 읽어 OpenAI 활성 모델을 자동 검증하고,
    파라미터 크기와 비용 순으로 정렬한 뒤 체급 비례 담당 구역(Zone)을 완전 동적으로 할당합니다.
    """
    global AUTO_TIERS
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    available_openai_models = set()

    if api_key and not api_key.startswith("sk-여기에"):
        try:
            base_url = CONFIG["router"].get("openai_base_url", "https://api.openai.com/v1")
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(
                    f"{base_url}/models",
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                if resp.status_code == 200:
                    for item in resp.json().get("data", []):
                        available_openai_models.add(item["id"])
        except Exception as e:
            print(f"[WARN] OpenAI 활성 모델 목록 조회 실패: {e}")

    discovered = []
    models_cfg = CONFIG.get("models", [])
    for m_cfg in models_cfg:
        provider = m_cfg["provider"]
        chosen_model = m_cfg["model"]

        if provider == "openai" and available_openai_models:
            for cand in m_cfg.get("fallback_models", [chosen_model]):
                if cand in available_openai_models:
                    chosen_model = cand
                    break

        discovered.append({
            "node_name": m_cfg["name"],
            "provider": provider,
            "base_url": m_cfg["base_url"],
            "model": chosen_model,
            "parameter_size_b": float(m_cfg["params_b"]),
            "cost_per_1m_tokens": float(m_cfg["cost_per_1m_tokens"]),
            "initial_tps": float(m_cfg["initial_tps"]),
            "manual_min_p_win": m_cfg.get("tier_min_p_win"),
            "manual_max_p_win": m_cfg.get("tier_max_p_win"),
        })

    discovered.sort(key=lambda x: (x["parameter_size_b"], x["cost_per_1m_tokens"]))
    total_n = len(discovered)
    min_log = math.log1p(discovered[0]["parameter_size_b"]) if discovered else 0.0
    max_log = math.log1p(discovered[-1]["parameter_size_b"]) if discovered else 1.0
    span = max(max_log - min_log, 1e-5)

    prev_max = 0.0
    for idx, item in enumerate(discovered):
        item["tier_index"] = idx
        item["total_tiers"] = total_n
        item["tier_id"] = f"tier_{idx + 1}"
        item["is_strongest"] = (idx == total_n - 1)

        if total_n == 1:
            item["capability_score"] = 0.95
            tier_min, tier_max = 0.00, 1.00
        else:
            norm_p = (math.log1p(item["parameter_size_b"]) - min_log) / span
            item["capability_score"] = round(0.25 + norm_p * 0.70, 4)

            if item["manual_min_p_win"] is not None and item["manual_max_p_win"] is not None:
                tier_min = float(item["manual_min_p_win"])
                tier_max = float(item["manual_max_p_win"])
            else:
                tier_min = round(prev_max, 2)
                if idx == total_n - 1:
                    tier_max = 1.00
                else:
                    phys_cap = compute_physical_capability_ceiling(item["parameter_size_b"])
                    # 남은 상위 티어들을 위해 최소 여유 구간을 남기면서 물리적 체급 상한 적용
                    remaining = total_n - 1 - idx
                    max_allowed = round(1.00 - 0.10 * remaining, 2)
                    tier_max = round(min(max(phys_cap, tier_min + 0.05), max_allowed), 2)

        item["tier_min_p_win"] = tier_min
        item["tier_max_p_win"] = tier_max
        prev_max = tier_max

        tps_key = f"node_tps:{item['tier_id']}"
        if not await redis_client.exists(tps_key):
            await redis_client.set(tps_key, item["initial_tps"])
        curr_tps = float(await redis_client.get(tps_key) or item["initial_tps"])
        METRIC_NODE_TPS.labels(tier=item["tier_id"], model=item["model"]).set(curr_tps)
        METRIC_QUEUE_TOKENS.labels(tier=item["tier_id"], model=item["model"]).set(0.0)

    AUTO_TIERS = discovered
    print(f"=== [Dynamic {total_n}-Tier 모델 풀 구축 완료] 총 {total_n}개 모델 활성화 ===")
    for t in AUTO_TIERS:
        print(
            f" -> {t['tier_id']} [{t['provider']}] {t['model']} "
            f"(Params: {t['parameter_size_b']}B, Zone: {t['tier_min_p_win']:.2f}~{t['tier_max_p_win']:.2f}, "
            f"Cost: ${t['cost_per_1m_tokens']}/1M)"
        )


async def select_optimal_model_routellm_latency(
    sw_result: dict,
    target_tokens: int,
) -> tuple[dict, List[dict]]:
    if not AUTO_TIERS:
        await discover_and_build_tiers()

    params = CONFIG["routellm_params"]
    lambda_lat = float(params.get("lambda_latency", 0.035))
    lambda_cost = float(params.get("lambda_cost", 0.060))
    zone_base = float(params.get("zone_match_bonus", 0.75))
    zone_over = float(params.get("zone_overflow_bonus", 0.20))
    soft_margin = max(float(params.get("zone_soft_margin", 0.05)), 0.0)
    p_win_s = sw_result["p_win_strong"]

    evaluations = []
    for t in AUTO_TIERS:
        tier_id = t["tier_id"]
        queued_tokens = float(await redis_client.get(f"queue_tokens:{tier_id}") or 0.0)
        measured_tps = float(await redis_client.get(f"node_tps:{tier_id}") or t["initial_tps"])
        measured_tps = max(measured_tps, 1.0)

        p_win_m = routellm_matrix_factorization_win_prob(t["capability_score"], p_win_s)
        est_latency_sec = round((queued_tokens + target_tokens) / measured_tps, 2)
        est_cost = (t["cost_per_1m_tokens"] * target_tokens) / 1000.0

        tier_min = t["tier_min_p_win"]
        tier_max = t["tier_max_p_win"]
        is_qualified = (p_win_s <= tier_max)

        if not is_qualified:
            zone_match_bonus = 0.0
            utility_score = round(-100.0 + p_win_m - (lambda_lat * est_latency_sec), 4)
        else:
            # [v0.3.0 Soft Zone Margin] 최상위 외 티어는 상한선 직전(soft_margin) 구간에서 보너스를 선형 감쇠
            # -> 경계선 아슬아슬한 고난도 질문이나 대기열 누적 시 상위 티어로 자연스럽게 승격/분산
            if tier_min <= p_win_s <= tier_max:
                eff_margin = min(soft_margin, (tier_max - tier_min) * 0.15)
                if (not t.get("is_strongest", False)) and eff_margin > 0.0 and (tier_max - p_win_s) < eff_margin:
                    margin_ratio = max(0.0, (tier_max - p_win_s) / eff_margin)
                    zone_match_bonus = round(zone_over + (zone_base - zone_over) * margin_ratio, 4)
                else:
                    zone_match_bonus = zone_base
            else:
                zone_match_bonus = zone_over

            utility_score = round(
                zone_match_bonus + p_win_m - (lambda_lat * est_latency_sec) - (lambda_cost * est_cost),
                4,
            )

        evaluations.append({
            "tier_info": t,
            "tier_id": tier_id,
            "provider": t["provider"],
            "model": t["model"],
            "node_name": t["node_name"],
            "qualified": is_qualified,
            "tier_zone": f"{tier_min:.2f} ~ {tier_max:.2f}",
            "zone_bonus": zone_match_bonus,
            "p_win_m": p_win_m,
            "queued_tokens": int(queued_tokens),
            "measured_tps": round(measured_tps, 2),
            "est_latency_sec": est_latency_sec,
            "utility_score": utility_score,
        })

    evaluations.sort(key=lambda x: x["utility_score"], reverse=True)
    return evaluations[0]["tier_info"], evaluations


async def invoke_model_backend(
    tier_info: dict,
    messages: List[dict],
    max_tokens: int,
    p_win_s: float = 0.5,
) -> tuple[str, int, int, int, str]:
    """
    provider가 'ollama'(라즈베리파이 로컬)인지 'openai'(클라우드 GPT)인지에 따라 호출하며,
    GPT-5/6 등 최신 추론 모델의 '내부 사고 토큰(reasoning_tokens) 고갈로 인한 빈 응답'을 원천 방지합니다.
    반환값: (답변 텍스트, 입력 토큰 수, 출력 토큰 수, 내부 추론 토큰 수, 적용된 reasoning_effort)
    """
    provider = tier_info["provider"]
    base_url = tier_info["base_url"]
    model_name = tier_info["model"]
    is_strongest = bool(tier_info.get("is_strongest", False))
    tier_max_zone = float(tier_info.get("tier_max_p_win", 1.0))

    async with httpx.AsyncClient(timeout=90.0) as client:
        if provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY", "").strip()
            if not api_key or api_key.startswith("sk-여기에"):
                raise RuntimeError("OPENAI_API_KEY가 .env 파일에 설정되지 않았습니다.")

            is_reasoning_model = model_name.startswith(("gpt-6", "gpt-5", "o1", "o3", "o4"))

            # [동적 N-Tier 추론 강도 & 추론 버퍼 제어]
            # 최상위 티어(is_strongest)가 아닌 경량/중간 추론 모델은 low + 최소 2048 버퍼(1024 고갈 재시도 제거!)
            if is_reasoning_model:
                if not is_strongest and p_win_s <= tier_max_zone:
                    effort = "low"
                    effective_cap = max(max_tokens * 3, 2048)
                else:
                    effort = "medium"
                    effective_cap = max(max_tokens * 3, 2500)
            else:
                effort = "none"
                effective_cap = max_tokens

            async def _call_openai(cap: int, use_effort: Optional[str]):
                payload = {
                    "model": model_name,
                    "messages": messages,
                    "max_completion_tokens": cap,
                }
                if use_effort and use_effort != "none":
                    payload["reasoning_effort"] = use_effort

                resp = await client.post(
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=payload,
                )
                # 일부 모델이 reasoning_effort 파라미터를 미지원(400)할 경우 제거 후 즉시 재시도
                if resp.status_code == 400 and "reasoning_effort" in payload:
                    payload.pop("reasoning_effort", None)
                    resp = await client.post(
                        f"{base_url}/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}"},
                        json=payload,
                    )
                resp.raise_for_status()
                return resp.json()

            data = await _call_openai(effective_cap, effort if is_reasoning_model else None)
            choice = data["choices"][0]
            content = (choice["message"].get("content") or "").strip()
            finish_reason = choice.get("finish_reason", "")
            usage = data.get("usage", {})
            reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0

            # [안전장치: Reasoning Token Starvation 자동 복구]
            # 내부 사고 토큰이 상한을 다 써버려서 빈 답변("")이 왔다면 상한을 2배로 늘려 1회 자동 재시도!
            if not content and finish_reason == "length":
                retry_cap = max(effective_cap * 2, 4096)
                print(
                    f"[WARN] {model_name} 추론 토큰 고갈(reasoning_tokens={reasoning_tokens})로 빈 응답 감지 -> "
                    f"max_completion_tokens={retry_cap}로 자동 재시도"
                )
                data = await _call_openai(retry_cap, "medium" if is_strongest else "low")
                choice = data["choices"][0]
                content = (choice["message"].get("content") or "").strip()
                usage = data.get("usage", {})
                reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0

            return content, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), reasoning_tokens, effort
        else:
            ollama_payload = {
                "model": model_name,
                "messages": messages,
                "stream": False,
                "options": {"num_predict": max_tokens},
            }
            resp = await client.post(f"{base_url}/api/chat", json=ollama_payload)
            resp.raise_for_status()
            data = resp.json()
            content = (data.get("message", {}).get("content") or "").strip()
            return content, data.get("prompt_eval_count", 0), data.get("eval_count", 0), 0, "local"


def _is_transient_backend_error(exc: Exception) -> bool:
    """503/429/5xx 또는 네트워크 타임아웃처럼 짧은 재시도로 회복 가능한 일시적 오류 여부 판별"""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response is not None and exc.response.status_code in (408, 429, 500, 502, 503, 504)
    if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError)):
        return True
    return False


def build_smart_fallback_chain(chosen_tier: dict, all_tiers: List[dict]) -> List[dict]:
    """
    [품질 보존형 동적 N-Tier 스마트 폴백 체인]
    1순위: 현재 티어보다 상위 티어 (가까운 상위 모델부터 순차 승격 -> 답변 품질 보호!)
    2순위: 현재 티어보다 하위 티어 (가까운 하위 모델부터 최하위 로컬 모델까지 순차 하강 -> 서비스 생존 보장!)
    예) 3-Tier에서 tier_2 장애 시: tier_3 (우회 승격) -> tier_1 (외부 API 전체 장애 시 최후 폴백)
    """
    if not all_tiers:
        return []
    curr_idx = next((i for i, t in enumerate(all_tiers) if t["tier_id"] == chosen_tier["tier_id"]), 0)
    upward = all_tiers[curr_idx + 1:]
    downward = list(reversed(all_tiers[:curr_idx]))
    return upward + downward


async def invoke_with_smart_fallback(
    chosen_tier: dict,
    messages: List[dict],
    max_tokens: int,
    p_win_s: float = 0.5,
    retry_delay_sec: float = 0.8,
) -> tuple[dict, str, int, int, int, str, bool, str]:
    """
    1) 선택된 티어 1차 호출
    2) 일시 오류(503/429/타임아웃 등)면 동일 티어 1회 짧은 재시도 (비용·품질 그대로 보존)
    3) 여전히 실패하면 build_smart_fallback_chain 순서대로 상위 티어 우선 우회 -> 최후에만 하위/로컬 폴백
    """
    orig_tid = chosen_tier["tier_id"]
    orig_model = chosen_tier["model"]
    last_exc: Optional[Exception] = None

    # 1차 시도
    try:
        content, p_tok, c_tok, r_tok, effort = await invoke_model_backend(
            chosen_tier, messages, max_tokens, p_win_s=p_win_s
        )
        return chosen_tier, content, p_tok, c_tok, r_tok, effort, False, "none"
    except Exception as e:
        last_exc = e
        if _is_transient_backend_error(e):
            print(
                f"[WARN] {orig_tid}({orig_model}) 일시 오류 감지 -> {retry_delay_sec}초 후 동일 티어 1회 재시도: {e}"
            )
            await asyncio.sleep(retry_delay_sec)
            try:
                content, p_tok, c_tok, r_tok, effort = await invoke_model_backend(
                    chosen_tier, messages, max_tokens, p_win_s=p_win_s
                )
                return chosen_tier, content, p_tok, c_tok, r_tok, effort, False, f"retry_ok:{orig_tid}"
            except Exception as retry_e:
                last_exc = retry_e
                print(f"[WARN] {orig_tid}({orig_model}) 재시도 실패 -> 스마트 폴백 체인 진입: {retry_e}")
        else:
            print(f"[WARN] {orig_tid}({orig_model}) 호출 실패 -> 스마트 폴백 체인 진입: {e}")

    # 2단계: 품질 보존형 동적 N-Tier 폴백 체인 (상위 티어 우선 -> 최후에 하위/로컬)
    fallback_chain = build_smart_fallback_chain(chosen_tier, AUTO_TIERS)
    orig_idx = chosen_tier.get("tier_index", 0)
    for cand_tier in fallback_chain:
        cand_tid = cand_tier["tier_id"]
        cand_model = cand_tier["model"]
        direction = "escalated" if cand_tier.get("tier_index", 0) > orig_idx else "downgraded"
        try:
            print(f"[FALLBACK] {orig_tid}({orig_model}) -> {cand_tid}({cand_model}) [{direction}]")
            content, p_tok, c_tok, r_tok, effort = await invoke_model_backend(
                cand_tier, messages, max_tokens, p_win_s=p_win_s
            )
            return (
                cand_tier,
                content,
                p_tok,
                c_tok,
                r_tok,
                effort,
                True,
                f"{direction}:{orig_tid}->{cand_tid}",
            )
        except Exception as fb_e:
            last_exc = fb_e
            print(f"[WARN] 폴백 후보 {cand_tid}({cand_model})도 실패: {fb_e}")

    raise RuntimeError(f"모든 모델 티어 호출 및 스마트 폴백 실패: {last_exc}")


async def stream_model_backend(
    tier_info: dict,
    messages: List[dict],
    max_tokens: int,
    p_win_s: float = 0.5,
) -> AsyncIterator[dict]:
    """
    OpenAI 호환 실시간 SSE 스트리밍 백엔드 제너레이터 (OpenAI API & 로컬 Ollama 모두 지원).
    이벤트 형식:
      - {"type": "token", "content": "<str>"}
      - {"type": "done", "prompt_tokens": int, "completion_tokens": int, "reasoning_tokens": int, "effort": str}
    """
    provider = tier_info["provider"]
    base_url = tier_info["base_url"]
    model_name = tier_info["model"]
    is_strongest = bool(tier_info.get("is_strongest", False))
    tier_max_zone = float(tier_info.get("tier_max_p_win", 1.0))

    async with httpx.AsyncClient(timeout=httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0)) as client:
        if provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY", "").strip()
            if not api_key or api_key.startswith("sk-여기에"):
                raise RuntimeError("OPENAI_API_KEY가 .env 파일에 설정되지 않았습니다.")

            is_reasoning_model = model_name.startswith(("gpt-6", "gpt-5", "o1", "o3", "o4"))
            if is_reasoning_model:
                if not is_strongest and p_win_s <= tier_max_zone:
                    effort = "low"
                    effective_cap = max(max_tokens * 3, 2048)
                else:
                    effort = "medium"
                    effective_cap = max(max_tokens * 3, 2500)
            else:
                effort = "none"
                effective_cap = max_tokens

            payload = {
                "model": model_name,
                "messages": messages,
                "max_completion_tokens": effective_cap,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if is_reasoning_model and effort != "none":
                payload["reasoning_effort"] = effort

            headers = {"Authorization": f"Bearer {api_key}"}

            # 일부 모델이 reasoning_effort 또는 stream_options 미지원(400) 시 자동 제거 재시도
            for _ in range(3):
                async with client.stream(
                    "POST",
                    f"{base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                ) as resp:
                    if resp.status_code == 400:
                        if "reasoning_effort" in payload:
                            payload.pop("reasoning_effort", None)
                            effort = "none"
                            continue
                        if "stream_options" in payload:
                            payload.pop("stream_options", None)
                            continue
                    resp.raise_for_status()

                    prompt_tokens = 0
                    completion_tokens = 0
                    reasoning_tokens = 0
                    emitted_chars = 0

                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        if line.startswith("data:"):
                            raw = line[5:].strip()
                            if not raw or raw == "[DONE]":
                                continue
                            try:
                                chunk = json.loads(raw)
                            except json.JSONDecodeError:
                                continue

                            usage = chunk.get("usage")
                            if usage:
                                prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens) or prompt_tokens)
                                completion_tokens = int(
                                    usage.get("completion_tokens", completion_tokens) or completion_tokens
                                )
                                details = usage.get("completion_tokens_details") or {}
                                reasoning_tokens = int(details.get("reasoning_tokens", reasoning_tokens) or reasoning_tokens)

                            choices = chunk.get("choices") or []
                            if choices:
                                delta = choices[0].get("delta") or {}
                                token_text = delta.get("content")
                                if token_text:
                                    emitted_chars += len(token_text)
                                    yield {"type": "token", "content": token_text}

                    if completion_tokens == 0 and emitted_chars > 0:
                        completion_tokens = max(1, emitted_chars // 3)
                    if prompt_tokens == 0:
                        prompt_tokens = max(1, sum(len(m.get("content", "")) for m in messages) // 3)

                    yield {
                        "type": "done",
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "reasoning_tokens": reasoning_tokens,
                        "effort": effort,
                    }
                    return
        else:
            ollama_payload = {
                "model": model_name,
                "messages": messages,
                "stream": True,
                "options": {"num_predict": max_tokens},
            }
            async with client.stream("POST", f"{base_url}/api/chat", json=ollama_payload) as resp:
                resp.raise_for_status()
                prompt_tokens = 0
                completion_tokens = 0
                emitted_chars = 0

                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    token_text = (chunk.get("message") or {}).get("content")
                    if token_text:
                        emitted_chars += len(token_text)
                        yield {"type": "token", "content": token_text}

                    if chunk.get("done"):
                        prompt_tokens = int(chunk.get("prompt_eval_count", 0) or 0)
                        completion_tokens = int(chunk.get("eval_count", 0) or 0)

                if completion_tokens == 0 and emitted_chars > 0:
                    completion_tokens = max(1, emitted_chars // 3)
                yield {
                    "type": "done",
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "reasoning_tokens": 0,
                    "effort": "local",
                }


async def stream_with_smart_fallback(
    chosen_tier: dict,
    messages: List[dict],
    max_tokens: int,
    p_win_s: float = 0.5,
    retry_delay_sec: float = 0.8,
) -> AsyncIterator[dict]:
    """
    스트리밍 중 첫 토큰 전송 전(Pre-First-Token) 오류 발생 시 스마트 폴백 체인 자동 실행:
      1) 일시 오류면 동일 티어 1회 짧은 재시도
      2) 여전히 실패하면 상위 티어 우선 우회 -> 최후에만 로컬 티어 폴백
    """
    orig_tid = chosen_tier["tier_id"]
    orig_model = chosen_tier["model"]
    orig_idx = chosen_tier.get("tier_index", 0)

    # 시도 목록 구성: [(tier_info, is_retry_of_orig, is_fallback, detail)]
    attempts = [(chosen_tier, False, False, "none")]
    emitted_any_token = False
    last_exc: Optional[Exception] = None

    # 1차 + 일시 오류 재시도 + 스마트 폴백 체인 순회
    tried_fallback_chain = False
    idx = 0
    while idx < len(attempts):
        cand_tier, is_retry, is_fb, detail = attempts[idx]
        idx += 1
        try:
            announced = False
            async for ev in stream_model_backend(cand_tier, messages, max_tokens, p_win_s=p_win_s):
                if not announced:
                    yield {
                        "type": "tier_active",
                        "tier_info": cand_tier,
                        "fallback_used": is_fb,
                        "fallback_detail": detail,
                    }
                    announced = True
                if ev["type"] == "token":
                    emitted_any_token = True
                yield ev
            return
        except Exception as e:
            last_exc = e
            if emitted_any_token:
                # 이미 클라이언트에게 토큰이 일부 전송된 뒤의 중단이면 문장 깨짐 방지를 위해 종료
                raise
            if (not is_fb) and (not is_retry) and _is_transient_backend_error(e):
                print(
                    f"[WARN][STREAM] {orig_tid}({orig_model}) 일시 오류 감지 -> "
                    f"{retry_delay_sec}초 후 동일 티어 1회 재시도: {e}"
                )
                await asyncio.sleep(retry_delay_sec)
                attempts.insert(idx, (chosen_tier, True, False, f"retry_ok:{orig_tid}"))
                continue
            if not tried_fallback_chain:
                tried_fallback_chain = True
                print(f"[WARN][STREAM] {orig_tid}({orig_model}) 스트림 실패 -> 스마트 폴백 체인 진입: {e}")
                for fb_tier in build_smart_fallback_chain(chosen_tier, AUTO_TIERS):
                    fb_tid = fb_tier["tier_id"]
                    direction = "escalated" if fb_tier.get("tier_index", 0) > orig_idx else "downgraded"
                    attempts.append((fb_tier, False, True, f"{direction}:{orig_tid}->{fb_tid}"))
            else:
                print(f"[WARN][STREAM] 폴백 후보 {cand_tier['tier_id']}({cand_tier['model']}) 스트림 실패: {e}")

    raise RuntimeError(f"모든 모델 티어 스트리밍 및 스마트 폴백 실패: {last_exc}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    await discover_and_build_tiers()
    await load_preference_dataset()
    yield


app = FastAPI(
    title="HeteroLLM Router v0.4.0 (Dynamic N-Tier RBF Kernel + SSE Streaming Engine)",
    lifespan=lifespan,
)


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: Optional[str] = "auto"
    messages: List[Message]
    max_tokens: Optional[int] = Field(default=None)
    stream: Optional[bool] = Field(default=False)
    stream_options: Optional[dict] = Field(default=None)
    token_mode: Literal["auto", "concise", "balanced", "detailed"] = Field(default="auto")
    bypass_cache: Optional[bool] = Field(default=False)


class FeedbackRequest(BaseModel):
    request_id: str
    satisfied: bool
    reason: Optional[str] = Field(default="")


@app.get("/metrics")
async def prometheus_metrics():
    """Prometheus가 2초마다 수집해 가는 표준 메트릭 전광판 엔드포인트"""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/v1/models/tiers")
async def get_auto_tiers():
    if not AUTO_TIERS:
        await discover_and_build_tiers()
    out = []
    for t in AUTO_TIERS:
        tid = t["tier_id"]
        tps = float(await redis_client.get(f"node_tps:{tid}") or t["initial_tps"])
        q_tok = int(float(await redis_client.get(f"queue_tokens:{tid}") or 0))
        out.append({**t, "measured_tps": round(tps, 2), "current_queued_tokens": q_tok})
    return {"total_tiers": len(out), "tiers": out}


@app.post("/v1/models/refresh")
async def refresh_tiers():
    global CONFIG
    with open("config.yaml", "r", encoding="utf-8") as f:
        CONFIG = yaml.safe_load(f)
    await redis_client.delete("routellm:d_pref_v2")
    await discover_and_build_tiers()
    await load_preference_dataset(force_reload=True)
    return {
        "status": "refreshed",
        "total_tiers": len(AUTO_TIERS),
        "tiers": AUTO_TIERS,
        "classifier": {
            "fitted": RIDGE_MODEL.is_fitted,
            "mode": RIDGE_MODEL.active_mode,
            "train_samples": RIDGE_MODEL.train_samples,
            "lambda": RIDGE_MODEL.ridge_lambda,
            "rbf_gamma": RIDGE_MODEL.rbf_gamma if RIDGE_MODEL.active_mode == "kernel_ridge" else None,
            "fit_time_ms": RIDGE_MODEL.fit_time_ms,
            "backend": RIDGE_MODEL.solver_backend,
        },
    }


@app.post("/v1/feedback")
async def submit_feedback(fb: FeedbackRequest):
    req_raw = await redis_client.get(f"req_log:{fb.request_id}")
    if not req_raw:
        raise HTTPException(status_code=404, detail="해당 request_id 기록을 찾을 수 없습니다.")

    req_info = json.loads(req_raw)
    prompt_text = req_info["prompt"]
    q_vec = req_info["q_vec"]
    used_tokens = req_info["completion_tokens"]
    prev_target = req_info["target_tokens"]
    routed_tier = req_info["routed_tier"]
    prev_p_win_s = req_info["p_win_strong"]
    cache_key = req_info["cache_key"]

    params = CONFIG["routellm_params"]
    reason_text = (fb.reason or "").strip().lower()

    METRIC_FEEDBACK.labels(satisfied="true" if fb.satisfied else "false").inc()

    # [동적 N-Tier 피드백 보정] 모델이 2개든 5개든 현재 티어 인덱스를 찾아 동적으로 유지/승격
    if not AUTO_TIERS:
        await discover_and_build_tiers()
    curr_idx = next((i for i, t in enumerate(AUTO_TIERS) if t["tier_id"] == routed_tier), 0)
    curr_tier_obj = AUTO_TIERS[curr_idx]

    if fb.satisfied:
        # 현재 티어 구역의 중앙값으로 라벨 안정화
        new_label_win_s = round((curr_tier_obj["tier_min_p_win"] + curr_tier_obj["tier_max_p_win"]) / 2.0, 2)
        new_ideal_tokens = max(params["min_tokens"], min(int(max(used_tokens, 64) * 1.15), params["max_tokens"]))
        action_msg = (
            f"[좋아요 -> D_pref 반영] '{routed_tier}' 모델 유지(win_s={new_label_win_s}) 및 "
            f"목표 토큰 정량화({prev_target} -> {new_ideal_tokens})"
        )
    else:
        await redis_client.delete(cache_key)
        is_too_long = any(k in reason_text for k in ["길어", "긴", "장황", "요약", "줄여", "long"])
        if is_too_long:
            new_ideal_tokens = max(int(prev_target * 0.55), params["min_tokens"])
            new_label_win_s = prev_p_win_s
            action_msg = f"[싫어요(길이 과다)] 캐시 삭제 + 목표 토큰 감량({prev_target} -> {new_ideal_tokens})"
        else:
            # 동적 N-Tier 승격: 현재 티어 인덱스 + 1 (최상위 티어면 상한 유지)
            next_idx = min(curr_idx + 1, len(AUTO_TIERS) - 1)
            next_tier_obj = AUTO_TIERS[next_idx]
            new_label_win_s = round((next_tier_obj["tier_min_p_win"] + next_tier_obj["tier_max_p_win"]) / 2.0, 2)
            new_ideal_tokens = min(int(prev_target * 1.40), params["max_tokens"])
            action_msg = (
                f"[싫어요 -> {next_tier_obj['tier_id']} 승격] 캐시 삭제 + 난이도 라벨 상향({prev_p_win_s} -> {new_label_win_s}) + "
                f"목표 토큰 +40% 증량({prev_target} -> {new_ideal_tokens})"
            )

    d_pref = await load_preference_dataset()
    updated = False
    for idx, item in enumerate(d_pref):
        if cosine_similarity(q_vec, item["vec"]) >= 0.92:
            item["label_win_s"] = new_label_win_s
            item["ideal_tokens"] = new_ideal_tokens
            await redis_client.lset("routellm:d_pref_v2", idx, json.dumps(item, ensure_ascii=False))
            updated = True
            break

    if not updated:
        new_record = {
            "q": prompt_text,
            "vec": q_vec,
            "label_win_s": new_label_win_s,
            "ideal_tokens": new_ideal_tokens,
        }
        await redis_client.rpush("routellm:d_pref_v2", json.dumps(new_record, ensure_ascii=False))
        d_pref.append(new_record)

    # 실시간 피드백 반영 즉시 분류기(RBF Kernel Ridge / Linear Ridge) 재학습
    _fit_ridge_from_config(d_pref)

    return {
        "status": "d_pref_updated",
        "request_id": fb.request_id,
        "previous_target_tokens": prev_target,
        "updated_target_tokens": new_ideal_tokens,
        "updated_win_strong_label": new_label_win_s,
        "ridge_retrained_ms": RIDGE_MODEL.fit_time_ms,
        "action_taken": action_msg,
    }


def _format_sse_chunk(
    chunk_id: str,
    created: int,
    model_name: str,
    delta: dict,
    finish_reason: Optional[str] = None,
    usage: Optional[dict] = None,
    router_meta: Optional[dict] = None,
) -> str:
    payload = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    }
    if usage is not None:
        payload["usage"] = usage
    if router_meta is not None:
        payload["router_meta"] = router_meta
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest):
    total_start = time.perf_counter()
    user_prompt = req.messages[-1].content.strip()
    params = CONFIG["routellm_params"]

    normalized = re.sub(r"\s+", " ", user_prompt.lower())
    prompt_hash = hashlib.sha256(normalized.encode()).hexdigest()
    cache_key = f"cache:{prompt_hash}:{req.token_mode}"

    cached_resp = None if req.bypass_cache else await redis_client.get(cache_key)
    if cached_resp:
        data = json.loads(cached_resp)
        elapsed_sec = max(time.perf_counter() - total_start, 0.0001)
        data["router_meta"]["cache_hit"] = True
        data["router_meta"]["total_latency_ms"] = round(elapsed_sec * 1000, 2)

        # 캐시 히트 시 Prometheus 메트릭 기록 (실제 비용 $0, 최상위 모델 비용 100% 절감!)
        cached_usage = data.get("usage", {})
        strong_cost_rate = AUTO_TIERS[-1]["cost_per_1m_tokens"] if AUTO_TIERS else 4.50
        saved_usd = estimate_usd_cost(
            strong_cost_rate,
            cached_usage.get("prompt_tokens", 0),
            cached_usage.get("completion_tokens", 0),
        )
        METRIC_CACHE_EVENTS.labels(result="hit").inc()
        METRIC_REQUESTS.labels(tier="cache", model="redis_cache", provider="redis", cache_hit="true").inc()
        METRIC_LATENCY.labels(tier="cache", model="redis_cache").observe(elapsed_sec)
        METRIC_BASELINE_COST_USD.inc(saved_usd)
        METRIC_COST_SAVED_USD.inc(saved_usd)

        if req.stream:
            data["router_meta"]["streamed"] = True
            data["router_meta"]["ttft_ms"] = round(elapsed_sec * 1000, 2)
            cached_text = (data.get("choices", [{}])[0].get("message", {}).get("content") or "")
            chunk_id = data.get("id", f"chatcmpl-{int(time.time())}")
            created_ts = int(time.time())
            cached_model = data.get("model", "redis_cache")

            async def _cached_sse_gen():
                yield _format_sse_chunk(chunk_id, created_ts, cached_model, {"role": "assistant"})
                step = 32
                for i in range(0, len(cached_text), step):
                    yield _format_sse_chunk(chunk_id, created_ts, cached_model, {"content": cached_text[i:i + step]})
                yield _format_sse_chunk(
                    chunk_id,
                    created_ts,
                    cached_model,
                    {},
                    finish_reason="stop",
                    usage=cached_usage,
                    router_meta=data["router_meta"],
                )
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                _cached_sse_gen(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                    "X-Router-Cache": "hit",
                    "X-Router-Model": cached_model,
                },
            )
        return data

    METRIC_CACHE_EVENTS.labels(result="miss").inc()

    # [Step 1] 쿼리 임베딩 벡터 추출 (OpenAI text-embedding-3-small + Redis 캐시)
    q_vec = await get_query_embedding(user_prompt)

    # [Step 2] 학습형 Ridge 분류기 (또는 SW Ranking)로 난이도 승률 P(win_s | q) 및 목표 토큰 수 L_hat(q) 산출
    d_pref = await load_preference_dataset()
    sw_res = predict_query_difficulty_and_tokens(q_vec, d_pref)
    p_win_s = sw_res["p_win_strong"]

    if req.max_tokens is not None and req.max_tokens > 0:
        target_tokens = req.max_tokens
        hard_limit_tokens = req.max_tokens
    else:
        multipliers = {"auto": 1.0, "concise": 0.7, "balanced": 1.0, "detailed": 1.5}
        target_tokens = int(sw_res["predicted_target_tokens"] * multipliers.get(req.token_mode, 1.0))
        target_tokens = max(params["min_tokens"], min(target_tokens, params["max_tokens"]))
        hard_limit_tokens = min(int(target_tokens * params["safety_buffer_ratio"]), params["max_tokens"])

    # [Step 3] Dynamic N-Tier 모델 풀 중 최적 모델 선정
    chosen_tier, all_evals = await select_optimal_model_routellm_latency(sw_res, target_tokens)
    tier_id = chosen_tier["tier_id"]

    # [Step 4] 할루시네이션을 유발하던 시스템 프롬프트 주입 없이 깔끔하게 원본 메시지 그대로 전달!
    outbound_messages = [m.model_dump() for m in req.messages]

    orig_tier_id = chosen_tier["tier_id"]
    orig_model_name = chosen_tier["model"]

    # =========================================================================
    # [v0.4.0] OpenAI 호환 실시간 SSE 스트리밍 경로 (stream=True)
    # =========================================================================
    if req.stream:
        chunk_id = f"chatcmpl-{int(time.time())}-{uuid.uuid4().hex[:6]}"
        created_ts = int(time.time())
        request_id = f"req-{uuid.uuid4().hex[:10]}"

        async def _live_sse_generator():
            active_tier = chosen_tier
            fallback_used = False
            fallback_detail = "none"
            prompt_tokens = 0
            completion_tokens = 0
            reasoning_tokens = 0
            applied_effort = "local"
            assembled_parts: List[str] = []
            ttft_ms: Optional[float] = None
            role_sent = False

            new_q_val = await redis_client.incrbyfloat(f"queue_tokens:{orig_tier_id}", float(target_tokens))
            METRIC_QUEUE_TOKENS.labels(tier=orig_tier_id, model=orig_model_name).set(max(float(new_q_val), 0.0))
            infer_start = time.perf_counter()

            try:
                async for ev in stream_with_smart_fallback(
                    chosen_tier, outbound_messages, hard_limit_tokens, p_win_s=p_win_s
                ):
                    ev_type = ev["type"]
                    if ev_type == "tier_active":
                        active_tier = ev["tier_info"]
                        fallback_used = bool(ev["fallback_used"])
                        fallback_detail = str(ev["fallback_detail"])
                        if not role_sent:
                            yield _format_sse_chunk(chunk_id, created_ts, active_tier["model"], {"role": "assistant"})
                            role_sent = True
                    elif ev_type == "token":
                        tok_text = ev["content"]
                        if ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - total_start) * 1000, 2)
                        assembled_parts.append(tok_text)
                        yield _format_sse_chunk(chunk_id, created_ts, active_tier["model"], {"content": tok_text})
                    elif ev_type == "done":
                        prompt_tokens = int(ev.get("prompt_tokens", 0) or 0)
                        completion_tokens = int(ev.get("completion_tokens", 0) or 0)
                        reasoning_tokens = int(ev.get("reasoning_tokens", 0) or 0)
                        applied_effort = str(ev.get("effort", "local"))
            except Exception as stream_err:
                err_payload = {"error": {"message": str(stream_err), "type": "router_stream_error"}}
                yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
                return
            finally:
                rem_q = await redis_client.incrbyfloat(f"queue_tokens:{orig_tier_id}", -float(target_tokens))
                if float(rem_q or 0) < 0:
                    await redis_client.set(f"queue_tokens:{orig_tier_id}", 0)
                    rem_q = 0.0
                METRIC_QUEUE_TOKENS.labels(tier=orig_tier_id, model=orig_model_name).set(max(float(rem_q), 0.0))

            full_content = "".join(assembled_parts).strip()
            infer_sec = max(time.perf_counter() - infer_start, 0.01)
            infer_ms = round(infer_sec * 1000, 2)
            total_elapsed_sec = max(time.perf_counter() - total_start, 0.001)

            actual_tier_id = active_tier["tier_id"]
            actual_model_name = active_tier["model"]
            visible_completion_tokens = max(completion_tokens - reasoning_tokens, 0)

            if completion_tokens > 5 and not fallback_used:
                instant_tps = completion_tokens / infer_sec
                old_tps = float(await redis_client.get(f"node_tps:{actual_tier_id}") or active_tier["initial_tps"])
                updated_tps = round(0.7 * old_tps + 0.3 * instant_tps, 2)
                await redis_client.set(f"node_tps:{actual_tier_id}", updated_tps)
            else:
                updated_tps = float(await redis_client.get(f"node_tps:{actual_tier_id}") or active_tier["initial_tps"])

            strong_cost_rate = AUTO_TIERS[-1]["cost_per_1m_tokens"] if AUTO_TIERS else 4.50
            actual_cost_usd = estimate_usd_cost(active_tier["cost_per_1m_tokens"], prompt_tokens, completion_tokens)
            baseline_cost_usd = estimate_usd_cost(strong_cost_rate, prompt_tokens, completion_tokens)
            saved_cost_usd = max(baseline_cost_usd - actual_cost_usd, 0.0)

            METRIC_REQUESTS.labels(
                tier=actual_tier_id,
                model=actual_model_name,
                provider=active_tier["provider"],
                cache_hit="false",
            ).inc()
            METRIC_LATENCY.labels(tier=actual_tier_id, model=actual_model_name).observe(total_elapsed_sec)
            METRIC_TOKENS.labels(tier=actual_tier_id, model=actual_model_name, token_type="prompt").inc(prompt_tokens)
            METRIC_TOKENS.labels(
                tier=actual_tier_id, model=actual_model_name, token_type="visible_completion"
            ).inc(visible_completion_tokens)
            METRIC_TOKENS.labels(tier=actual_tier_id, model=actual_model_name, token_type="reasoning").inc(reasoning_tokens)
            METRIC_COST_USD.labels(tier=actual_tier_id, model=actual_model_name).inc(actual_cost_usd)
            METRIC_BASELINE_COST_USD.inc(baseline_cost_usd)
            METRIC_COST_SAVED_USD.inc(saved_cost_usd)
            METRIC_NODE_TPS.labels(tier=actual_tier_id, model=actual_model_name).set(updated_tps)

            usage_obj = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }
            router_meta_obj = {
                "request_id": request_id,
                "cache_hit": False,
                "streamed": True,
                "ttft_ms": ttft_ms if ttft_ms is not None else round(total_elapsed_sec * 1000, 2),
                "scoring_method": sw_res.get("scoring_method", "rbf_kernel_ridge"),
                "routellm_p_win_strong": p_win_s,
                "nearest_d_pref_similarity": sw_res["max_similarity"],
                "nearest_d_pref_query": sw_res["nearest_reference_query"],
                "routing_calc_overhead_ms": sw_res["calc_overhead_ms"],
                "routed_tier": active_tier["tier_id"],
                "routed_provider": active_tier["provider"],
                "routed_node_name": active_tier["node_name"],
                "routed_model": active_tier["model"],
                "node_measured_tps": updated_tps,
                "quantified_target_tokens": target_tokens,
                "applied_hard_limit_tokens": hard_limit_tokens,
                "actual_completion_tokens": completion_tokens,
                "actual_visible_tokens": visible_completion_tokens,
                "actual_reasoning_tokens": reasoning_tokens,
                "applied_reasoning_effort": applied_effort,
                "estimated_cost_usd": round(actual_cost_usd, 6),
                "baseline_strong_cost_usd": round(baseline_cost_usd, 6),
                "cost_saved_usd": round(saved_cost_usd, 6),
                "fallback_triggered": fallback_used,
                "fallback_detail": fallback_detail,
                "candidate_evaluations": [
                    {
                        "tier_id": ev["tier_id"],
                        "provider": ev["provider"],
                        "model": ev["model"],
                        "tier_zone": ev["tier_zone"],
                        "zone_bonus": ev["zone_bonus"],
                        "qualified": ev["qualified"],
                        "p_win_m": ev["p_win_m"],
                        "est_latency_sec": ev["est_latency_sec"],
                        "utility_score": ev["utility_score"],
                    }
                    for ev in all_evals
                ],
                "inference_latency_ms": infer_ms,
                "total_latency_ms": round(total_elapsed_sec * 1000, 2),
            }

            if full_content:
                cached_obj = {
                    "id": chunk_id,
                    "object": "chat.completion",
                    "model": actual_model_name,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": full_content},
                        "finish_reason": "stop",
                    }],
                    "usage": usage_obj,
                    "router_meta": router_meta_obj,
                }
                await redis_client.setex(
                    cache_key, CONFIG["router"]["cache_ttl_seconds"], json.dumps(cached_obj, ensure_ascii=False)
                )

            req_log = {
                "prompt": user_prompt,
                "q_vec": q_vec,
                "completion_tokens": completion_tokens,
                "target_tokens": target_tokens,
                "routed_tier": actual_tier_id,
                "p_win_strong": p_win_s,
                "cache_key": cache_key,
            }
            await redis_client.setex(f"req_log:{request_id}", 86400, json.dumps(req_log, ensure_ascii=False))

            yield _format_sse_chunk(
                chunk_id,
                created_ts,
                actual_model_name,
                {},
                finish_reason="stop",
                usage=usage_obj,
                router_meta=router_meta_obj,
            )
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            _live_sse_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Router-Tier": orig_tier_id,
                "X-Router-Model": orig_model_name,
                "X-Router-P-Win": str(p_win_s),
            },
        )
    new_q_val = await redis_client.incrbyfloat(f"queue_tokens:{orig_tier_id}", float(target_tokens))
    METRIC_QUEUE_TOKENS.labels(tier=orig_tier_id, model=orig_model_name).set(max(float(new_q_val), 0.0))
    fallback_used = False
    fallback_detail = "none"
    reasoning_tokens = 0
    applied_effort = "local"
    try:
        infer_start = time.perf_counter()
        (
            chosen_tier,
            content,
            prompt_tokens,
            completion_tokens,
            reasoning_tokens,
            applied_effort,
            fallback_used,
            fallback_detail,
        ) = await invoke_with_smart_fallback(
            chosen_tier, outbound_messages, hard_limit_tokens, p_win_s=p_win_s
        )
        infer_sec = max(time.perf_counter() - infer_start, 0.01)
        infer_ms = round(infer_sec * 1000, 2)
    finally:
        rem_q = await redis_client.incrbyfloat(f"queue_tokens:{orig_tier_id}", -float(target_tokens))
        if float(rem_q or 0) < 0:
            await redis_client.set(f"queue_tokens:{orig_tier_id}", 0)
            rem_q = 0.0
        METRIC_QUEUE_TOKENS.labels(tier=orig_tier_id, model=orig_model_name).set(max(float(rem_q), 0.0))

    if completion_tokens > 5 and not fallback_used:
        instant_tps = completion_tokens / infer_sec
        old_tps = float(await redis_client.get(f"node_tps:{tier_id}") or chosen_tier["initial_tps"])
        updated_tps = round(0.7 * old_tps + 0.3 * instant_tps, 2)
        await redis_client.set(f"node_tps:{tier_id}", updated_tps)
    else:
        updated_tps = float(await redis_client.get(f"node_tps:{tier_id}") or chosen_tier["initial_tps"])

    # [Prometheus 실시간 메트릭 업데이트]
    total_elapsed_sec = max(time.perf_counter() - total_start, 0.001)
    actual_tier_id = chosen_tier["tier_id"]
    actual_model_name = chosen_tier["model"]
    visible_completion_tokens = max(completion_tokens - reasoning_tokens, 0)

    strong_cost_rate = AUTO_TIERS[-1]["cost_per_1m_tokens"] if AUTO_TIERS else 4.50
    actual_cost_usd = estimate_usd_cost(chosen_tier["cost_per_1m_tokens"], prompt_tokens, completion_tokens)
    baseline_cost_usd = estimate_usd_cost(strong_cost_rate, prompt_tokens, completion_tokens)
    saved_cost_usd = max(baseline_cost_usd - actual_cost_usd, 0.0)

    METRIC_REQUESTS.labels(
        tier=actual_tier_id,
        model=actual_model_name,
        provider=chosen_tier["provider"],
        cache_hit="false",
    ).inc()
    METRIC_LATENCY.labels(tier=actual_tier_id, model=actual_model_name).observe(total_elapsed_sec)
    METRIC_TOKENS.labels(tier=actual_tier_id, model=actual_model_name, token_type="prompt").inc(prompt_tokens)
    METRIC_TOKENS.labels(tier=actual_tier_id, model=actual_model_name, token_type="visible_completion").inc(visible_completion_tokens)
    METRIC_TOKENS.labels(tier=actual_tier_id, model=actual_model_name, token_type="reasoning").inc(reasoning_tokens)
    METRIC_COST_USD.labels(tier=actual_tier_id, model=actual_model_name).inc(actual_cost_usd)
    METRIC_BASELINE_COST_USD.inc(baseline_cost_usd)
    METRIC_COST_SAVED_USD.inc(saved_cost_usd)
    METRIC_NODE_TPS.labels(tier=actual_tier_id, model=actual_model_name).set(updated_tps)

    request_id = f"req-{uuid.uuid4().hex[:10]}"
    result = {
        "id": f"chatcmpl-{int(time.time())}",
        "object": "chat.completion",
        "model": chosen_tier["model"],
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "router_meta": {
            "request_id": request_id,
            "cache_hit": False,
            "scoring_method": sw_res.get("scoring_method", "ridge_closed_form"),
            "routellm_p_win_strong": p_win_s,
            "nearest_d_pref_similarity": sw_res["max_similarity"],
            "nearest_d_pref_query": sw_res["nearest_reference_query"],
            "routing_calc_overhead_ms": sw_res["calc_overhead_ms"],
            "routed_tier": chosen_tier["tier_id"],
            "routed_provider": chosen_tier["provider"],
            "routed_node_name": chosen_tier["node_name"],
            "routed_model": chosen_tier["model"],
            "node_measured_tps": updated_tps,
            "quantified_target_tokens": target_tokens,
            "applied_hard_limit_tokens": hard_limit_tokens,
            "actual_completion_tokens": completion_tokens,
            "actual_visible_tokens": visible_completion_tokens,
            "actual_reasoning_tokens": reasoning_tokens,
            "applied_reasoning_effort": applied_effort,
            "estimated_cost_usd": round(actual_cost_usd, 6),
            "baseline_strong_cost_usd": round(baseline_cost_usd, 6),
            "cost_saved_usd": round(saved_cost_usd, 6),
            "fallback_triggered": fallback_used,
            "fallback_detail": fallback_detail,
            "candidate_evaluations": [
                {
                    "tier_id": ev["tier_id"],
                    "provider": ev["provider"],
                    "model": ev["model"],
                    "tier_zone": ev["tier_zone"],
                    "zone_bonus": ev["zone_bonus"],
                    "qualified": ev["qualified"],
                    "p_win_m": ev["p_win_m"],
                    "est_latency_sec": ev["est_latency_sec"],
                    "utility_score": ev["utility_score"],
                }
                for ev in all_evals
            ],
            "inference_latency_ms": infer_ms,
            "total_latency_ms": round((time.perf_counter() - total_start) * 1000, 2),
        },
    }

    # 빈 답변("")은 절대 캐시에 저장하지 않음!
    if content.strip():
        await redis_client.setex(cache_key, CONFIG["router"]["cache_ttl_seconds"], json.dumps(result, ensure_ascii=False))
    req_log = {
        "prompt": user_prompt,
        "q_vec": q_vec,
        "completion_tokens": completion_tokens,
        "target_tokens": target_tokens,
        "routed_tier": chosen_tier["tier_id"],
        "p_win_strong": p_win_s,
        "cache_key": cache_key,
    }
    await redis_client.setex(f"req_log:{request_id}", 86400, json.dumps(req_log, ensure_ascii=False))
    return result


@app.get("/ui", response_class=HTMLResponse)
async def feedback_banner_demo_ui():
    return r"""
<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <title>HeteroLLM Dynamic N-Tier Router UI</title>
  <style>
    body { font-family: 'Pretendard', sans-serif; max-width: 900px; margin: 30px auto; background: #0f172a; color: #f8fafc; padding: 0 20px; }
    .card { background: #1e293b; border-radius: 12px; padding: 20px; margin-bottom: 18px; border: 1px solid #334155; }
    input, textarea, button { font-size: 15px; border-radius: 8px; border: 1px solid #475569; padding: 10px 14px; }
    textarea { width: 100%; box-sizing: border-box; background: #0f172a; color: #fff; height: 70px; margin-bottom: 10px; }
    .btn-primary { background: #6366f1; color: white; border: none; cursor: pointer; font-weight: bold; }
    .banner { display: none; background: #0f172a; border: 1px solid #6366f1; border-radius: 10px; padding: 14px; margin-top: 15px; }
    .btn-like { background: #10b981; color: #fff; border: none; cursor: pointer; margin-right: 8px; font-weight: bold; }
    .btn-dislike { background: #ef4444; color: #fff; border: none; cursor: pointer; font-weight: bold; }
    .meta-tag { display: inline-block; background: #334155; padding: 4px 10px; border-radius: 6px; font-size: 13px; margin: 3px; }
    .status-box { margin-top: 10px; color: #38bdf8; font-weight: bold; font-size: 14px; }
    table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px; }
    th, td { border: 1px solid #334155; padding: 6px 10px; text-align: center; }
    th { background: #0f172a; }
  </style>
</head>
<body>
  <h2>HeteroLLM Dynamic N-Tier Router Engine (v0.4.0)</h2>
  <div class="card">
    <textarea id="prompt" placeholder="질문을 입력하세요">클라우드 컴퓨팅과 온프레미스 서버의 차이점을 설명해줘</textarea>
    <div style="display:flex; align-items:center; gap:14px; flex-wrap:wrap;">
      <button class="btn-primary" onclick="sendChat()">질문 보내기 (Dynamic N-Tier 자동 라우팅)</button>
      <label style="cursor:pointer; font-size:14px;"><input type="checkbox" id="streamToggle" checked /> 실시간 스트리밍 (SSE)</label>
      <label style="cursor:pointer; font-size:14px;"><input type="checkbox" id="bypassCacheToggle" /> 캐시 무시 (실호출 테스트)</label>
    </div>
  </div>

  <div class="card" id="resultCard" style="display:none;">
    <div id="metaBadges"></div>
    <div id="evalTable"></div>
    <hr style="border-color:#334155; margin: 12px 0;"/>
    <div id="answerText" style="white-space: pre-wrap; line-height: 1.6;"></div>

    <div class="banner" id="feedbackBanner">
      <div style="margin-bottom: 10px; font-weight: bold;">이 답변이 만족스러우셨나요? (클릭 시 RouteLLM D_pref에 승패 라벨과 목표 토큰 수가 실시간 반영됩니다)</div>
      <input type="text" id="reasonInput" placeholder="(선택사항) 이유 입력 — 비워두고 버튼만 눌러도 즉시 학습됩니다!" style="width: 58%; background:#1e293b; color:#fff; margin-right:8px;" />
      <button class="btn-like" onclick="sendFeedback(true)">좋아요 (현재 티어/토큰 승인)</button>
      <button class="btn-dislike" onclick="sendFeedback(false)">싫어요 (상위 티어 승격 & 토큰 증량)</button>
      <div class="status-box" id="feedbackStatus"></div>
    </div>
  </div>

  <script>
    let currentReqId = "";

    function renderRouterMeta(m) {
      if (!m) return;
      currentReqId = m.request_id || "";
      const ttftTag = m.ttft_ms !== undefined ? `<span class="meta-tag">첫 토큰(TTFT): <b>${m.ttft_ms}ms</b></span>` : "";
      const cacheTag = m.cache_hit ? `<span class="meta-tag" style="background:#065f46;"><b>Redis 캐시 히트</b></span>` : "";
      document.getElementById("metaBadges").innerHTML = `
        ${cacheTag}
        <span class="meta-tag">분류기: <b>${m.scoring_method || 'rbf_kernel_ridge'}</b></span>
        <span class="meta-tag">P(win_strong | q): <b>${m.routellm_p_win_strong}</b></span>
        <span class="meta-tag">선택 티어: <b>${m.routed_tier} [${m.routed_provider}] ${m.routed_model}</b></span>
        ${ttftTag}
        <span class="meta-tag">추론 강도(Effort): <b>${m.applied_reasoning_effort}</b> (내부사고 ${m.actual_reasoning_tokens} tok)</span>
        <span class="meta-tag">실측 속도(TPS): <b>${m.node_measured_tps} tok/s</b></span>
        <span class="meta-tag">목표 토큰: <b>${m.quantified_target_tokens}</b> (실제 ${m.actual_completion_tokens})</span>
        <span class="meta-tag">가장 유사한 D_pref: <b>${m.nearest_d_pref_similarity}</b></span>
      `;
      if (m.candidate_evaluations) {
        let rows = m.candidate_evaluations.map(ev =>
          `<tr><td>${ev.tier_id}</td><td>${ev.provider}</td><td>${ev.model}</td><td>${ev.tier_zone}</td><td>${ev.qualified ? '통과' : '자격미달(제외)'}</td><td>${ev.p_win_m}</td><td>${ev.est_latency_sec}초</td><td><b>${ev.utility_score}</b></td></tr>`
        ).join("");
        document.getElementById("evalTable").innerHTML = `
          <table>
            <thead><tr><th>티어</th><th>제공자</th><th>모델명</th><th>담당 구역(Zone)</th><th>자격 심사</th><th>품질 승률</th><th>예상 시간</th><th>최종 점수 U(m,q)</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        `;
      }
    }

    async function sendChat() {
      const prompt = document.getElementById("prompt").value;
      const useStream = document.getElementById("streamToggle").checked;
      const bypassCache = document.getElementById("bypassCacheToggle").checked;

      document.getElementById("resultCard").style.display = "block";
      document.getElementById("metaBadges").innerHTML = `<span class="meta-tag">라우팅 계산 및 모델 연결 중...</span>`;
      document.getElementById("evalTable").innerHTML = "";
      document.getElementById("answerText").innerText = useStream ? "" : "Dynamic N-Tier RBF Kernel 계산 및 추론 중...";
      document.getElementById("feedbackBanner").style.display = "none";
      document.getElementById("feedbackStatus").innerText = "";

      const res = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          model: "auto",
          stream: useStream,
          bypass_cache: bypassCache,
          messages: [{role: "user", content: prompt}]
        })
      });

      if (!useStream) {
        const data = await res.json();
        renderRouterMeta(data.router_meta);
        document.getElementById("answerText").innerText = data.choices[0].message.content;
        document.getElementById("feedbackBanner").style.display = "block";
        return;
      }

      // SSE 실시간 스트리밍 수신 및 타자기 렌더링
      const preTier = res.headers.get("X-Router-Tier");
      const preModel = res.headers.get("X-Router-Model");
      const prePwin = res.headers.get("X-Router-P-Win");
      if (preTier) {
        document.getElementById("metaBadges").innerHTML = `
          <span class="meta-tag">스트리밍 수신 중...</span>
          <span class="meta-tag">배정 티어: <b>${preTier} (${preModel})</b></span>
          <span class="meta-tag">P(win_strong | q): <b>${prePwin}</b></span>
        `;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let answerEl = document.getElementById("answerText");

      while (true) {
        const {done, value} = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, {stream: true});
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed.startsWith("data:")) continue;
          const raw = trimmed.slice(5).trim();
          if (!raw || raw === "[DONE]") continue;
          try {
            const chunk = JSON.parse(raw);
            if (chunk.error) {
              answerEl.innerText += `\n[ERROR] ${chunk.error.message}`;
              continue;
            }
            const delta = chunk.choices && chunk.choices[0] && chunk.choices[0].delta;
            if (delta && delta.content) {
              answerEl.innerText += delta.content;
            }
            if (chunk.router_meta) {
              renderRouterMeta(chunk.router_meta);
            }
          } catch (e) {}
        }
      }
      document.getElementById("feedbackBanner").style.display = "block";
    }

    async function sendFeedback(satisfied) {
      const reason = document.getElementById("reasonInput").value;
      const res = await fetch("/v1/feedback", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({request_id: currentReqId, satisfied: satisfied, reason: reason})
      });
      const data = await res.json();
      document.getElementById("feedbackStatus").innerText = data.action_taken + " -> 이제 다시 [질문 보내기]를 눌러 변화를 확인하세요!";
    }
  </script>
</body>
</html>
"""
