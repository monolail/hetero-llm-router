import hashlib
import json
import math
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from typing import List, Literal, Optional

import httpx
import redis.asyncio as redis
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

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
# 2. RouteLLM 공식 (Eq. 9~12) + Top-K 이웃 기반 승률 및 목표 토큰 수 산출
# =====================================================================
async def load_preference_dataset() -> List[dict]:
    """
    build_dataset.py로 생성된 증강 데이터셋(d_pref_train.json)이 있으면 이를 우선 로드하고,
    아직 생성 전이라면 기본 INITIAL_PREFERENCE_SEED(15개)로 초기화합니다.
    """
    raw_list = await redis_client.lrange("routellm:d_pref_v2", 0, -1)

    # d_pref_train.json 파일이 존재하는데 Redis에 아직 옛날 소량 시드(<=20개)만 들어있다면 자동 교체 로드!
    if os.path.exists("data/d_pref_train.json"):
        with open("data/d_pref_train.json", "r", encoding="utf-8") as f:
            file_records = json.load(f)
        if not raw_list or len(raw_list) < len(file_records):
            await redis_client.delete("routellm:d_pref_v2")
            pipe = redis_client.pipeline()
            for rec in file_records:
                pipe.rpush("routellm:d_pref_v2", json.dumps(rec, ensure_ascii=False))
            await pipe.execute()
            print(f"=== [D_pref 로드 완료] d_pref_train.json에서 총 {len(file_records)}개 증강 데이터 적재 ===")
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

    return [json.loads(r) for r in raw_list]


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
        "calc_overhead_ms": calc_ms,
    }


def routellm_matrix_factorization_win_prob(model_capability: float, sw_p_win_s: float) -> float:
    margin = (model_capability - sw_p_win_s) * 6.0
    return round(1.0 / (1.0 + math.exp(-margin)), 4)


# =====================================================================
# 3. 3단 모델 풀(라즈베리파이 1개 + OpenAI 2개) 자동 검증 및 티어 구축
# =====================================================================
async def discover_and_build_tiers():
    """
    config.yaml의 모델 목록을 읽고, OpenAI API의 경우 현재 계정에서 활성화된(서비스 종료되지 않은)
    모델 ID를 확인하여 3단 티어(Tier 1: RPi 0.5B -> Tier 2: OpenAI 경량 -> Tier 3: OpenAI 고성능)를 구축합니다.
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

        # OpenAI 모델인 경우 fallback_models 리스트 중 현재 계정에 살아있는 최신 모델을 자동 선택!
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
            "tier_min_p_win": float(m_cfg["tier_min_p_win"]),
            "tier_max_p_win": float(m_cfg["tier_max_p_win"]),
        })

    discovered.sort(key=lambda x: (x["parameter_size_b"], x["cost_per_1m_tokens"]))
    min_log = math.log1p(discovered[0]["parameter_size_b"]) if discovered else 0.0
    max_log = math.log1p(discovered[-1]["parameter_size_b"]) if discovered else 1.0
    span = max(max_log - min_log, 1e-5)

    for idx, item in enumerate(discovered):
        item["tier_id"] = f"tier_{idx + 1}"
        norm_p = (math.log1p(item["parameter_size_b"]) - min_log) / span
        item["capability_score"] = round(0.25 + norm_p * 0.70, 4)
        tps_key = f"node_tps:{item['tier_id']}"
        if not await redis_client.exists(tps_key):
            await redis_client.set(tps_key, item["initial_tps"])
        curr_tps = float(await redis_client.get(tps_key) or item["initial_tps"])
        METRIC_NODE_TPS.labels(tier=item["tier_id"], model=item["model"]).set(curr_tps)
        METRIC_QUEUE_TOKENS.labels(tier=item["tier_id"], model=item["model"]).set(0.0)

    AUTO_TIERS = discovered
    print(f"=== [3-Tier 모델 풀 구축 완료] 총 {len(AUTO_TIERS)}개 모델 활성화 ===")
    for t in AUTO_TIERS:
        print(f" -> {t['tier_id']} [{t['provider']}] {t['model']} "
              f"(Zone: {t['tier_min_p_win']:.2f}~{t['tier_max_p_win']:.2f}, Cost: ${t['cost_per_1m_tokens']}/1M)")


async def select_optimal_model_routellm_latency(
    sw_result: dict,
    target_tokens: int,
) -> tuple[dict, List[dict]]:
    if not AUTO_TIERS:
        await discover_and_build_tiers()

    params = CONFIG["routellm_params"]
    lambda_lat = float(params["lambda_latency"])
    lambda_cost = float(params["lambda_cost"])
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
            utility_score = round(-100.0 + p_win_m - (lambda_lat * est_latency_sec), 4)
        else:
            zone_match_bonus = 1.0 if (tier_min <= p_win_s <= tier_max) else 0.2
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
    tier_id = tier_info.get("tier_id", "tier_1")

    async with httpx.AsyncClient(timeout=90.0) as client:
        if provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY", "").strip()
            if not api_key or api_key.startswith("sk-여기에"):
                raise RuntimeError("OPENAI_API_KEY가 .env 파일에 설정되지 않았습니다.")

            is_reasoning_model = model_name.startswith(("gpt-6", "gpt-5", "o1", "o3", "o4"))

            # [핵심 최적화] 난이도(tier)에 따라 내부 사고 강도(reasoning_effort)와 여유 버퍼를 동적 배정!
            # - 추론 모델은 보이지 않는 reasoning_tokens가 max_completion_tokens를 먼저 소모하므로
            #   충분한 여유(headroom)를 주지 않으면 텍스트를 1글자도 못 찍고 빈 문자열("")을 반환함!
            if is_reasoning_model:
                if tier_id == "tier_2" and p_win_s < 0.65:
                    effort = "low"
                    effective_cap = max(max_tokens * 2, 1024)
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
                data = await _call_openai(retry_cap, "low" if tier_id == "tier_2" else "medium")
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


@asynccontextmanager
async def lifespan(app: FastAPI):
    await discover_and_build_tiers()
    await load_preference_dataset()
    yield


app = FastAPI(
    title="HeteroLLM Router v0.5 (1 RPi Local + 2 OpenAI Cloud Multi-Tier Engine)",
    lifespan=lifespan,
)


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: Optional[str] = "auto"
    messages: List[Message]
    max_tokens: Optional[int] = Field(default=None)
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
    await redis_client.delete("routellm:d_pref_v2")
    await discover_and_build_tiers()
    await load_preference_dataset()
    return {"status": "refreshed", "total_tiers": len(AUTO_TIERS), "tiers": AUTO_TIERS}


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

    if fb.satisfied:
        tier_default_labels = {"tier_1": 0.12, "tier_2": 0.48, "tier_3": 0.90}
        new_label_win_s = tier_default_labels.get(routed_tier, prev_p_win_s)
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
            # 현재 티어보다 한 단계 높은 티어의 난이도 점수로 즉시 승격! (Tier 1 -> Tier 2 -> Tier 3)
            escalate_map = {"tier_1": 0.50, "tier_2": 0.92, "tier_3": 0.98}
            new_label_win_s = escalate_map.get(routed_tier, 0.92)
            new_ideal_tokens = min(int(prev_target * 1.40), params["max_tokens"])
            action_msg = (
                f"[싫어요 -> 상위 티어 승격] 캐시 삭제 + 난이도 라벨 상향({prev_p_win_s} -> {new_label_win_s}) + "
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

    return {
        "status": "d_pref_updated",
        "request_id": fb.request_id,
        "previous_target_tokens": prev_target,
        "updated_target_tokens": new_ideal_tokens,
        "updated_win_strong_label": new_label_win_s,
        "action_taken": action_msg,
    }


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
        return data

    METRIC_CACHE_EVENTS.labels(result="miss").inc()

    # [Step 1] 쿼리 임베딩 벡터 추출 (OpenAI text-embedding-3-small + Redis 캐시)
    q_vec = await get_query_embedding(user_prompt)

    # [Step 2] RouteLLM 식 (9)~(10)으로 승률 P(win_s | q) 및 목표 토큰 수 L_hat(q) 산출
    d_pref = await load_preference_dataset()
    sw_res = routellm_sw_ranking_and_token_predict(q_vec, d_pref)
    p_win_s = sw_res["p_win_strong"]

    if req.max_tokens is not None and req.max_tokens > 0:
        target_tokens = req.max_tokens
        hard_limit_tokens = req.max_tokens
    else:
        multipliers = {"auto": 1.0, "concise": 0.7, "balanced": 1.0, "detailed": 1.5}
        target_tokens = int(sw_res["predicted_target_tokens"] * multipliers.get(req.token_mode, 1.0))
        target_tokens = max(params["min_tokens"], min(target_tokens, params["max_tokens"]))
        hard_limit_tokens = min(int(target_tokens * params["safety_buffer_ratio"]), params["max_tokens"])

    # [Step 3] 3단 티어(라즈베리파이 1개 + OpenAI 2개) 중 최적 모델 선정
    chosen_tier, all_evals = await select_optimal_model_routellm_latency(sw_res, target_tokens)
    tier_id = chosen_tier["tier_id"]

    # [Step 4] 할루시네이션을 유발하던 시스템 프롬프트 주입 없이 깔끔하게 원본 메시지 그대로 전달!
    outbound_messages = [m.model_dump() for m in req.messages]

    new_q_val = await redis_client.incrbyfloat(f"queue_tokens:{tier_id}", float(target_tokens))
    METRIC_QUEUE_TOKENS.labels(tier=tier_id, model=chosen_tier["model"]).set(max(float(new_q_val), 0.0))
    fallback_used = False
    reasoning_tokens = 0
    applied_effort = "local"
    try:
        infer_start = time.perf_counter()
        try:
            content, prompt_tokens, completion_tokens, reasoning_tokens, applied_effort = await invoke_model_backend(
                chosen_tier, outbound_messages, hard_limit_tokens, p_win_s=p_win_s
            )
        except Exception as e:
            print(f"[WARN] {chosen_tier['model']} 호출 실패 -> Tier 1 로컬 폴백 실행: {e}")
            fallback_used = True
            chosen_tier = AUTO_TIERS[0]
            content, prompt_tokens, completion_tokens, reasoning_tokens, applied_effort = await invoke_model_backend(
                chosen_tier, outbound_messages, hard_limit_tokens, p_win_s=p_win_s
            )
        infer_sec = max(time.perf_counter() - infer_start, 0.01)
        infer_ms = round(infer_sec * 1000, 2)
    finally:
        rem_q = await redis_client.incrbyfloat(f"queue_tokens:{tier_id}", -float(target_tokens))
        if float(rem_q or 0) < 0:
            await redis_client.set(f"queue_tokens:{tier_id}", 0)
            rem_q = 0.0
        METRIC_QUEUE_TOKENS.labels(tier=tier_id, model=chosen_tier["model"]).set(max(float(rem_q), 0.0))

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
            "candidate_evaluations": [
                {
                    "tier_id": ev["tier_id"],
                    "provider": ev["provider"],
                    "model": ev["model"],
                    "tier_zone": ev["tier_zone"],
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
    return """
<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <title>3-Tier RouteLLM (1 RPi + 2 OpenAI) UI</title>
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
  <h2>3-Tier RouteLLM Engine (RPi 0.5B + OpenAI Medium + OpenAI Strong)</h2>
  <div class="card">
    <textarea id="prompt" placeholder="질문을 입력하세요">클라우드 컴퓨팅과 온프레미스 서버의 차이점을 설명해줘</textarea>
    <button class="btn-primary" onclick="sendChat()">질문 보내기 (3-Tier 자동 라우팅)</button>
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
    async function sendChat() {
      const prompt = document.getElementById("prompt").value;
      document.getElementById("resultCard").style.display = "block";
      document.getElementById("answerText").innerText = "RouteLLM 3-Tier 수식 계산 및 추론 중...";
      document.getElementById("feedbackBanner").style.display = "none";
      document.getElementById("feedbackStatus").innerText = "";

      const res = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({model: "auto", messages: [{role: "user", content: prompt}]})
      });
      const data = await res.json();
      const m = data.router_meta;
      currentReqId = m.request_id;

      document.getElementById("metaBadges").innerHTML = `
        <span class="meta-tag">P(win_strong | q): <b>${m.routellm_p_win_strong}</b></span>
        <span class="meta-tag">선택 티어: <b>${m.routed_tier} [${m.routed_provider}] ${m.routed_model}</b></span>
        <span class="meta-tag">추론 강도(Effort): <b>${m.applied_reasoning_effort}</b> (내부사고 ${m.actual_reasoning_tokens} tok)</span>
        <span class="meta-tag">실측 속도(TPS): <b>${m.node_measured_tps} tok/s</b></span>
        <span class="meta-tag">목표 토큰: <b>${m.quantified_target_tokens}</b> (실제 ${m.actual_completion_tokens})</span>
        <span class="meta-tag">가장 유사한 D_pref: <b>${m.nearest_d_pref_similarity}</b></span>
      `;

      let rows = m.candidate_evaluations.map(ev =>
        `<tr><td>${ev.tier_id}</td><td>${ev.provider}</td><td>${ev.model}</td><td>${ev.tier_zone}</td><td>${ev.qualified ? '통과' : '자격미달(제외)'}</td><td>${ev.p_win_m}</td><td>${ev.est_latency_sec}초</td><td><b>${ev.utility_score}</b></td></tr>`
      ).join("");
      document.getElementById("evalTable").innerHTML = `
        <table>
          <thead><tr><th>티어</th><th>제공자</th><th>모델명</th><th>담당 구역(Zone)</th><th>자격 심사</th><th>품질 승률</th><th>예상 시간</th><th>최종 점수 U(m,q)</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      `;

      document.getElementById("answerText").innerText = data.choices[0].message.content;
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
