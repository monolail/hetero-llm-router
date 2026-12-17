import argparse
import asyncio
import json
import os
import random
import re
import shutil
import time
from typing import Dict, List, Set

import httpx
import yaml

# =====================================================================
# 기본 설정값 (CLI 인자 또는 아래 상수로 규모 조절 가능)
# =====================================================================
SAMPLES_PER_TIER = 140         # 기본 전체 추출 수 (80:20 분할 시 Train ~1,008건)
TRAIN_RATIO = 0.8              # 80% 라우터 내부 기준 데이터(Train) : 20% 실전 테스트셋(Test)
EMBED_DIM = 256                # main.py와 동일한 임베딩 차원 수
MIN_PROMPT_CHARS = 15
MAX_PROMPT_CHARS = 450
CONCURRENCY_LIMIT = 8          # 동시 증강 API 호출 수 제한
MAX_HF_PAGES = 100             # HuggingFace 페이지 스캔 상한 (100행 x 100페이지 = 최대 10,000행)
HF_DATASET_URL = "https://datasets-server.huggingface.co/rows"
HF_DATASET_NAME = "routellm/gpt4_dataset"

TRAIN_PATH = "data/d_pref_train.json"
TEST_PATH = "data/d_pref_test.json"

random.seed(42)


def load_dotenv_file(filepath: str = ".env"):
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def map_score_to_tier_and_label(mixtral_score: int) -> tuple[str, float]:
    """
    routellm/gpt4_dataset의 mixtral_score (1~5점)를 객관적 난이도 라벨(label_win_s)로 변환
    - 5점: 약한 모델이 GPT-4 수준으로 완벽 처리 -> Tier 1 (0.08)
    - 4점: 중간 난이도 -> Tier 2 (0.42)
    - 3점: 중간~약간 어려움 -> Tier 2 (0.55)
    - 2점: 약한 모델 부족, 강한 모델 필요 -> Tier 3 (0.85)
    - 1점: 약한 모델 실패, 강한 모델 필수 -> Tier 3 (0.95)
    """
    if mixtral_score >= 5:
        return "tier_1", 0.08
    elif mixtral_score == 4:
        return "tier_2", 0.42
    elif mixtral_score == 3:
        return "tier_2", 0.55
    elif mixtral_score == 2:
        return "tier_3", 0.85
    else:
        return "tier_3", 0.95


def estimate_ideal_tokens(gpt4_response: str) -> int:
    """원본 데이터셋의 실제 gpt4_response 텍스트 길이를 기반으로 객관적 목표 토큰 수 산출"""
    cleaned = (gpt4_response or "").strip()
    if not cleaned:
        return 256
    est = int(round(len(cleaned) / 3.8))
    return max(64, min(est, 1200))


async def fetch_stratified_samples(
    client: httpx.AsyncClient,
    per_tier: int,
    excluded_prompts: Set[str],
) -> Dict[str, List[dict]]:
    """HuggingFace API에서 routellm/gpt4_dataset을 페이지 단위로 읽어 티어별 균등 추출"""
    buckets: Dict[str, List[dict]] = {"tier_1": [], "tier_2": [], "tier_3": []}
    seen_prompts = set(excluded_prompts)
    offset = 0
    page_size = 100

    print(
        f"[1/4] HuggingFace({HF_DATASET_NAME})에서 티어별 {per_tier}개씩 층화 추출 시작 "
        f"(테스트셋 중복 차단: {len(excluded_prompts)}개 제외)..."
    )

    for _ in range(MAX_HF_PAGES):
        if all(len(v) >= per_tier for v in buckets.values()):
            break

        params = {
            "dataset": HF_DATASET_NAME,
            "config": "default",
            "split": "train",
            "offset": offset,
            "length": page_size,
        }
        resp = await client.get(HF_DATASET_URL, params=params, timeout=25.0)
        resp.raise_for_status()
        rows = resp.json().get("rows", [])
        if not rows:
            break

        for item in rows:
            row = item.get("row", {})
            prompt = re.sub(r"\s+", " ", (row.get("prompt") or "").strip())
            score = row.get("mixtral_score")
            gpt4_resp = row.get("gpt4_response") or ""

            if score is None or not (MIN_PROMPT_CHARS <= len(prompt) <= MAX_PROMPT_CHARS):
                continue
            if prompt in seen_prompts:
                continue
            if "text completion model" in prompt.lower():
                continue

            tier_key, label_win_s = map_score_to_tier_and_label(int(score))
            if len(buckets[tier_key]) < per_tier:
                seen_prompts.add(prompt)
                buckets[tier_key].append({
                    "group_id": f"{tier_key}_{len(buckets[tier_key]) + 1:03d}",
                    "tier_group": tier_key,
                    "original_prompt_en": prompt,
                    "mixtral_score": int(score),
                    "label_win_s": label_win_s,
                    "ideal_tokens": estimate_ideal_tokens(gpt4_resp),
                })

        offset += page_size
        if offset % 500 == 0 or all(len(v) >= per_tier for v in buckets.values()):
            print(
                f"  - 스캔 진행 ({offset}행): "
                f"Tier1={len(buckets['tier_1'])}/{per_tier}, "
                f"Tier2={len(buckets['tier_2'])}/{per_tier}, "
                f"Tier3={len(buckets['tier_3'])}/{per_tier}"
            )

    return buckets


async def augment_single_prompt(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    api_key: str,
    base_url: str,
    aug_model: str,
    sample: dict,
    usage_tracker: dict,
) -> List[dict]:
    """
    원본 영어 질문 1개를 받아 아래 3가지 버전으로 증강:
    1) en_original: 원본 영어 질문
    2) ko_clean: 자연스러운 표준 한국어 질문
    3) ko_noisy: 오타, 띄어쓰기 생략, 구어체, 한영 혼용이 섞인 현실 유저 질문
    """
    system_prompt = (
        "You are a dataset augmentation assistant. Given an English user prompt, produce TWO Korean versions in strict JSON:\n"
        "1. 'ko_clean': Natural, standard Korean translation preserving exact intent and difficulty.\n"
        "2. 'ko_noisy': Realistic messy Korean user query with casual/colloquial tone, minor typos or missing spaces, or mixed English tech terms, while preserving exact intent.\n"
        "Output ONLY valid JSON: {\"ko_clean\": \"...\", \"ko_noisy\": \"...\"}"
    )

    async with sem:
        ko_clean = ""
        ko_noisy = ""
        try:
            payload = {
                "model": aug_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": sample["original_prompt_en"]},
                ],
                "response_format": {"type": "json_object"},
                "reasoning_effort": "low",
                "max_completion_tokens": 1024,
            }
            resp = await client.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
                timeout=35.0,
            )
            if resp.status_code == 400:
                payload.pop("reasoning_effort", None)
                resp = await client.post(
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=payload,
                    timeout=35.0,
                )
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage", {})
            usage_tracker["aug_prompt_tokens"] += usage.get("prompt_tokens", 0)
            usage_tracker["aug_completion_tokens"] += usage.get("completion_tokens", 0)

            raw_content = (data["choices"][0]["message"].get("content") or "").strip()
            parsed = json.loads(raw_content)
            ko_clean = re.sub(r"\s+", " ", (parsed.get("ko_clean") or "").strip())
            ko_noisy = re.sub(r"\s+", " ", (parsed.get("ko_noisy") or "").strip())
        except Exception as e:
            print(f"  [WARN] 증강 실패 ({sample['group_id']}): {e}")

    base_meta = {
        "group_id": sample["group_id"],
        "tier_group": sample["tier_group"],
        "mixtral_score": sample["mixtral_score"],
        "label_win_s": sample["label_win_s"],
        "ideal_tokens": sample["ideal_tokens"],
    }

    variants = [{**base_meta, "variant": "en_original", "q": sample["original_prompt_en"]}]
    if ko_clean:
        variants.append({**base_meta, "variant": "ko_clean", "q": ko_clean})
    if ko_noisy:
        variants.append({**base_meta, "variant": "ko_noisy", "q": ko_noisy})
    return variants


async def batch_embed_records(
    client: httpx.AsyncClient,
    api_key: str,
    base_url: str,
    emb_model: str,
    records: List[dict],
    usage_tracker: dict,
):
    """증강된 질문 전체를 배치(60개 단위)로 OpenAI text-embedding-3-small 임베딩 추출"""
    batch_size = 60
    print(f"[3/4] 총 {len(records)}개 질문 임베딩 벡터({emb_model}, {EMBED_DIM}차원) 배치 추출 중...")

    for i in range(0, len(records), batch_size):
        chunk = records[i:i + batch_size]
        texts = [r["q"] for r in chunk]
        resp = await client.post(
            f"{base_url}/embeddings",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": emb_model, "input": texts, "dimensions": EMBED_DIM},
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()
        usage_tracker["emb_tokens"] += data.get("usage", {}).get("total_tokens", 0)

        for rec, emb_obj in zip(chunk, data["data"]):
            rec["vec"] = [round(v, 6) for v in emb_obj["embedding"]]


async def resolve_aug_model(client: httpx.AsyncClient, api_key: str, base_url: str, cfg: dict) -> str:
    """config.yaml의 Tier 2(경량 OpenAI 모델) 중 현재 계정에서 활성화된 모델 자동 선택"""
    candidates = ["gpt-6-luna", "gpt-5.6-luna", "gpt-5.4-mini", "gpt-4.1-mini", "gpt-4o-mini"]
    for m in cfg.get("models", []):
        if m.get("provider") == "openai":
            candidates = m.get("fallback_models", [m["model"]]) + candidates
            break

    try:
        resp = await client.get(
            f"{base_url}/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=8.0,
        )
        if resp.status_code == 200:
            active_ids = {item["id"] for item in resp.json().get("data", [])}
            for cand in candidates:
                if cand in active_ids:
                    return cand
    except Exception:
        pass
    return candidates[0]


async def main():
    parser = argparse.ArgumentParser(description="HeteroLLM Router 선호도 데이터셋(D_pref) 증강 구축기")
    parser.add_argument(
        "--samples-per-tier",
        type=int,
        default=None,
        help="티어당 원본 질문 수 (--keep-test 시 Train 전용 수량, 미지정 시 기본 112/140)",
    )
    parser.add_argument(
        "--keep-test",
        action="store_true",
        help="기존 data/d_pref_test.json(90문항)을 그대로 고정하고 중복 없는 Train 데이터만 새로 구축 (공정 A/B 비교용)",
    )
    args = parser.parse_args()

    start_time = time.perf_counter()
    load_dotenv_file()
    os.makedirs("data", exist_ok=True)

    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key.startswith("sk-여기에"):
        raise RuntimeError(".env 파일에 유효한 OPENAI_API_KEY를 먼저 설정해주세요!")

    base_url = cfg["router"].get("openai_base_url", "https://api.openai.com/v1")
    emb_model = cfg["router"].get("embedding_model", "text-embedding-3-small")

    excluded_prompts: Set[str] = set()
    existing_test_records: List[dict] = []
    if args.keep_test:
        if not os.path.exists(TEST_PATH):
            raise FileNotFoundError(f"--keep-test 사용 시 기존 {TEST_PATH} 파일이 필요합니다.")
        with open(TEST_PATH, "r", encoding="utf-8") as f:
            existing_test_records = json.load(f)
        for rec in existing_test_records:
            if rec.get("variant") == "en_original":
                excluded_prompts.add(re.sub(r"\s+", " ", rec["q"].strip()))
        per_tier = args.samples_per_tier if args.samples_per_tier is not None else 112
    else:
        per_tier = args.samples_per_tier if args.samples_per_tier is not None else SAMPLES_PER_TIER

    # 롤백용 자동 백업 (기존 train 파일이 있으면 .backup.json 보존)
    if os.path.exists(TRAIN_PATH):
        with open(TRAIN_PATH, "r", encoding="utf-8") as f:
            prev_len = len(json.load(f))
        backup_path = f"data/d_pref_train_{prev_len}.backup.json"
        if not os.path.exists(backup_path):
            shutil.copy2(TRAIN_PATH, backup_path)
            print(f"[백업 완료] 기존 Train({prev_len}건) -> {backup_path}")

    usage_tracker = {
        "aug_prompt_tokens": 0,
        "aug_completion_tokens": 0,
        "emb_tokens": 0,
    }

    async with httpx.AsyncClient() as client:
        aug_model = await resolve_aug_model(client, api_key, base_url, cfg)
        print(f"=== 데이터 증강 모델 선택됨: {aug_model} / 임베딩: {emb_model} ===")

        buckets = await fetch_stratified_samples(client, per_tier, excluded_prompts)

        train_raw: List[dict] = []
        test_raw: List[dict] = []

        if args.keep_test:
            for tier_key, items in buckets.items():
                train_raw.extend(items)
            print(
                f"[2/4] 한국어 번역 및 노이즈 증강 실행 중 "
                f"(신규 Train 원본 {len(train_raw)}개 / 기존 Test {len(existing_test_records)}개 유지)..."
            )
        else:
            for tier_key, items in buckets.items():
                random.shuffle(items)
                split_idx = int(len(items) * TRAIN_RATIO)
                train_raw.extend(items[:split_idx])
                test_raw.extend(items[split_idx:])
            print(
                f"[2/4] 한국어 번역 및 현실 노이즈 증강 실행 중 "
                f"(원본 Train {len(train_raw)}개 + Test {len(test_raw)}개)..."
            )

        sem = asyncio.Semaphore(CONCURRENCY_LIMIT)
        train_nested = await asyncio.gather(*[
            augment_single_prompt(client, sem, api_key, base_url, aug_model, s, usage_tracker)
            for s in train_raw
        ])
        train_records = [rec for group in train_nested for rec in group]

        if args.keep_test:
            test_records = existing_test_records
        else:
            test_nested = await asyncio.gather(*[
                augment_single_prompt(client, sem, api_key, base_url, aug_model, s, usage_tracker)
                for s in test_raw
            ])
            test_records = [rec for group in test_nested for rec in group]

        await batch_embed_records(client, api_key, base_url, emb_model, train_records, usage_tracker)

    with open(TRAIN_PATH, "w", encoding="utf-8") as f:
        json.dump(train_records, f, ensure_ascii=False, indent=2)

    if not args.keep_test:
        with open(TEST_PATH, "w", encoding="utf-8") as f:
            json.dump(test_records, f, ensure_ascii=False, indent=2)

    elapsed = round(time.perf_counter() - start_time, 1)
    est_cost_usd = (
        (usage_tracker["aug_prompt_tokens"] / 1_000_000) * 0.15
        + (usage_tracker["aug_completion_tokens"] / 1_000_000) * 0.60
        + (usage_tracker["emb_tokens"] / 1_000_000) * 0.02
    )

    print("\n================ [4/4] 데이터셋 구축 완료 ================")
    print(f" - 소요 시간: {elapsed}초")
    print(f" - 라우터 기준 데이터 ({TRAIN_PATH}): 총 {len(train_records)}개 (임베딩 벡터 포함)")
    print(f" - 실전 검증 테스트셋 ({TEST_PATH}): 총 {len(test_records)}개 ({'기존 고정 유지' if args.keep_test else '신규 20% 분할'})")
    print(
        f" - 총 사용 토큰: 증강 입력 {usage_tracker['aug_prompt_tokens']} / "
        f"증강 출력 {usage_tracker['aug_completion_tokens']} / 임베딩 {usage_tracker['emb_tokens']}"
    )
    print(f" - 추정 총 API 비용: 약 ${est_cost_usd:.5f} (약 {est_cost_usd * 1400:.1f}원)")
    print("==========================================================")


if __name__ == "__main__":
    asyncio.run(main())
