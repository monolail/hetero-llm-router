import asyncio
import json
import os
import re
import shutil
import time
from collections import defaultdict
from typing import Dict, List

import httpx
import yaml

EMBED_DIM = 256
TRAIN_PATH = "data/d_pref_train.json"
BACKUP_PATH = "data/d_pref_train_pre_calib.backup.json"
REPORT_PATH = "results/local_calibration_report.json"

CATEGORIES = [
    (
        "symbolic_math",
        "Very short symbolic arithmetic expressions (e.g. '7 + 9 = ?', '48 / 6', '13 * 4', '85 - 29'). "
        "Do NOT use '2+2' or '15+27'. Keep 'en_original' under 12 characters. "
        "'ko_clean' should be a concise Korean expression like '7 + 9는 얼마인가요?', "
        "and 'ko_noisy' casual like '7+9 머야' or '48/6=?'.",
        10,
    ),
    (
        "verbal_math",
        "Simple single-step arithmetic phrased in words (e.g. 'What is 18 plus 24?', 'Subtract 19 from 60'). "
        "Do NOT use '2+2' or '15+27'. "
        "'ko_clean': standard Korean ('18에 24를 더한 값은 얼마인가요?'), "
        "'ko_noisy': casual/shortened Korean ('18에서 24더하면 얼마임?').",
        10,
    ),
    (
        "elementary_word_math",
        "Very simple 1-step elementary school math word problems (e.g. 'You have 12 pencils and buy 9 more. How many in total?'). "
        "Do NOT use apples with 15 and 27. Keep each prompt 1 sentence.",
        10,
    ),
    (
        "greeting_and_basic_fact",
        "Ultra-simple everyday greetings ('Hello!', 'Thank you so much') and 1-line universal basic facts "
        "('What is the capital of Japan?', 'How many days are in a week?', 'What color is the sky?'). "
        "Keep answers 1 short sentence.",
        10,
    ),
]


def load_dotenv_file(filepath: str = ".env"):
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


async def resolve_openai_helper_model(client: httpx.AsyncClient, api_key: str, base_url: str, cfg: dict) -> str:
    """config.yaml의 경량 OpenAI 모델(예: gpt-6-luna) 자동 선택"""
    candidates = ["gpt-6-luna", "gpt-5.6-luna", "gpt-5.4-mini", "gpt-4.1-mini", "gpt-4o-mini"]
    for m in cfg.get("models", []):
        if m.get("provider") == "openai":
            candidates = m.get("fallback_models", [m["model"]]) + candidates
            break
    try:
        resp = await client.get(f"{base_url}/models", headers={"Authorization": f"Bearer {api_key}"}, timeout=8.0)
        if resp.status_code == 200:
            active = {item["id"] for item in resp.json().get("data", [])}
            for c in candidates:
                if c in active:
                    return c
    except Exception:
        pass
    return candidates[0]


def resolve_local_tier_model(cfg: dict) -> dict:
    """config.yaml에 등록된 모델 중 가장 작은(params_b 최소) 티어를 자동 선택"""
    models = sorted(cfg.get("models", []), key=lambda x: (float(x["params_b"]), float(x["cost_per_1m_tokens"])))
    if not models:
        raise RuntimeError("config.yaml에 등록된 모델이 없습니다.")
    return models[0]


async def call_openai_json(
    client: httpx.AsyncClient,
    api_key: str,
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 2400,
) -> dict:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {"type": "json_object"},
        "reasoning_effort": "low",
        "max_completion_tokens": max_tokens,
    }
    for attempt in range(2):
        resp = await client.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json=payload,
            timeout=60.0,
        )
        if resp.status_code == 400 and "reasoning_effort" in payload:
            payload.pop("reasoning_effort", None)
            continue
        if resp.status_code in (429, 500, 502, 503, 504) and attempt == 0:
            await asyncio.sleep(1.5)
            continue
        resp.raise_for_status()
        content = (resp.json()["choices"][0]["message"].get("content") or "").strip()
        return json.loads(content)
    raise RuntimeError("OpenAI JSON 호출 실패")


async def generate_elementary_candidates(
    client: httpx.AsyncClient,
    api_key: str,
    base_url: str,
    helper_model: str,
) -> List[dict]:
    """[1/4] 4개 기초 카테고리별 영어/표준한국어/노이즈한국어 질문 자동 생성"""
    print(f"[1/4] {helper_model}로 4개 기초 카테고리(총 40문항 x 3언어 = ~120건) 캘리브레이션 후보 생성 중...")
    sys_prompt = (
        "You generate diverse, realistic elementary calibration prompts for an LLM router. "
        "Output ONLY valid JSON with key 'items': a list of objects, each having keys: "
        "'en_original', 'ko_clean', 'ko_noisy', 'expected_answer' (short factual/numeric reference, e.g. '42' or 'Tokyo' or 'friendly greeting')."
    )

    async def _gen_cat(cat_name: str, desc: str, count: int) -> List[dict]:
        user_msg = (
            f"Generate exactly {count} distinct items for category '{cat_name}'.\n"
            f"Guidelines: {desc}\n"
            f"Ensure diverse numbers, topics, and phrasing. Output strict JSON: {{\"items\": [...]}}"
        )
        parsed = await call_openai_json(client, api_key, base_url, helper_model, sys_prompt, user_msg, max_tokens=3000)
        items = parsed.get("items", [])
        out = []
        for idx, it in enumerate(items, 1):
            gid = f"calib_{cat_name}_{idx:02d}"
            exp_ans = str(it.get("expected_answer", "")).strip()
            for var_key in ("en_original", "ko_clean", "ko_noisy"):
                q_txt = re.sub(r"\s+", " ", str(it.get(var_key, "")).strip())
                if q_txt:
                    out.append({
                        "group_id": gid,
                        "category": cat_name,
                        "variant": var_key,
                        "q": q_txt,
                        "expected_answer": exp_ans,
                    })
        print(f"  - 카테고리 '{cat_name}': {len(items)}개 원문 -> {len(out)}건 생성 완료")
        return out

    nested = await asyncio.gather(*[_gen_cat(c, d, n) for c, d, n in CATEGORIES])
    return [rec for sub in nested for rec in sub]


async def run_local_model_exam(client: httpx.AsyncClient, local_cfg: dict, candidates: List[dict]) -> List[dict]:
    """[2/4] 실제 로컬 최하위 모델(예: qwen2.5:0.5b)에 모든 후보 질문을 직접 풀이시킴"""
    provider = local_cfg["provider"]
    base_url = local_cfg["base_url"]
    model_name = local_cfg["model"]
    print(f"\n[2/4] 로컬 모델 [{provider}] {model_name} 실측 시험 진행 중 (총 {len(candidates)}건)...")

    if provider != "ollama":
        raise RuntimeError(f"현재 로컬 캘리브레이션은 ollama 최하위 티어를 대상으로 합니다 (감지됨: {provider}).")

    # 라즈베리파이 CPU 보호를 위해 순차/동시성 1로 안정 실행
    for idx, rec in enumerate(candidates, 1):
        t0 = time.perf_counter()
        try:
            resp = await client.post(
                f"{base_url}/api/chat",
                json={
                    "model": model_name,
                    "messages": [{"role": "user", "content": rec["q"]}],
                    "stream": False,
                    "options": {"num_predict": 128},
                },
                timeout=35.0,
            )
            resp.raise_for_status()
            data = resp.json()
            rec["local_answer"] = (data.get("message", {}).get("content") or "").strip()
            rec["local_eval_tokens"] = int(data.get("eval_count", 32) or 32)
            rec["local_latency_sec"] = round(time.perf_counter() - t0, 2)
        except Exception as e:
            rec["local_answer"] = ""
            rec["local_eval_tokens"] = 0
            rec["local_latency_sec"] = round(time.perf_counter() - t0, 2)
            rec["local_error"] = str(e)

        if idx % 20 == 0 or idx == len(candidates):
            print(f"  - 로컬 모델 풀이 진행: {idx}/{len(candidates)}건 완료 (최근 소요 {rec['local_latency_sec']}s)")
    return candidates


async def grade_local_answers(
    client: httpx.AsyncClient,
    api_key: str,
    base_url: str,
    helper_model: str,
    candidates: List[dict],
) -> List[dict]:
    """[3/4] 로컬 모델의 실제 답변을 엄격 채점해 통과(0.02, tier_1) / 실패(0.35, tier_2) 자동 라벨링"""
    print(f"\n[3/4] {helper_model}로 로컬 모델 답변 엄격 채점(Pass/Fail) 및 자동 라벨링 중...")
    sys_prompt = (
        "You are a strict binary grader for a tiny local LLM (0.5B). "
        "For each item, set 'passed': true ONLY IF the local_answer is factually/mathematically correct, "
        "free of hallucinations/gibberish, and uses an appropriate language matching the question. "
        "Otherwise set 'passed': false. "
        "Respond ONLY in JSON: {\"results\": [{\"id\": <int>, \"passed\": <bool>, \"note\": \"<brief reason>\"}]}"
    )

    chunk_size = 15
    for start in range(0, len(candidates), chunk_size):
        chunk = candidates[start:start + chunk_size]
        payload_items = [
            {
                "id": i,
                "question": rec["q"],
                "expected_answer": rec["expected_answer"],
                "local_answer": rec.get("local_answer", "")[:350],
            }
            for i, rec in enumerate(chunk)
        ]
        user_msg = json.dumps(payload_items, ensure_ascii=False)
        parsed = await call_openai_json(client, api_key, base_url, helper_model, sys_prompt, user_msg, max_tokens=2000)
        res_map = {int(r["id"]): r for r in parsed.get("results", []) if "id" in r}

        for i, rec in enumerate(chunk):
            ans = rec.get("local_answer", "").strip()
            g = res_map.get(i, {})
            passed = bool(g.get("passed", False)) and len(ans) > 0
            rec["local_passed"] = passed
            rec["grade_note"] = str(g.get("note", ""))
            if passed:
                rec["tier_group"] = "tier_1"
                rec["label_win_s"] = 0.02
                rec["ideal_tokens"] = max(64, min(int(rec.get("local_eval_tokens", 32) * 1.8), 128))
            else:
                rec["tier_group"] = "tier_2"
                rec["label_win_s"] = 0.35
                rec["ideal_tokens"] = 128

    # 카테고리별 실측 통과율 출력
    by_cat: Dict[str, List[bool]] = defaultdict(list)
    for rec in candidates:
        by_cat[rec["category"]].append(rec["local_passed"])

    print("\n  [로컬 모델 카테고리별 실측 통과율 (Pass -> tier_1 / Fail -> tier_2)]")
    total_pass = sum(1 for r in candidates if r["local_passed"])
    for cat, flags in by_cat.items():
        p = sum(flags)
        print(f"   - {cat:24s}: {p:2d}/{len(flags):2d} 통과 ({p / max(len(flags), 1) * 100:5.1f}%)")
    print(f"   => 전체 실측 통과: {total_pass}/{len(candidates)}건 ({total_pass / max(len(candidates), 1) * 100:.1f}%)")
    return candidates


async def batch_embed(client: httpx.AsyncClient, api_key: str, base_url: str, emb_model: str, records: List[dict]):
    batch_size = 60
    print(f"\n[4/4] 캘리브레이션 완료 데이터 {len(records)}건 임베딩({emb_model}, {EMBED_DIM}차원) 추출 및 병합 중...")
    for i in range(0, len(records), batch_size):
        chunk = records[i:i + batch_size]
        resp = await client.post(
            f"{base_url}/embeddings",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": emb_model, "input": [r["q"] for r in chunk], "dimensions": EMBED_DIM},
            timeout=30.0,
        )
        resp.raise_for_status()
        for rec, emb in zip(chunk, resp.json()["data"]):
            rec["vec"] = [round(v, 6) for v in emb["embedding"]]


async def main():
    t_start = time.perf_counter()
    load_dotenv_file()
    os.makedirs("data", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key.startswith("sk-여기에"):
        raise RuntimeError(".env 파일에 유효한 OPENAI_API_KEY가 필요합니다.")

    base_url = cfg["router"].get("openai_base_url", "https://api.openai.com/v1")
    emb_model = cfg["router"].get("embedding_model", "text-embedding-3-small")
    local_cfg = resolve_local_tier_model(cfg)

    async with httpx.AsyncClient() as client:
        helper_model = await resolve_openai_helper_model(client, api_key, base_url, cfg)
        print(f"=== 타깃 로컬 모델 자가 캘리브레이션 시작: {local_cfg['model']} (보조/채점: {helper_model}) ===")

        candidates = await generate_elementary_candidates(client, api_key, base_url, helper_model)
        candidates = await run_local_model_exam(client, local_cfg, candidates)
        candidates = await grade_local_answers(client, api_key, base_url, helper_model, candidates)
        await batch_embed(client, api_key, base_url, emb_model, candidates)

    # 기존 d_pref_train.json 백업 및 중복 없는 깔끔한 병합
    existing_records: List[dict] = []
    if os.path.exists(TRAIN_PATH):
        if not os.path.exists(BACKUP_PATH):
            shutil.copy2(TRAIN_PATH, BACKUP_PATH)
            print(f"[백업 완료] 기존 학습 데이터 -> {BACKUP_PATH}")
        with open(TRAIN_PATH, "r", encoding="utf-8") as f:
            existing_records = json.load(f)

    # 이전 캘리브레이션 데이터(calib_*)가 있다면 교체하여 멱등성(중복 방지) 보장
    base_records = [r for r in existing_records if not str(r.get("group_id", "")).startswith("calib_")]

    d_pref_additions = [
        {
            "group_id": rec["group_id"],
            "tier_group": rec["tier_group"],
            "mixtral_score": 5 if rec["local_passed"] else 4,
            "label_win_s": rec["label_win_s"],
            "ideal_tokens": rec["ideal_tokens"],
            "variant": rec["variant"],
            "q": rec["q"],
            "vec": rec["vec"],
        }
        for rec in candidates
    ]

    merged = base_records + d_pref_additions
    with open(TRAIN_PATH, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    # 상세 실측 채점 리포트 저장 (vec 제외해 사람이 바로 열람 가능)
    report_items = [{k: v for k, v in rec.items() if k != "vec"} for rec in candidates]
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report_items, f, ensure_ascii=False, indent=2)

    elapsed = round(time.perf_counter() - t_start, 1)
    passed_cnt = sum(1 for r in candidates if r["local_passed"])
    print("\n================ [자가 캘리브레이션 완료] ================")
    print(f" - 소요 시간: {elapsed}초")
    print(f" - 타깃 로컬 모델: {local_cfg['model']} (통과 {passed_cnt}건 -> tier_1 / 실패 {len(candidates) - passed_cnt}건 -> tier_2)")
    print(f" - 병합된 학습 데이터({TRAIN_PATH}): 기존 {len(base_records)}건 + 캘리브레이션 {len(d_pref_additions)}건 = 총 {len(merged)}건")
    print(f" - 상세 시험 리포트: {REPORT_PATH}")
    print(" - 다음 실행: curl -X POST http://127.0.0.1:8000/v1/models/refresh")
    print("==========================================================")


if __name__ == "__main__":
    asyncio.run(main())
