import argparse
import asyncio
import csv
import json
import math
import os
import statistics
import time
from typing import List

import httpx
import yaml


def load_dotenv_file(filepath: str = ".env"):
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(int(math.ceil((p / 100.0) * len(s))) - 1, len(s) - 1)
    return s[max(idx, 0)]


async def resolve_strong_model(cfg: dict, api_key: str) -> tuple[str, float]:
    """config.yaml의 최상위(Tier 3) OpenAI 모델 이름과 100만 토큰당 단가 반환"""
    strong_cfg = cfg["models"][-1]
    base_url = cfg["router"].get("openai_base_url", "https://api.openai.com/v1")
    chosen = strong_cfg["model"]
    cost_rate = float(strong_cfg.get("cost_per_1m_tokens", 4.50))

    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.get(
                f"{base_url}/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            if resp.status_code == 200:
                active = {item["id"] for item in resp.json().get("data", [])}
                for cand in strong_cfg.get("fallback_models", [chosen]):
                    if cand in active:
                        chosen = cand
                        break
    except Exception:
        pass
    return chosen, cost_rate


async def run_router_query(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    router_url: str,
    item: dict,
    idx: int,
    total: int,
    bypass_cache: bool,
) -> dict:
    async with sem:
        t0 = time.perf_counter()
        payload = {
            "model": "auto",
            "messages": [{"role": "user", "content": item["q"]}],
            "bypass_cache": bypass_cache,
        }
        try:
            resp = await client.post(f"{router_url}/v1/chat/completions", json=payload, timeout=120.0)
            resp.raise_for_status()
            data = resp.json()
            elapsed = round(time.perf_counter() - t0, 3)

            usage = data.get("usage", {})
            meta = data.get("router_meta", {})
            content = (data.get("choices", [{}])[0].get("message", {}).get("content") or "").strip()

            routed_tier = meta.get("routed_tier", "unknown")
            routed_model = meta.get("routed_model", data.get("model", "unknown"))
            prompt_tok = usage.get("prompt_tokens", 0)
            comp_tok = usage.get("completion_tokens", 0)
            reason_tok = meta.get("actual_reasoning_tokens", 0)
            cost_usd = meta.get("estimated_cost_usd", 0.0)
            expected_tier = item.get("tier_group", "")
            matched = (routed_tier == expected_tier)

            print(
                f"  [Router {idx:02d}/{total}] {item.get('variant', ''):11s} | "
                f"정답:{expected_tier} -> 배정:{routed_tier} ({routed_model}) | "
                f"{elapsed:5.2f}s | tok={comp_tok} (사고:{reason_tok}) | ${cost_usd:.5f}"
            )
            return {
                "mode": "router",
                "group_id": item.get("group_id", ""),
                "variant": item.get("variant", ""),
                "expected_tier": expected_tier,
                "routed_tier": routed_tier,
                "tier_matched": matched,
                "model": routed_model,
                "cache_hit": meta.get("cache_hit", False),
                "p_win_strong": meta.get("routellm_p_win_strong", 0.0),
                "latency_sec": elapsed,
                "prompt_tokens": prompt_tok,
                "completion_tokens": comp_tok,
                "reasoning_tokens": reason_tok,
                "cost_usd": cost_usd,
                "empty_response": len(content) == 0,
                "error": "",
            }
        except Exception as e:
            elapsed = round(time.perf_counter() - t0, 3)
            print(f"  [Router {idx:02d}/{total}] ERROR ({elapsed:.2f}s): {e}")
            return {
                "mode": "router",
                "group_id": item.get("group_id", ""),
                "variant": item.get("variant", ""),
                "expected_tier": item.get("tier_group", ""),
                "routed_tier": "error",
                "tier_matched": False,
                "model": "error",
                "cache_hit": False,
                "p_win_strong": 0.0,
                "latency_sec": elapsed,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "reasoning_tokens": 0,
                "cost_usd": 0.0,
                "empty_response": True,
                "error": str(e),
            }


async def run_baseline_query(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    openai_base_url: str,
    api_key: str,
    strong_model: str,
    strong_cost_rate: float,
    item: dict,
    idx: int,
    total: int,
) -> dict:
    """비교군 A: 라우터 없이 모든 질문을 단일 고성능 모델(Tier 3)로만 직접 처리할 때"""
    async with sem:
        t0 = time.perf_counter()
        payload = {
            "model": strong_model,
            "messages": [{"role": "user", "content": item["q"]}],
            "max_completion_tokens": 2500,
        }
        try:
            resp = await client.post(
                f"{openai_base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
                timeout=120.0,
            )
            resp.raise_for_status()
            data = resp.json()
            elapsed = round(time.perf_counter() - t0, 3)

            usage = data.get("usage", {})
            prompt_tok = usage.get("prompt_tokens", 0)
            comp_tok = usage.get("completion_tokens", 0)
            reason_tok = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
            cost_usd = ((prompt_tok + comp_tok) / 1_000_000.0) * strong_cost_rate
            content = (data.get("choices", [{}])[0].get("message", {}).get("content") or "").strip()

            print(
                f"  [Base   {idx:02d}/{total}] {item.get('variant', ''):11s} | "
                f"단일모델:{strong_model} | {elapsed:5.2f}s | tok={comp_tok} (사고:{reason_tok}) | ${cost_usd:.5f}"
            )
            return {
                "mode": "baseline",
                "group_id": item.get("group_id", ""),
                "variant": item.get("variant", ""),
                "expected_tier": item.get("tier_group", ""),
                "routed_tier": "tier_3",
                "tier_matched": item.get("tier_group", "") == "tier_3",
                "model": strong_model,
                "cache_hit": False,
                "p_win_strong": 1.0,
                "latency_sec": elapsed,
                "prompt_tokens": prompt_tok,
                "completion_tokens": comp_tok,
                "reasoning_tokens": reason_tok,
                "cost_usd": round(cost_usd, 6),
                "empty_response": len(content) == 0,
                "error": "",
            }
        except Exception as e:
            elapsed = round(time.perf_counter() - t0, 3)
            print(f"  [Base   {idx:02d}/{total}] ERROR ({elapsed:.2f}s): {e}")
            return {
                "mode": "baseline",
                "group_id": item.get("group_id", ""),
                "variant": item.get("variant", ""),
                "expected_tier": item.get("tier_group", ""),
                "routed_tier": "error",
                "tier_matched": False,
                "model": strong_model,
                "cache_hit": False,
                "p_win_strong": 1.0,
                "latency_sec": elapsed,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "reasoning_tokens": 0,
                "cost_usd": 0.0,
                "empty_response": True,
                "error": str(e),
            }


def summarize_results(label: str, rows: List[dict], wall_time: float) -> dict:
    valid = [r for r in rows if not r["error"]]
    latencies = [r["latency_sec"] for r in valid]
    total_comp = sum(r["completion_tokens"] for r in valid)
    total_reason = sum(r["reasoning_tokens"] for r in valid)
    total_cost = sum(r["cost_usd"] for r in valid)
    empty_cnt = sum(1 for r in valid if r["empty_response"])

    tier_dist = {}
    for r in valid:
        t = r["routed_tier"]
        tier_dist[t] = tier_dist.get(t, 0) + 1

    exact_match = sum(1 for r in valid if r["tier_matched"])
    acc = (exact_match / len(valid) * 100.0) if valid else 0.0

    summary = {
        "label": label,
        "count": len(valid),
        "wall_time_sec": round(wall_time, 2),
        "avg_latency_sec": round(statistics.mean(latencies), 3) if latencies else 0.0,
        "p95_latency_sec": round(percentile(latencies, 95), 3) if latencies else 0.0,
        "total_completion_tokens": total_comp,
        "total_reasoning_tokens": total_reason,
        "total_cost_usd": round(total_cost, 6),
        "empty_rate_pct": round((empty_cnt / len(valid)) * 100.0, 1) if valid else 0.0,
        "tier_accuracy_pct": round(acc, 1),
        "tier_distribution": tier_dist,
    }

    print(f"\n--- [{label}] 결과 요약 ---")
    print(f"  처리 완료: {summary['count']}/{len(rows)}건 (총 경과 시간: {summary['wall_time_sec']}초)")
    print(f"  평균 응답 시간(Avg Latency): {summary['avg_latency_sec']}초 | P95 대기 시간: {summary['p95_latency_sec']}초")
    print(f"  총 출력 토큰: {summary['total_completion_tokens']} (그중 내부 사고 reasoning: {summary['total_reasoning_tokens']})")
    print(f"  총 추정 API 비용: ${summary['total_cost_usd']:.5f} (약 {summary['total_cost_usd'] * 1400:.1f}원)")
    print(f"  티어 분배: {summary['tier_distribution']} | 빈 응답률: {summary['empty_rate_pct']}%")
    if label.startswith("3-Tier"):
        print(f"  정답 티어 일치율: {summary['tier_accuracy_pct']}%")
    return summary


def save_csv(filepath: str, rows: List[dict]):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(filepath, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[CSV 저장 완료] {filepath} ({len(rows)}행)")


async def main():
    parser = argparse.ArgumentParser(description="HeteroLLM Router 34개 테스트셋 자동 벤치마크")
    parser.add_argument(
        "--mode",
        choices=["router", "baseline", "compare"],
        default="router",
        help="router(우리 3단 라우터만 실행) | baseline(단일 대형 모델만) | compare(둘 다 실행 후 비교표 출력)",
    )
    parser.add_argument("--concurrency", type=int, default=1, help="동시 요청 수 (1=순차, 5=동시 폭주 테스트)")
    parser.add_argument("--limit", type=int, default=0, help="상위 N개만 빠르게 테스트 (0이면 전체 34개 실행)")
    parser.add_argument("--router-url", type=str, default="http://127.0.0.1:8000", help="라우터 서버 주소")
    parser.add_argument("--use-cache", action="store_true", help="Redis 캐시 활성화 상태로 테스트 (기본값은 캐시 우회)")
    parser.add_argument("--dataset", type=str, default="data/d_pref_test.json", help="테스트셋 JSON 파일 경로")
    args = parser.parse_args()

    load_dotenv_file()
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not os.path.exists(args.dataset):
        raise FileNotFoundError(f"{args.dataset} 파일이 없습니다. 먼저 'uv run python build_dataset.py'를 실행하세요!")

    with open(args.dataset, "r", encoding="utf-8") as f:
        test_items = json.load(f)

    if args.limit > 0:
        test_items = test_items[:args.limit]

    print(
        f"=== 벤치마크 시작 | 모드={args.mode} | 질문 수={len(test_items)}개 | "
        f"동시성(concurrency)={args.concurrency} | 캐시사용={args.use_cache} ==="
    )

    all_rows: List[dict] = []
    base_summary = None
    router_summary = None

    async with httpx.AsyncClient() as client:
        sem = asyncio.Semaphore(args.concurrency)

        if args.mode in ("baseline", "compare"):
            api_key = os.getenv("OPENAI_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError(".env 파일에 OPENAI_API_KEY가 필요합니다.")
            strong_model, strong_rate = await resolve_strong_model(cfg, api_key)
            openai_base_url = cfg["router"].get("openai_base_url", "https://api.openai.com/v1")

            print(f"\n>>> [비교군 A] 단일 고성능 모델({strong_model}) 단독 실행 시작...")
            t_start = time.perf_counter()
            tasks = [
                run_baseline_query(
                    client, sem, openai_base_url, api_key, strong_model, strong_rate, item, i + 1, len(test_items)
                )
                for i, item in enumerate(test_items)
            ]
            base_rows = await asyncio.gather(*tasks)
            base_summary = summarize_results(f"Baseline ({strong_model})", base_rows, time.perf_counter() - t_start)
            all_rows.extend(base_rows)

        if args.mode in ("router", "compare"):
            print(f"\n>>> [우리 프레임워크] 3-Tier RouteLLM 라우터({args.router_url}) 실행 시작...")
            t_start = time.perf_counter()
            tasks = [
                run_router_query(
                    client, sem, args.router_url, item, i + 1, len(test_items), bypass_cache=(not args.use_cache)
                )
                for i, item in enumerate(test_items)
            ]
            router_rows = await asyncio.gather(*tasks)
            router_summary = summarize_results("3-Tier HeteroLLM Router", router_rows, time.perf_counter() - t_start)
            all_rows.extend(router_rows)

    if base_summary and router_summary:
        lat_imp = (
            (1 - router_summary["avg_latency_sec"] / max(base_summary["avg_latency_sec"], 1e-6)) * 100.0
        )
        p95_imp = (
            (1 - router_summary["p95_latency_sec"] / max(base_summary["p95_latency_sec"], 1e-6)) * 100.0
        )
        tok_imp = (
            (1 - router_summary["total_completion_tokens"] / max(base_summary["total_completion_tokens"], 1)) * 100.0
        )
        cost_imp = (
            (1 - router_summary["total_cost_usd"] / max(base_summary["total_cost_usd"], 1e-9)) * 100.0
        )
        print("\n================ [최종 비교 리포트: Baseline vs 3-Tier Router] ================")
        print(f" - 평균 응답 시간(Avg Latency) 개선: {base_summary['avg_latency_sec']}s -> {router_summary['avg_latency_sec']}s ({lat_imp:+.1f}%)")
        print(f" - P95 최악 대기 시간 개선:          {base_summary['p95_latency_sec']}s -> {router_summary['p95_latency_sec']}s ({p95_imp:+.1f}%)")
        print(f" - 총 출력 토큰 수 절감:             {base_summary['total_completion_tokens']} -> {router_summary['total_completion_tokens']} ({tok_imp:+.1f}%)")
        print(f" - 총 API 비용($) 절감:              ${base_summary['total_cost_usd']:.5f} -> ${router_summary['total_cost_usd']:.5f} ({cost_imp:+.1f}%)")
        print("===============================================================================")

    csv_name = f"results/benchmark_results_{args.mode}_c{args.concurrency}.csv"
    save_csv(csv_name, all_rows)


if __name__ == "__main__":
    asyncio.run(main())
