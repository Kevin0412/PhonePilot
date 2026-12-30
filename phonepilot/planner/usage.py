"""LLM Token 用量与成本统计（纯标准库，线程安全）。

内置 DeepSeek 官方峰/谷时价目表（含 Context Cache 命中/未命中计费），
用于在每次运行结束时汇总真实 token 消耗与估算费用。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Optional

# 价格表：每百万 tokens 的 (cache_hit, cache_miss, completion) 单价
# DeepSeek-Flash (deepseek-flash / deepseek-v4-flash) 2026 官方费率：
#   谷时: 命中 ¥0.02 ($0.003) / 未命中 ¥1.00 ($0.15) / 输出 ¥4.00 ($0.60)
#   峰时: 命中 ¥0.04 ($0.006) / 未命中 ¥2.15 ($0.30) / 输出 ¥8.58 ($1.20)
_PRICING_RMB: dict[str, dict[str, tuple[float, float, float]]] = {
    "deepseek-flash": {
        "offpeak": (0.02, 1.00, 4.00),
        "peak": (0.04, 2.15, 8.58),
    },
    "deepseek-pro": {
        "offpeak": (0.20, 2.00, 8.00),
        "peak": (0.40, 4.00, 16.00),
    },
}

_PRICING_USD: dict[str, dict[str, tuple[float, float, float]]] = {
    "deepseek-flash": {
        "offpeak": (0.003, 0.15, 0.60),
        "peak": (0.006, 0.30, 1.20),
    },
    "deepseek-pro": {
        "offpeak": (0.028, 0.28, 1.10),
        "peak": (0.056, 0.56, 2.20),
    },
}


def _resolve_pricing_key(model: str) -> Optional[str]:
    m = (model or "").strip().lower()
    if "deepseek" not in m:
        return None
    if "pro" in m or "reasoner" in m:
        return "deepseek-pro"
    return "deepseek-flash"


@dataclass
class CallUsage:
    model: str
    prompt_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    completion_tokens: int = 0
    has_image: bool = False
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "cache_hit_tokens": self.cache_hit_tokens,
            "cache_miss_tokens": self.cache_miss_tokens,
            "completion_tokens": self.completion_tokens,
            "has_image": self.has_image,
            "elapsed_ms": round(self.elapsed_ms, 1),
        }


@dataclass
class UsageTracker:
    """累计一个会话/任务期间所有 LLM 与视觉调用的 token 消耗与费用。"""

    calls: list[CallUsage] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def record_response(
        self,
        resp: dict[str, Any],
        *,
        fallback_model: str = "",
        has_image: bool = False,
        elapsed_ms: float = 0.0,
    ) -> Optional[CallUsage]:
        if not isinstance(resp, dict):
            return None
        usage = resp.get("usage") or {}
        if not isinstance(usage, dict):
            usage = {}
        model = str(resp.get("model") or fallback_model or "")
        pt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        hit = int(
            usage.get("prompt_cache_hit_tokens")
            or (details.get("cached_tokens") if isinstance(details, dict) else 0)
            or 0
        )
        raw_miss = usage.get("prompt_cache_miss_tokens")
        miss = int(raw_miss) if raw_miss is not None else max(0, pt - hit)
        ct = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        rec = CallUsage(
            model=model,
            prompt_tokens=pt,
            cache_hit_tokens=hit,
            cache_miss_tokens=miss,
            completion_tokens=ct,
            has_image=has_image,
            elapsed_ms=elapsed_ms,
        )
        with self._lock:
            self.calls.append(rec)
        return rec

    def _sum_cost(self, table: dict[str, dict[str, tuple[float, float, float]]], period: str) -> float:
        total = 0.0
        with self._lock:
            snap = list(self.calls)
        for c in snap:
            key = _resolve_pricing_key(c.model)
            if not key or key not in table:
                continue
            r_hit, r_miss, r_out = table[key][period]
            total += (c.cache_hit_tokens * r_hit + c.cache_miss_tokens * r_miss + c.completion_tokens * r_out) / 1_000_000.0
        return total

    def summary(self) -> dict[str, Any]:
        with self._lock:
            snap = list(self.calls)
        prompt = sum(c.prompt_tokens for c in snap)
        hit = sum(c.cache_hit_tokens for c in snap)
        miss = sum(c.cache_miss_tokens for c in snap)
        comp = sum(c.completion_tokens for c in snap)
        img_calls = sum(1 for c in snap if c.has_image)
        avg_ms = round(sum(c.elapsed_ms for c in snap) / len(snap), 1) if snap else 0.0
        hit_rate = round(hit / prompt, 4) if prompt > 0 else 0.0
        return {
            "calls": len(snap),
            "multimodal_calls": img_calls,
            "prompt_tokens": prompt,
            "cache_hit_tokens": hit,
            "cache_miss_tokens": miss,
            "cache_hit_rate": hit_rate,
            "completion_tokens": comp,
            "avg_latency_ms": avg_ms,
            "cost_rmb_offpeak": round(self._sum_cost(_PRICING_RMB, "offpeak"), 6),
            "cost_rmb_peak": round(self._sum_cost(_PRICING_RMB, "peak"), 6),
            "cost_usd_offpeak": round(self._sum_cost(_PRICING_USD, "offpeak"), 6),
            "cost_usd_peak": round(self._sum_cost(_PRICING_USD, "peak"), 6),
        }

    def format_line(self) -> str:
        s = self.summary()
        if s["calls"] == 0:
            return "💰 本次消耗：0 次 LLM 调用"
        pct = f"{s['cache_hit_rate'] * 100:.0f}%"
        return (
            f"💰 本次消耗：{s['calls']} 次调用(多模态 {s['multimodal_calls']}，均耗时 {s['avg_latency_ms']:.0f}ms)，"
            f"输入 {s['prompt_tokens']}(缓存命中 {pct}) / 输出 {s['completion_tokens']} tokens，"
            f"估算费用 ¥{s['cost_rmb_offpeak']:.5f}(谷时) / ¥{s['cost_rmb_peak']:.5f}(峰时)"
        )
