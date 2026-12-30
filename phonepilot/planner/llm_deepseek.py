"""DeepSeek 多模态/文本 LLM 适配器（OpenAI 兼容 /chat/completions）。

支持 DeepSeek-Flash 原生多模态（``image_url`` 传入缩放后的 JPEG 截图）：
- ``multimodal=True``（默认）时，``complete_json(..., image=img)`` 自动附带截图，
  文本置于图片之前以最大化 DeepSeek Context Cache 命中率；
- ``thinking=False`` 时附 ``thinking={"type":"disabled"}``，实现 ~500ms 快速响应；
- 内置 ``usage_tracker`` 记录每次调用的 token 消耗、缓存命中与费用估算。
"""

from __future__ import annotations

import os
import time
from typing import Any, Optional

from .llm_base import LLMClient, encode_image_jpeg_b64, extract_json, http_post_json
from .usage import UsageTracker


class DeepSeekClient(LLMClient):
    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: str = "deepseek-flash",
        base_url: str = "https://api.deepseek.com",
        timeout: float = 30.0,
        env_key: Optional[str] = None,
        multimodal: bool = True,
        image_max_side: int = 768,
        image_detail: str = "high",
        usage_tracker: Optional[UsageTracker] = None,
    ) -> None:
        ek = env_key or "DEEPSEEK_API_KEY"
        self.api_key = api_key or os.environ.get(ek)
        if not self.api_key:
            raise RuntimeError(f"缺少 API key（环境变量 {ek}）")
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.multimodal = bool(multimodal)
        self.image_max_side = int(image_max_side)
        self.image_detail = str(image_detail or "auto")
        self.usage_tracker = usage_tracker if usage_tracker is not None else UsageTracker()

    def complete_json(
        self,
        system: str,
        user: str,
        *,
        thinking: bool = False,
        max_tokens: int = 512,
        temperature: float = 0.0,
        image: Any = None,
    ) -> dict:
        has_image = image is not None and self.multimodal
        if has_image:
            b64 = encode_image_jpeg_b64(image, max_long_side=self.image_max_side, quality=75)
            # 文本在前、图片在后：系统提示词与任务前缀保持稳定，最大化 DeepSeek 缓存命中率
            user_content: Any = [
                {"type": "text", "text": user},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{b64}",
                        "detail": self.image_detail,
                    },
                },
            ]
        else:
            user_content = user

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ],
            "response_format": {"type": "json_object"},
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if not thinking:
            payload["thinking"] = {"type": "disabled"}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        t0 = time.monotonic()
        resp = http_post_json(self.base_url, "/chat/completions", headers, payload, self.timeout)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        if self.usage_tracker is not None:
            self.usage_tracker.record_response(
                resp, fallback_model=self.model, has_image=has_image, elapsed_ms=elapsed_ms
            )
        msg = resp["choices"][0]["message"]
        content = msg.get("content")
        if isinstance(content, list):
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
        if not (content and str(content).strip()):
            content = msg.get("reasoning_content") or ""
        return extract_json(content)
