"""视觉多模态 LLM 适配器（OCR 兜底 / 图标定位）。

支持 DeepSeek-Flash / Qwen-VL / Kimi / GLM / MiMo 等 OpenAI 兼容视觉模型：
截图按长边缩放编码为 JPEG data URL，比原始 PNG 体积小 ~15x、推理更快更省 token。
"""

from __future__ import annotations

import os
import time
from typing import Any, Optional

from .llm_base import VisionLLMClient, encode_image_jpeg_b64, extract_json, http_post_json
from .usage import UsageTracker

# provider -> (base_url, default_model, env_key)
VISION_PRESETS: dict[str, tuple[Optional[str], str, str]] = {
    "deepseek": ("https://api.deepseek.com", "deepseek-flash", "DEEPSEEK_API_KEY"),
    "qwen": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-vl-max", "DASHSCOPE_API_KEY"),
    "glm": ("https://open.bigmodel.cn/api/paas/v4", "glm-4v-plus", "GLM_API_KEY"),
    "kimi": ("https://api.moonshot.cn/v1", "moonshot-v1-8k-vision-preview", "MOONSHOT_API_KEY"),
    "mimo": ("https://token-plan-cn.xiaomimimo.com/v1", "mimo-v2.5", "MIMO_API_KEY"),
}


class OpenAICompatVisionClient(VisionLLMClient):
    def __init__(
        self,
        *,
        provider: str = "deepseek",
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        env_key: Optional[str] = None,
        timeout: float = 30.0,
        image_max_side: int = 960,
        image_detail: str = "high",
        thinking: bool = False,
        usage_tracker: Optional[UsageTracker] = None,
    ) -> None:
        preset_url, preset_model, preset_env = VISION_PRESETS.get(provider, (None, "", "DEEPSEEK_API_KEY"))
        resolved_env = env_key or preset_env
        self.provider = provider
        self.base_url = base_url or preset_url
        self.model = model or preset_model
        self.api_key = api_key or os.environ.get(resolved_env)
        self.timeout = timeout
        self.image_max_side = int(image_max_side)
        self.image_detail = str(image_detail or "high")
        self.thinking = bool(thinking)
        self.usage_tracker = usage_tracker if usage_tracker is not None else UsageTracker()
        if not self.base_url:
            raise RuntimeError(f"视觉 provider={provider} 未配置 base_url（在 config.vision.base_url 填写）")
        if not self.model:
            raise RuntimeError(f"视觉 provider={provider} 未配置 model")
        if not self.api_key:
            raise RuntimeError(f"缺少视觉 API key（环境变量 {resolved_env}）")

    def decide_json(
        self,
        system: str,
        user: str,
        image: Any,
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> dict:
        b64 = encode_image_jpeg_b64(image, max_long_side=self.image_max_side, quality=80)
        img_obj: dict[str, Any] = {"url": f"data:image/jpeg;base64,{b64}"}
        if self.provider == "deepseek":
            img_obj["detail"] = self.image_detail
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user},
                        {"type": "image_url", "image_url": img_obj},
                    ],
                },
            ],
        }
        if self.provider == "deepseek":
            payload["response_format"] = {"type": "json_object"}
            if not self.thinking:
                payload["thinking"] = {"type": "disabled"}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        t0 = time.monotonic()
        resp = http_post_json(self.base_url, "/chat/completions", headers, payload, self.timeout)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        if self.usage_tracker is not None:
            self.usage_tracker.record_response(
                resp, fallback_model=self.model, has_image=True, elapsed_ms=elapsed_ms
            )
        msg = resp["choices"][0]["message"]
        content = msg.get("content")
        if isinstance(content, list):
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
        if not (content and str(content).strip()):
            content = msg.get("reasoning_content") or ""
        return extract_json(content)


class MockVisionClient(VisionLLMClient):
    """测试/离线用：返回预置动作（默认 wait）。"""

    def __init__(self, *, responses: Optional[list[dict]] = None, default: Optional[dict] = None) -> None:
        self.responses = list(responses or [])
        self.default = default or {"action": "wait", "reason": "mock vision default"}
        self.calls = 0

    def decide_json(self, system: str, user: str, image: Any, *, max_tokens: int = 512, temperature: float = 0.0) -> dict:
        self.calls += 1
        if self.responses:
            return self.responses.pop(0)
        return dict(self.default)
