"""Dual-API OpenAI-compatible client with DeepSeek V4.1 Flash reasoning_content replay."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

from src.config import APIConfig, load_api_config


def extract_reasoning_content(message: Any) -> Optional[str]:
    """Safely extract DeepSeek reasoning_content from an OpenAI SDK message object."""
    rc = getattr(message, "reasoning_content", None)
    if rc is None and hasattr(message, "model_extra") and isinstance(message.model_extra, dict):
        # Tongji AGI (vLLM) exposes the thinking trace as `reasoning`;
        # DeepSeek official API uses `reasoning_content`.
        rc = message.model_extra.get("reasoning_content") or message.model_extra.get("reasoning")
    return rc


def message_to_history_dict(message: Any) -> Dict[str, Any]:
    """
    Convert an OpenAI SDK ChatCompletionMessage into a plain dict for multi-turn replay.
    CRITICAL for DeepSeek V4.1 Flash thinking mode: preserves `reasoning_content` verbatim
    alongside `tool_calls` so subsequent turns never trigger HTTP 400 Bad Request.
    """
    record: Dict[str, Any] = {
        "role": "assistant",
        "content": message.content if message.content is not None else "",
    }
    rc = extract_reasoning_content(message)
    if rc is not None:
        record["reasoning_content"] = rc

    if getattr(message, "tool_calls", None):
        record["tool_calls"] = [
            {
                "id": tc.id,
                "type": tc.type,
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in message.tool_calls
        ]
    return record


class DualAPIClient:
    """Wrapper over OpenAI SDK supporting Tongji AGI & DeepSeek Official endpoints."""

    def __init__(self, config: Optional[APIConfig] = None, provider_override: Optional[str] = None) -> None:
        self.config = config or load_api_config(provider_override=provider_override)
        if not self.config.api_key or self.config.api_key.startswith("REPLACE_WITH"):
            raise ValueError(
                f"Missing valid API key for provider '{self.config.provider}'. "
                "Please fill your key in E:\\MSagent\\.env."
            )
        if self.config.reasoning_effort != "max":
            raise ValueError("SpecDetective requires max reasoning effort")
        # The SDK retries transient failures only. Never drop reasoning controls on a 400.
        self.client = OpenAI(
            api_key=self.config.api_key, base_url=self.config.base_url,
            timeout=self.config.timeout, max_retries=1,
        )

    def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        """Use DeepSeek thinking mode on every request, including the submission turn."""
        if tool_choice not in (None, "auto"):
            raise ValueError("Thinking mode only supports automatic function selection here")
        kwargs = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": self.config.max_tokens,
            "reasoning_effort": "max",
            "extra_body": {"thinking": {"type": "enabled"}},
        }
        if tools:
            kwargs.update(tools=tools, tool_choice="auto")
        started = time.perf_counter()
        response = self.client.chat.completions.create(**kwargs)
        usage = getattr(response, "usage", None)
        stats = {
            name: int(getattr(usage, name, 0) or 0)
            for name in ("prompt_tokens", "completion_tokens", "total_tokens")
        }
        stats["latency_sec"] = round(time.perf_counter() - started, 3)
        stats["reasoning_tokens"] = getattr(getattr(usage, "completion_tokens_details", None),
                                             "reasoning_tokens", None)
        return response, stats
