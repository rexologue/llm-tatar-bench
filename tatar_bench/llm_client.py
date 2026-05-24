from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class LLMResult:
    text: str
    latency_s: float
    usage: dict[str, Any] | None
    raw: dict[str, Any] | None
    error: str | None = None


class OpenAICompatibleClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None,
        payload_defaults: dict[str, Any],
        timeout_s: float = 180.0,
        connect_timeout_s: float = 20.0,
        max_retries: int = 2,
        retry_backoff_s: float = 1.5,
        concurrency: int = 4,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.payload_defaults = payload_defaults or {}
        self.max_retries = max_retries
        self.retry_backoff_s = retry_backoff_s
        self.semaphore = asyncio.Semaphore(concurrency)
        self.timeout = httpx.Timeout(timeout_s, connect=connect_timeout_s)

    async def chat(self, messages: list[dict[str, str]]) -> LLMResult:
        async with self.semaphore:
            return await self._chat_with_retries(messages)

    async def _chat_with_retries(self, messages: list[dict[str, str]]) -> LLMResult:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "messages": messages,
            **self.payload_defaults,
        }

        last_error: str | None = None
        for attempt in range(self.max_retries + 1):
            start = time.perf_counter()
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    resp = await client.post(
                        f"{self.base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                latency = time.perf_counter() - start
                if resp.status_code >= 400:
                    last_error = f"HTTP {resp.status_code}: {resp.text[:1000]}"
                    raise RuntimeError(last_error)

                data = resp.json()
                choice = data.get("choices", [{}])[0]
                msg = choice.get("message") or {}
                text = msg.get("content") or ""
                return LLMResult(
                    text=text,
                    latency_s=latency,
                    usage=data.get("usage"),
                    raw=data,
                    error=None,
                )
            except Exception as exc:
                last_error = str(exc)
                if attempt < self.max_retries:
                    await asyncio.sleep(self.retry_backoff_s * (attempt + 1))
                    continue
                return LLMResult(
                    text="",
                    latency_s=time.perf_counter() - start,
                    usage=None,
                    raw=None,
                    error=last_error,
                )

        return LLMResult(text="", latency_s=0.0, usage=None, raw=None, error=last_error)
