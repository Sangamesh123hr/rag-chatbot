"""
Async DeepSeek API Client
"""

import httpx
import time
from typing import Optional, Dict
from dataclasses import dataclass


@dataclass
class ModelResponse:
    """Response from DeepSeek API."""

    content: str
    reasoning: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0
    cost_usd: float = 0
    error: Optional[str] = None


class DeepSeekAsyncClient:
    """Async client for DeepSeek API."""

    def __init__(self, base_url: str, api_key: str, timeout: int = 120):
        self.base_url = base_url
        self.api_key = api_key
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self):
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(self.timeout),
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self._client:
            await self._client.aclose()

    async def chat(
        self,
        model: str,
        messages: list,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> ModelResponse:
        """Send chat completion request."""
        start_time = time.time()

        # Build messages
        all_messages = []
        if system_prompt:
            all_messages.append({"role": "system", "content": system_prompt})
        all_messages.extend(messages)

        payload = {
            "model": model,
            "messages": all_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }

        try:
            response = await self._client.post("/chat/completions", json=payload)
            response.raise_for_status()
            data = response.json()

            latency_ms = (time.time() - start_time) * 1000

            choice = data["choices"][0]
            message = choice["message"]

            # Extract reasoning for R1
            reasoning = None
            if model == "deepseek-reasoner":
                reasoning = message.get("reasoning_content")

            content = message["content"]

            # Token usage
            usage = data.get("usage", {})
            input_tokens = usage.get("prompt_tokens", 0)
            output_tokens = usage.get("completion_tokens", 0)

            # Calculate cost (DeepSeek 2026 pricing)
            if model == "deepseek-chat":
                cost = (input_tokens / 1_000_000) * 0.27 + (
                    output_tokens / 1_000_000
                ) * 1.10
            else:  # deepseek-reasoner
                cost = (input_tokens / 1_000_000) * 0.55 + (
                    output_tokens / 1_000_000
                ) * 2.19

            return ModelResponse(
                content=content,
                reasoning=reasoning,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency_ms,
                cost_usd=cost,
            )

        except httpx.HTTPStatusError as e:
            return ModelResponse(
                content="",
                error=f"HTTP {e.response.status_code}: {e.response.text[:200]}",
                latency_ms=(time.time() - start_time) * 1000,
            )
        except Exception as e:
            return ModelResponse(
                content="",
                error=str(e),
                latency_ms=(time.time() - start_time) * 1000,
            )
