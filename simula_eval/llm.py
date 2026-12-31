from __future__ import annotations

import json
import random
import re
import time
from typing import Any, Protocol

import httpx


class ChatLLM(Protocol):
    model: str

    def complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str: ...


def extract_json(raw: str) -> Any:
    """Parse JSON from raw or markdown-fenced LLM output."""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE)
    candidate = fence.group(1).strip() if fence else text

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        for open_ch, close_ch in (("{", "}"), ("[", "]")):
            start = candidate.find(open_ch)
            end = candidate.rfind(close_ch)
            if start != -1 and end > start:
                try:
                    return json.loads(candidate[start : end + 1])
                except json.JSONDecodeError:
                    continue
        raise ValueError(f"Could not extract valid JSON from LLM output: {text[:240]}")


class OpenAICompatClient:
    """Minimal OpenAI-compatible client for NVIDIA NIM and Ollama with 429/5xx backoff."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "ollama",
        timeout: float = 120.0,
        max_retries: int = 5,
        min_backoff: float = 1.5,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.min_backoff = min_backoff

    def chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> tuple[str, float]:
        """Send chat completions request; return (content, latency_ms)."""
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(url, headers=headers, json=payload)

                if resp.status_code in (429, 500, 502, 503, 504):
                    retry_after = resp.headers.get("Retry-After")
                    wait = (
                        float(retry_after)
                        if retry_after and retry_after.replace(".", "", 1).isdigit()
                        else self.min_backoff * (2**attempt) + random.uniform(0.0, 0.5)
                    )
                    last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:240]}")
                    if attempt < self.max_retries:
                        time.sleep(wait)
                        continue
                    raise last_err

                resp.raise_for_status()
                data = resp.json()
                message = data["choices"][0]["message"]
                content = message.get("content")
                if not content:
                    reasoning = message.get("reasoning_content")
                    if reasoning and attempt == self.max_retries:
                        content = reasoning
                    else:
                        # Reasoning models can return content=None when max_tokens is too tight
                        payload["max_tokens"] = max(int(payload.get("max_tokens", 1024)) * 2, 1024)
                        last_err = RuntimeError("LLM returned empty/null content (likely exhausted max_tokens on reasoning)")
                        if attempt < self.max_retries:
                            time.sleep(self.min_backoff)
                            continue
                        content = ""
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return str(content), latency_ms
            except (httpx.RequestError, KeyError, IndexError) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(self.min_backoff * (2**attempt) + random.uniform(0.0, 0.5))
                    continue
                raise

        raise RuntimeError(f"LLM request failed after retries: {last_err}")

    def complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str:
        content, _ = self.chat(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return content

    def complete_json(
        self,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        parse_retries: int = 2,
    ) -> Any:
        prompt = user
        current_max_tokens = max_tokens
        last_err: Exception | None = None
        for _ in range(parse_retries + 1):
            raw = self.complete(
                system=system,
                user=prompt,
                temperature=temperature,
                max_tokens=current_max_tokens,
            )
            try:
                return extract_json(raw)
            except ValueError as exc:
                last_err = exc
                current_max_tokens = min(current_max_tokens * 2, 8192)
                prompt = (
                    f"{user}\n\nYour previous reply was truncated or not valid JSON. "
                    "Return ONLY concise valid JSON matching the schema."
                )
        raise ValueError(f"Failed to obtain valid JSON from {self.model}: {last_err}")
