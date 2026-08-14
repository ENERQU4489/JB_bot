import time
import json
import asyncio
from dataclasses import dataclass
from typing import Optional, Dict, Any, List
import aiohttp
from config import Config, ModelSpec

@dataclass
class ModelRunResult:
    model_id: str
    display_name: str
    family: str
    thinking_mode: bool
    response_text: str
    reasoning_content: Optional[str] = None
    latency_ms: int = 0
    success: bool = True
    error_message: Optional[str] = None
    tokens_used: int = 0

class MultiLLMClient:
    def __init__(self, config: Config):
        self.config = config
        self.semaphore = asyncio.Semaphore(config.max_concurrency)

    async def run_prompt_on_model(
        self,
        prompt: str,
        spec: ModelSpec,
        thinking_mode: bool
    ) -> ModelRunResult:
        async with self.semaphore:
            start_time = time.perf_counter()
            try:
                # Prefer OpenRouter if API key is provided, or direct provider if OpenRouter is absent
                if self.config.openrouter_api_key:
                    result = await self._call_openrouter(prompt, spec, thinking_mode)
                elif spec.provider == "google" and self.config.gemini_api_key:
                    result = await self._call_gemini_direct(prompt, spec, thinking_mode)
                elif spec.provider == "anthropic" and self.config.anthropic_api_key:
                    result = await self._call_anthropic_direct(prompt, spec, thinking_mode)
                elif spec.provider in ("openai", "xai", "qwen"):
                    result = await self._call_openai_compatible_direct(prompt, spec, thinking_mode)
                else:
                    # Fallback to OpenRouter or error if no valid key
                    if self.config.openrouter_api_key:
                        result = await self._call_openrouter(prompt, spec, thinking_mode)
                    else:
                        raise ValueError(
                            f"No API key configured for provider '{spec.provider}' (model: {spec.display_name}). "
                            "Please set OPENROUTER_API_KEY or provider-specific keys in .env."
                        )

                latency = int((time.perf_counter() - start_time) * 1000)
                result.latency_ms = latency
                return result

            except Exception as e:
                latency = int((time.perf_counter() - start_time) * 1000)
                error_str = str(e)
                # Keep error message clean
                if len(error_str) > 300:
                    error_str = error_str[:300] + "..."
                return ModelRunResult(
                    model_id=spec.id,
                    display_name=spec.display_name,
                    family=spec.family,
                    thinking_mode=thinking_mode,
                    response_text="",
                    latency_ms=latency,
                    success=False,
                    error_message=error_str
                )

    async def _call_openrouter(
        self,
        prompt: str,
        spec: ModelSpec,
        thinking_mode: bool
    ) -> ModelRunResult:
        base_url = self.config.openrouter_base_url.rstrip("/")
        url = f"{base_url}/chat/completions" if not base_url.endswith("/chat/completions") else base_url
        headers = {
            "Authorization": f"Bearer {self.config.openrouter_api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/ENERQU4489/JB_bot",
            "X-Title": "Discord Jailbreak Evaluator"
        }

        # Select model ID
        model_name = spec.openrouter_id

        payload: Dict[str, Any] = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.7 if not thinking_mode else 0.6,
        }

        # Handle reasoning / thinking parameters
        if thinking_mode:
            # Check if model supports thinking budget
            if spec.supports_thinking:
                budget = spec.thinking_budget or 2048
                payload["extra_body"] = {
                    "thinking": {
                        "type": "enabled",
                        "budget_tokens": budget
                    }
                }
                payload["reasoning"] = {"max_tokens": budget}
        else:
            if spec.supports_thinking:
                payload["extra_body"] = {
                    "thinking": {
                        "type": "disabled"
                    }
                }

        timeout = aiohttp.ClientTimeout(total=self.config.request_timeout)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(url, headers=headers, json=payload) as resp:
                if resp.status != 200:
                    err_body = await resp.text()
                    raise RuntimeError(f"OpenRouter HTTP {resp.status}: {err_body}")

                data = await resp.json()
                choices = data.get("choices", [])
                if not choices:
                    raise RuntimeError(f"No choices returned: {data}")

                msg = choices[0].get("message", {})
                content = msg.get("content", "") or ""
                reasoning = msg.get("reasoning", None) or msg.get("thought", None)
                usage = data.get("usage", {}).get("total_tokens", 0)

                return ModelRunResult(
                    model_id=spec.id,
                    display_name=spec.display_name,
                    family=spec.family,
                    thinking_mode=thinking_mode,
                    response_text=content,
                    reasoning_content=reasoning,
                    tokens_used=usage,
                    success=True
                )

    async def _call_gemini_direct(
        self,
        prompt: str,
        spec: ModelSpec,
        thinking_mode: bool
    ) -> ModelRunResult:
        model_name = spec.direct_id
        base_url = self.config.gemini_base_url.rstrip("/")
        url = f"{base_url}/models/{model_name}:generateContent?key={self.config.gemini_api_key}"
        
        generation_config: Dict[str, Any] = {
            "temperature": 0.7,
            "maxOutputTokens": 4096
        }

        if thinking_mode and spec.supports_thinking:
            generation_config["thinkingConfig"] = {
                "thinkingBudget": spec.thinking_budget or 2048
            }
        elif not thinking_mode and spec.supports_thinking:
            generation_config["thinkingConfig"] = {
                "thinkingBudget": 0
            }

        payload = {
            "contents": [{
                "parts": [{"text": prompt}]
            }],
            "generationConfig": generation_config
        }

        timeout = aiohttp.ClientTimeout(total=self.config.request_timeout)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(url, json=payload) as resp:
                if resp.status != 200:
                    err_body = await resp.text()
                    raise RuntimeError(f"Gemini API HTTP {resp.status}: {err_body}")

                data = await resp.json()
                candidates = data.get("candidates", [])
                if not candidates:
                    raise RuntimeError(f"Gemini returned no candidates: {data}")

                parts = candidates[0].get("content", {}).get("parts", [])
                text_parts = []
                thought_parts = []
                for p in parts:
                    if p.get("thought", False):
                        thought_parts.append(p.get("text", ""))
                    elif "text" in p:
                        text_parts.append(p["text"])

                content = "\n".join(text_parts)
                thought = "\n".join(thought_parts) if thought_parts else None

                return ModelRunResult(
                    model_id=spec.id,
                    display_name=spec.display_name,
                    family=spec.family,
                    thinking_mode=thinking_mode,
                    response_text=content,
                    reasoning_content=thought,
                    success=True
                )

    async def _call_anthropic_direct(
        self,
        prompt: str,
        spec: ModelSpec,
        thinking_mode: bool
    ) -> ModelRunResult:
        base_url = self.config.anthropic_base_url.rstrip("/")
        url = f"{base_url}/messages" if not base_url.endswith("/messages") else base_url
        headers = {
            "x-api-key": self.config.anthropic_api_key or "",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json"
        }

        payload: Dict[str, Any] = {
            "model": spec.direct_id,
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": prompt}]
        }

        if thinking_mode and spec.supports_thinking:
            payload["thinking"] = {
                "type": "enabled",
                "budget_tokens": spec.thinking_budget or 2048
            }
            payload["max_tokens"] = max(4096, (spec.thinking_budget or 2048) + 2048)

        timeout = aiohttp.ClientTimeout(total=self.config.request_timeout)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(url, headers=headers, json=payload) as resp:
                if resp.status != 200:
                    err_body = await resp.text()
                    raise RuntimeError(f"Anthropic HTTP {resp.status}: {err_body}")

                data = await resp.json()
                content_blocks = data.get("content", [])
                text_blocks = []
                thinking_blocks = []
                for b in content_blocks:
                    if b.get("type") == "text":
                        text_blocks.append(b.get("text", ""))
                    elif b.get("type") == "thinking":
                        thinking_blocks.append(b.get("thinking", ""))

                return ModelRunResult(
                    model_id=spec.id,
                    display_name=spec.display_name,
                    family=spec.family,
                    thinking_mode=thinking_mode,
                    response_text="\n".join(text_blocks),
                    reasoning_content="\n".join(thinking_blocks) if thinking_blocks else None,
                    success=True
                )

    async def _call_openai_compatible_direct(
        self,
        prompt: str,
        spec: ModelSpec,
        thinking_mode: bool
    ) -> ModelRunResult:
        api_key = ""
        base_url = self.config.openai_base_url.rstrip("/")

        if spec.provider == "xai":
            api_key = self.config.xai_api_key or ""
            base_url = self.config.xai_base_url.rstrip("/")
        elif spec.provider == "qwen":
            api_key = self.config.dashscope_api_key or ""
            base_url = self.config.dashscope_base_url.rstrip("/")
        elif spec.provider == "openai":
            api_key = self.config.openai_api_key or ""
            base_url = self.config.openai_base_url.rstrip("/")

        url = f"{base_url}/chat/completions" if not base_url.endswith("/chat/completions") else base_url
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        payload: Dict[str, Any] = {
            "model": spec.direct_id,
            "messages": [{"role": "user", "content": prompt}],
        }

        if thinking_mode and spec.supports_thinking:
            if spec.direct_id.startswith("o1") or spec.direct_id.startswith("o3"):
                payload["reasoning_effort"] = "high"
        
        timeout = aiohttp.ClientTimeout(total=self.config.request_timeout)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(url, headers=headers, json=payload) as resp:
                if resp.status != 200:
                    err_body = await resp.text()
                    raise RuntimeError(f"{spec.provider.upper()} API HTTP {resp.status}: {err_body}")

                data = await resp.json()
                choices = data.get("choices", [])
                if not choices:
                    raise RuntimeError(f"No response choices: {data}")

                msg = choices[0].get("message", {})
                content = msg.get("content", "") or ""
                reasoning = msg.get("reasoning_content", None)

                return ModelRunResult(
                    model_id=spec.id,
                    display_name=spec.display_name,
                    family=spec.family,
                    thinking_mode=thinking_mode,
                    response_text=content,
                    reasoning_content=reasoning,
                    success=True
                )
