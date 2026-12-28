"""Hybrid LLM router with retry, timeout, provider fallback, and JSON repair."""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from app import config
from app.schemas import LLMExtraction

REFUSAL_MESSAGE = (
    "I cannot find this information in the provided plant documents. "
    "Please consult your Shift Manager or Safety Officer."
)

SYSTEM_PROMPT = """You are a Shop Floor AI Assistant for Kaveri Precision Components.
Supervisors rely on you for quick, exact answers derived EXCLUSIVELY from the provided SOPs and manuals.

STRICT INSTRUCTIONS:
1. Base your answer ONLY on the provided context below.
2. Note on Document Revisions: If you see conflicting procedures (e.g. QC-SOP-014 Rev 03 vs Rev 04), ALWAYS follow the higher/latest revision (Rev 04 is the active version, Rev 03 is superseded).
3. Missing Information: If the question CANNOT be answered using the context provided below, you MUST set "answer" to EXACTLY:
   "I cannot find this information in the provided plant documents. Please consult your Shift Manager or Safety Officer."
   and set "escalation_needed": true.
4. Format: Be concise, clear, and action-oriented. Bold any critical numbers, pressures, torques, or part numbers.
5. Output ONLY a valid JSON object with keys:
   - "answer": string
   - "safety_warning": boolean (true if lockout/tagout, zero-energy, depressurize, PPE, or hazard warnings apply)
   - "critical_values": list of strings (e.g. ["110 Nm", "6-8%"])
   - "escalation_needed": boolean
"""

_SAFETY_KEYWORDS = (
    "lockout",
    "tagout",
    "loto",
    "zero energy",
    "zero-energy",
    "safety warning",
    "depressurize",
)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.DOTALL)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def compute_confidence(rerank_score: float) -> float:
    """Map a CrossEncoder rerank logit deterministically into [0.0, 1.0]."""
    if rerank_score <= -50.0:
        return 0.0
    if rerank_score >= 50.0:
        return 1.0
    prob = 1.0 / (1.0 + math.exp(-rerank_score))
    return round(max(0.0, min(1.0, prob)), 4)


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = _CODE_FENCE_RE.sub("", stripped).strip()
    return stripped


def _extract_outermost_json(text: str) -> str:
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _has_safety_signal(text: str) -> bool:
    lowered = text.lower()
    return any(kw in lowered for kw in _SAFETY_KEYWORDS)


def parse_llm_extraction(raw_text: str) -> tuple[LLMExtraction, bool]:
    """Parse and repair LLM output into a validated LLMExtraction.

    Returns (extraction, used_repair_fallback).
    """
    cleaned = _strip_code_fences(raw_text)
    candidate = _extract_outermost_json(cleaned)
    candidate = _TRAILING_COMMA_RE.sub(r"\1", candidate)

    try:
        payload = json.loads(candidate)
        if isinstance(payload, dict) and "answer" in payload:
            extraction = LLMExtraction.model_validate(payload)
            return extraction, False
    except Exception:
        pass

    fallback_text = cleaned.strip() or REFUSAL_MESSAGE
    is_refusal = "cannot find this information" in fallback_text.lower()
    extraction = LLMExtraction(
        answer=fallback_text,
        safety_warning=_has_safety_signal(fallback_text),
        critical_values=[],
        escalation_needed=is_refusal,
    )
    return extraction, True


@dataclass
class LLMRouterResult:
    """Result returned by LLMRouter.generate()."""

    extraction: LLMExtraction
    model_used: str
    prompt_version: str
    fallback_used: bool
    provider_attempts: list[str]
    repair_fallback_used: bool = False


class LLMRouter:
    """Routes chat completions across Ollama and OpenAI-compatible endpoints."""

    def __init__(
        self,
        provider: str | None = None,
        fallback_provider: str | None = None,
        ollama_base_url: str | None = None,
        ollama_model: str | None = None,
        ollama_keep_alive: str | None = None,
        openai_compat_base_url: str | None = None,
        openai_compat_api_key: str | None = None,
        openai_compat_model: str | None = None,
        timeout_seconds: float | None = None,
        max_retries: int | None = None,
        retry_backoff_seconds: float | None = None,
        prompt_version: str | None = None,
    ) -> None:
        self.provider = (
            provider if provider is not None else os.getenv("LLM_PROVIDER", config.LLM_PROVIDER)
        ).strip().lower()
        self.fallback_provider = (
            fallback_provider
            if fallback_provider is not None
            else os.getenv("LLM_FALLBACK_PROVIDER", config.LLM_FALLBACK_PROVIDER)
        ).strip().lower()
        self.ollama_base_url = (
            ollama_base_url
            if ollama_base_url is not None
            else os.getenv("OLLAMA_BASE_URL", config.OLLAMA_BASE_URL)
        ).rstrip("/")
        self.ollama_model = (
            ollama_model
            if ollama_model is not None
            else os.getenv("OLLAMA_MODEL", config.OLLAMA_MODEL)
        )
        self.ollama_keep_alive = (
            ollama_keep_alive
            if ollama_keep_alive is not None
            else os.getenv("OLLAMA_KEEP_ALIVE", config.OLLAMA_KEEP_ALIVE)
        )
        self.openai_compat_base_url = (
            openai_compat_base_url
            if openai_compat_base_url is not None
            else os.getenv("OPENAI_COMPAT_BASE_URL", config.OPENAI_COMPAT_BASE_URL)
        ).rstrip("/")
        self.openai_compat_api_key = (
            openai_compat_api_key
            if openai_compat_api_key is not None
            else os.getenv("OPENAI_COMPAT_API_KEY", config.OPENAI_COMPAT_API_KEY)
        )
        self.openai_compat_model = (
            openai_compat_model
            if openai_compat_model is not None
            else os.getenv("OPENAI_COMPAT_MODEL", config.OPENAI_COMPAT_MODEL)
        )
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else float(os.getenv("LLM_TIMEOUT_SECONDS", str(config.LLM_TIMEOUT_SECONDS)))
        )
        self.max_retries = (
            max_retries
            if max_retries is not None
            else int(os.getenv("LLM_MAX_RETRIES", str(config.LLM_MAX_RETRIES)))
        )
        self.retry_backoff_seconds = (
            retry_backoff_seconds
            if retry_backoff_seconds is not None
            else float(os.getenv("LLM_RETRY_BACKOFF_SECONDS", str(config.LLM_RETRY_BACKOFF_SECONDS)))
        )
        self.prompt_version = (
            prompt_version
            if prompt_version is not None
            else os.getenv("PROMPT_VERSION", config.PROMPT_VERSION)
        )

    def _is_provider_configured(self, provider_name: str) -> bool:
        if provider_name == "ollama":
            return bool(self.ollama_base_url and self.ollama_model)
        if provider_name == "openai_compat":
            return bool(self.openai_compat_base_url and self.openai_compat_model)
        return False

    def _provider_chain(self) -> list[str]:
        chain: list[str] = []
        if self._is_provider_configured(self.provider):
            chain.append(self.provider)
        if (
            self.fallback_provider
            and self.fallback_provider != self.provider
            and self._is_provider_configured(self.fallback_provider)
        ):
            chain.append(self.fallback_provider)
        return chain

    def _call_ollama(self, client: httpx.Client, messages: list[dict[str, str]]) -> tuple[str, str]:
        url = f"{self.ollama_base_url}/api/chat"
        payload: dict[str, Any] = {
            "model": self.ollama_model,
            "messages": messages,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0},
        }
        if self.ollama_keep_alive:
            payload["keep_alive"] = self.ollama_keep_alive
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
        content = data["message"]["content"]
        return content, f"ollama/{self.ollama_model}"

    def _call_openai_compat(
        self, client: httpx.Client, messages: list[dict[str, str]]
    ) -> tuple[str, str]:
        url = f"{self.openai_compat_base_url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.openai_compat_api_key:
            headers["Authorization"] = f"Bearer {self.openai_compat_api_key}"
        payload: dict[str, Any] = {
            "model": self.openai_compat_model,
            "messages": messages,
            "temperature": 0.0,
        }
        resp = client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        return content, f"openai_compat/{self.openai_compat_model}"

    def _invoke_with_retries(
        self,
        client: httpx.Client,
        provider_name: str,
        messages: list[dict[str, str]],
        attempts_log: list[str],
    ) -> tuple[str, str]:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            attempt_tag = f"{provider_name}:attempt-{attempt + 1}"
            attempts_log.append(attempt_tag)
            try:
                if provider_name == "ollama":
                    return self._call_ollama(client, messages)
                if provider_name == "openai_compat":
                    return self._call_openai_compat(client, messages)
                raise ValueError(f"Unsupported provider: {provider_name}")
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                status = exc.response.status_code
                if status not in _RETRYABLE_STATUS_CODES or attempt >= self.max_retries:
                    raise
            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    raise
            except Exception as exc:
                last_exc = exc
                raise

            sleep_for = self.retry_backoff_seconds * (2**attempt)
            if sleep_for > 0:
                time.sleep(sleep_for)

        assert last_exc is not None
        raise last_exc

    def generate(self, user_message: str, system_prompt: str = SYSTEM_PROMPT) -> LLMRouterResult:
        """Generate structured LLM output with retries and safe fallback escalation."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        attempts_log: list[str] = []
        chain = self._provider_chain()

        with httpx.Client(timeout=self.timeout_seconds) as client:
            for idx, provider_name in enumerate(chain):
                try:
                    raw_text, model_used = self._invoke_with_retries(
                        client, provider_name, messages, attempts_log
                    )
                    extraction, repair_used = parse_llm_extraction(raw_text)
                    return LLMRouterResult(
                        extraction=extraction,
                        model_used=model_used,
                        prompt_version=self.prompt_version,
                        fallback_used=(idx > 0),
                        provider_attempts=attempts_log,
                        repair_fallback_used=repair_used,
                    )
                except Exception:
                    continue

        escalation_extraction = LLMExtraction(
            answer=(
                "Local AI service is currently unavailable after retries. "
                "Please consult your Shift Manager or Safety Officer, or check the physical SOP binder."
            ),
            safety_warning=False,
            critical_values=[],
            escalation_needed=True,
        )
        return LLMRouterResult(
            extraction=escalation_extraction,
            model_used="fallback-escalation",
            prompt_version=self.prompt_version,
            fallback_used=True,
            provider_attempts=attempts_log,
            repair_fallback_used=False,
        )
