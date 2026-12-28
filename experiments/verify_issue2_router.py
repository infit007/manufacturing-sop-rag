"""Verification suite for Issue #2: Hybrid LLM Router, JSON repair & AskResponse."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.llm_router import LLMRouter, compute_confidence, parse_llm_extraction  # noqa: E402
from app.schemas import AskResponse  # noqa: E402
import main as app_main  # noqa: E402


def test_json_repair() -> None:
    print("1) Testing JSON repair & validation...")

    # a) Markdown fenced JSON
    fenced = '```json\n{"answer": "Use **110 Nm**.", "safety_warning": false, "critical_values": ["110 Nm"], "escalation_needed": false}\n```'
    ext, repaired = parse_llm_extraction(fenced)
    assert not repaired and ext.answer == "Use **110 Nm**." and ext.critical_values == ["110 Nm"]

    # b) Prose-wrapped JSON
    prose = 'Here is the extracted answer:\n{"answer": "Check coolant 6-8%.", "safety_warning": false, "critical_values": ["6-8%"], "escalation_needed": false}\nHope that helps.'
    ext, repaired = parse_llm_extraction(prose)
    assert not repaired and ext.critical_values == ["6-8%"]

    # c) Trailing comma JSON
    trailing = '{"answer": "13 samples.", "safety_warning": false, "critical_values": ["13",], "escalation_needed": false,}'
    ext, repaired = parse_llm_extraction(trailing)
    assert not repaired and ext.critical_values == ["13"]

    # d) Broken plain text fallback with LOTO safety keyword heuristic
    broken = "Always apply Lockout/Tagout (LOTO) and verify zero energy before servicing."
    ext, repaired = parse_llm_extraction(broken)
    assert repaired and ext.safety_warning is True and "Lockout/Tagout" in ext.answer

    # e) Confidence calibration sanity check
    assert 0.85 < compute_confidence(2.067) < 0.92
    assert compute_confidence(-99.0) == 0.0
    print("   PASS: JSON repair (fenced, prose, trailing-comma, broken-text) + confidence.")


def test_retry_and_fallback_escalation() -> None:
    print("2) Testing retry + connection failure -> fallback-escalation...")
    router = LLMRouter(
        provider="ollama",
        fallback_provider="",
        ollama_base_url="http://127.0.0.1:19999",
        ollama_model="llama3.2:1b",
        timeout_seconds=0.5,
        max_retries=2,
        retry_backoff_seconds=0.05,
    )
    res = router.generate("What is the chuck torque?")
    assert res.model_used == "fallback-escalation"
    assert res.fallback_used is True
    assert res.extraction.escalation_needed is True
    assert res.extraction.safety_warning is False
    assert len(res.provider_attempts) == 3  # 1 initial + 2 retries
    print(f"   PASS: Retried {len(res.provider_attempts)} times -> {res.model_used} ({res.provider_attempts}).")


def test_openai_compat_provider_switch() -> None:
    print("3) Testing openai_compat provider switch via env + mocked httpx...")

    def fake_post(self: httpx.Client, url: str, **kwargs: object) -> httpx.Response:
        assert url == "https://mock.example.com/v1/chat/completions"
        req = httpx.Request("POST", url)
        body = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "answer": "Maintain coolant concentration at **6-8%**.",
                                "safety_warning": False,
                                "critical_values": ["6-8%"],
                                "escalation_needed": False,
                            }
                        )
                    }
                }
            ]
        }
        return httpx.Response(200, json=body, request=req)

    env_overrides = {
        "LLM_PROVIDER": "openai_compat",
        "LLM_FALLBACK_PROVIDER": "",
        "OPENAI_COMPAT_BASE_URL": "https://mock.example.com/v1",
        "OPENAI_COMPAT_API_KEY": "test-key",
        "OPENAI_COMPAT_MODEL": "gemini-2.0-flash",
    }
    with patch.dict(os.environ, env_overrides), patch.object(httpx.Client, "post", fake_post):
        router = LLMRouter()
        res = router.generate("Coolant concentration?")
        assert res.model_used == "openai_compat/gemini-2.0-flash"
        assert res.fallback_used is False
        assert res.extraction.critical_values == ["6-8%"]
    print(f"   PASS: Switched to {res.model_used} with zero code edits.")


def test_fastapi_testclient() -> None:
    print("4) Testing FastAPI TestClient smoke checks (HF_HUB_OFFLINE=1)...")
    client = TestClient(app_main.app)

    # a) GET /
    home_res = client.get("/")
    assert home_res.status_code == 200
    assert "data.citations" in home_res.text

    # b) OOD query -> pre-LLM gate
    ood_res = client.post(
        "/api/ask",
        json={"question": "What is the travel meal expense reimbursement limit for supervisors?"},
    )
    assert ood_res.status_code == 200
    ood_parsed = AskResponse.model_validate(ood_res.json())
    assert ood_parsed.refused_pre_llm is True
    assert ood_parsed.escalation_needed is True
    assert ood_parsed.citations == []
    assert ood_parsed.model_used == "pre-llm-gate"

    # c) Simulated stopped Ollama on in-domain query -> HTTP 200 fallback-escalation
    with patch.dict(
        os.environ,
        {
            "LLM_PROVIDER": "ollama",
            "LLM_FALLBACK_PROVIDER": "",
            "OLLAMA_BASE_URL": "http://127.0.0.1:19999",
            "LLM_TIMEOUT_SECONDS": "0.5",
            "LLM_MAX_RETRIES": "1",
            "LLM_RETRY_BACKOFF_SECONDS": "0.05",
        },
    ):
        down_res = client.post(
            "/api/ask",
            json={"question": "What is the recommended coolant concentration for the TX-200 CNC turning centre?"},
        )
        assert down_res.status_code == 200
        down_parsed = AskResponse.model_validate(down_res.json())
        assert down_parsed.fallback_used is True
        assert down_parsed.escalation_needed is True
        assert down_parsed.model_used == "fallback-escalation"
        assert down_parsed.confidence == 0.0
        assert down_parsed.best_rerank_score > 0.0
        assert down_parsed.citations == []
        assert len(down_parsed.provider_attempts) == 2

    print("   PASS: GET /, OOD pre-LLM refusal, and stopped-Ollama HTTP 200 fallback-escalation.")


def test_live_ollama_optional() -> None:
    print("5) Checking local Ollama availability for optional live in-domain query...")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    try:
        ping = httpx.get(f"{base_url}/api/tags", timeout=2.0)
        if ping.status_code != 200:
            print(f"   SKIP: Ollama returned HTTP {ping.status_code}.")
            return
    except Exception as exc:
        print(f"   SKIP: Local Ollama not reachable ({exc}).")
        return

    client = TestClient(app_main.app)
    res = client.post(
        "/api/ask",
        json={"question": "What is the recommended coolant concentration for the TX-200 CNC turning centre?"},
    )
    assert res.status_code == 200
    parsed = AskResponse.model_validate(res.json())
    print("   LIVE OLLAMA RESPONSE:")
    print(json.dumps(parsed.model_dump(), indent=2))


if __name__ == "__main__":
    test_json_repair()
    test_retry_and_fallback_escalation()
    test_openai_compat_provider_switch()
    test_fastapi_testclient()
    test_live_ollama_optional()
    print("\nALL ISSUE #2 VERIFICATION CHECKS PASSED.")
