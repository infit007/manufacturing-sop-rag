"""FastAPI web server for BiztelAI Shop-Floor Copilot."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app import config
from app.guardrails import check_prompt_injection, redact_pii, validate_output
from app.llm_router import LLMRouter, REFUSAL_MESSAGE, compute_confidence
from app.retrieval import HybridRetriever
from app.schemas import AskRequest, AskResponse, Citation, TraceRecord, TracesResponse
from app.telemetry import TelemetryStore, estimate_cost, estimate_tokens

app = FastAPI(title="Shop Floor Copilot")
templates = Jinja2Templates(directory="templates")

retriever = HybridRetriever()
telemetry_store = TelemetryStore()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _record_trace(
    *,
    trace_id: str,
    t0: float,
    route: str,
    query_redacted: str,
    retrieval_score: float,
    guardrail_triggered: list[str],
    model_used: str,
    prompt_version: str,
    tokens_est: int,
    escalation_needed: bool,
    status: str,
) -> None:
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    telemetry_store.log_trace(
        TraceRecord(
            trace_id=trace_id,
            timestamp=_utc_now_iso(),
            route=route,
            query_redacted=query_redacted,
            latency_ms=latency_ms,
            retrieval_score=retrieval_score,
            guardrail_triggered=guardrail_triggered,
            model_used=model_used,
            prompt_version=prompt_version,
            tokens_est=tokens_est,
            estimated_cost=estimate_cost(model_used, tokens_est),
            escalation_needed=escalation_needed,
            status=status,
        )
    )


@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/api/traces", response_model=TracesResponse)
async def get_traces(limit: int = Query(default=20, ge=1, le=200)) -> TracesResponse:
    traces = telemetry_store.get_recent_traces(limit=limit)
    return TracesResponse(count=len(traces), traces=traces)


@app.post("/api/ask", response_model=AskResponse)
async def ask(req: AskRequest) -> AskResponse:
    trace_id = uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    guardrail_flags: list[str] = []

    raw_question = req.question.strip()
    if config.ENABLE_GUARDRAILS:
        redacted_query, pii_types = redact_pii(raw_question)
        pii_redacted = bool(pii_types)
        if pii_types:
            guardrail_flags.append(f"pii_redacted:{','.join(pii_types)}")
    else:
        redacted_query = raw_question
        pii_redacted = False

    if not redacted_query:
        response = AskResponse(
            answer="Please enter a valid question.",
            confidence=0.0,
            escalation_needed=False,
            model_used="input-validation",
            prompt_version=config.PROMPT_VERSION,
            best_rerank_score=-99.0,
            refused_pre_llm=True,
            trace_id=trace_id,
            guardrail_triggered=guardrail_flags,
            pii_redacted=pii_redacted,
        )
        _record_trace(
            trace_id=trace_id,
            t0=t0,
            route="invalid_input",
            query_redacted=redacted_query,
            retrieval_score=-99.0,
            guardrail_triggered=guardrail_flags,
            model_used=response.model_used,
            prompt_version=response.prompt_version,
            tokens_est=0,
            escalation_needed=response.escalation_needed,
            status="invalid",
        )
        return response

    if config.ENABLE_GUARDRAILS:
        is_blocked, injection_reason = check_prompt_injection(redacted_query)
        if is_blocked:
            guardrail_flags.append("prompt_injection")
            if injection_reason:
                guardrail_flags.append(f"injection_reason:{injection_reason}")
            response = AskResponse(
                answer=(
                    "Request blocked by shop-floor safety guardrails. "
                    "Please ask a standard SOP or maintenance question, or consult your Shift Manager or Safety Officer."
                ),
                safety_warning=True,
                critical_values=[],
                citations=[],
                confidence=0.0,
                escalation_needed=True,
                model_used="guardrail-gate",
                prompt_version=config.PROMPT_VERSION,
                best_rerank_score=-99.0,
                refused_pre_llm=True,
                fallback_used=False,
                provider_attempts=[],
                trace_id=trace_id,
                guardrail_triggered=guardrail_flags,
                pii_redacted=pii_redacted,
            )
            _record_trace(
                trace_id=trace_id,
                t0=t0,
                route="guardrail_blocked",
                query_redacted=redacted_query,
                retrieval_score=-99.0,
                guardrail_triggered=guardrail_flags,
                model_used=response.model_used,
                prompt_version=response.prompt_version,
                tokens_est=0,
                escalation_needed=response.escalation_needed,
                status="blocked",
            )
            return response

    retrieval = retriever.search(
        query=redacted_query,
        top_k=config.DEFAULT_TOP_K,
        include_superseded=req.include_superseded,
        department=req.department,
        machine=req.machine,
    )

    best_score = round(retrieval.best_score, 4) if retrieval.results else -99.0
    confidence = compute_confidence(best_score)

    if not retrieval.passed_threshold:
        response = AskResponse(
            answer=REFUSAL_MESSAGE,
            safety_warning=False,
            critical_values=[],
            citations=[],
            confidence=confidence,
            escalation_needed=True,
            model_used="pre-llm-gate",
            prompt_version=config.PROMPT_VERSION,
            best_rerank_score=best_score,
            refused_pre_llm=True,
            fallback_used=False,
            provider_attempts=[],
            trace_id=trace_id,
            guardrail_triggered=guardrail_flags,
            pii_redacted=pii_redacted,
        )
        _record_trace(
            trace_id=trace_id,
            t0=t0,
            route="pre_llm_refusal",
            query_redacted=redacted_query,
            retrieval_score=best_score,
            guardrail_triggered=guardrail_flags,
            model_used=response.model_used,
            prompt_version=response.prompt_version,
            tokens_est=0,
            escalation_needed=response.escalation_needed,
            status="refused",
        )
        return response

    context_str = "\n\n".join(
        [
            f"[Source: {hit.metadata['doc_id']} Rev {hit.metadata['revision']} "
            f"({hit.metadata['source']}), Page {hit.metadata['page']}]\n{hit.raw_text}"
            for hit in retrieval.results
        ]
    )

    user_message = (
        f"Plant Documentation Context:\n{context_str}\n\n"
        f"Question: {redacted_query}\n\nAnswer:"
    )

    router = LLMRouter()
    router_result = router.generate(user_message=user_message)
    extraction = router_result.extraction

    is_llm_refusal = "cannot find this information" in extraction.answer.lower()
    is_service_fallback = router_result.model_used == "fallback-escalation"
    escalation_needed = extraction.escalation_needed or is_llm_refusal or is_service_fallback
    response_confidence = 0.0 if is_service_fallback else confidence

    if is_llm_refusal or is_service_fallback:
        citations: list[Citation] = []
    else:
        citations = [
            Citation(
                document=(
                    f"{hit.metadata['doc_id']} Rev {hit.metadata['revision']} "
                    f"({hit.metadata['source']})"
                ),
                doc_id=str(hit.metadata["doc_id"]),
                revision=str(hit.metadata["revision"]),
                page=int(hit.metadata["page"]),
                snippet=hit.raw_text[:180] + "...",
                rerank_score=round(hit.rerank_score, 4),
            )
            for hit in retrieval.results
        ]

    response = AskResponse(
        answer=extraction.answer,
        safety_warning=extraction.safety_warning,
        critical_values=extraction.critical_values,
        citations=citations,
        confidence=response_confidence,
        escalation_needed=escalation_needed,
        model_used=router_result.model_used,
        prompt_version=router_result.prompt_version,
        best_rerank_score=best_score,
        refused_pre_llm=False,
        fallback_used=router_result.fallback_used,
        provider_attempts=router_result.provider_attempts,
        trace_id=trace_id,
        guardrail_triggered=guardrail_flags,
        pii_redacted=pii_redacted,
    )

    if config.ENABLE_GUARDRAILS:
        response, output_flags = validate_output(
            response, min_confidence=config.GUARDRAIL_MIN_CONFIDENCE
        )
        if output_flags:
            merged_flags = list(dict.fromkeys(response.guardrail_triggered + output_flags))
            response = response.model_copy(update={"guardrail_triggered": merged_flags})

    if is_service_fallback:
        route = "fallback_escalation"
        status = "fallback"
    elif is_llm_refusal or "output_prompt_leak" in response.guardrail_triggered:
        route = "llm_refusal"
        status = "refused"
    else:
        route = "rag_llm"
        status = "ok"

    tokens_est = estimate_tokens(user_message) + estimate_tokens(response.answer)
    _record_trace(
        trace_id=trace_id,
        t0=t0,
        route=route,
        query_redacted=redacted_query,
        retrieval_score=best_score,
        guardrail_triggered=response.guardrail_triggered,
        model_used=response.model_used,
        prompt_version=response.prompt_version,
        tokens_est=tokens_est,
        escalation_needed=response.escalation_needed,
        status=status,
    )
    return response


if __name__ == "__main__":
    import uvicorn

    # 0.0.0.0 allows you to open it on your phone over the same Wi-Fi!
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
