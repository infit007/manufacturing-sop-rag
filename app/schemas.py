"""Pydantic v2 request, response, and LLM extraction schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """Single verified SOP/manual citation returned to the supervisor."""

    document: str
    doc_id: str
    revision: str
    page: int
    snippet: str
    rerank_score: float


class LLMExtraction(BaseModel):
    """Structured output target parsed from the LLM response."""

    answer: str
    safety_warning: bool = False
    critical_values: list[str] = Field(default_factory=list)
    escalation_needed: bool = False


class AskRequest(BaseModel):
    """Incoming query payload for POST /api/ask."""

    question: str
    include_superseded: bool = False
    department: str | None = None
    machine: str | None = None


class AskResponse(BaseModel):
    """Structured, calibrated response returned by POST /api/ask."""

    answer: str
    safety_warning: bool = False
    critical_values: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    escalation_needed: bool = False
    model_used: str
    prompt_version: str
    best_rerank_score: float = -99.0
    refused_pre_llm: bool = False
    fallback_used: bool = False
    provider_attempts: list[str] = Field(default_factory=list)
    trace_id: str = ""
    guardrail_triggered: list[str] = Field(default_factory=list)
    pii_redacted: bool = False


class TraceRecord(BaseModel):
    """Single request telemetry & audit record persisted in SQLite."""

    trace_id: str
    timestamp: str
    route: str
    query_redacted: str
    latency_ms: float
    retrieval_score: float
    guardrail_triggered: list[str] = Field(default_factory=list)
    model_used: str
    prompt_version: str
    tokens_est: int = 0
    estimated_cost: float = 0.0
    escalation_needed: bool = False
    status: str


class TracesResponse(BaseModel):
    """Response payload for GET /api/traces."""

    count: int
    traces: list[TraceRecord]
