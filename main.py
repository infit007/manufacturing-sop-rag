"""FastAPI web server for BiztelAI Shop-Floor Copilot."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.config import DEFAULT_TOP_K, PROMPT_VERSION
from app.llm_router import LLMRouter, REFUSAL_MESSAGE, compute_confidence
from app.retrieval import HybridRetriever
from app.schemas import AskRequest, AskResponse, Citation

app = FastAPI(title="Shop Floor Copilot")
templates = Jinja2Templates(directory="templates")

retriever = HybridRetriever()


@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/api/ask", response_model=AskResponse)
async def ask(req: AskRequest) -> AskResponse:
    query = req.question.strip()
    if not query:
        return AskResponse(
            answer="Please enter a valid question.",
            confidence=0.0,
            escalation_needed=False,
            model_used="input-validation",
            prompt_version=PROMPT_VERSION,
            best_rerank_score=-99.0,
            refused_pre_llm=True,
        )

    retrieval = retriever.search(
        query=query,
        top_k=DEFAULT_TOP_K,
        include_superseded=req.include_superseded,
        department=req.department,
        machine=req.machine,
    )

    best_score = round(retrieval.best_score, 4) if retrieval.results else -99.0
    confidence = compute_confidence(best_score)

    if not retrieval.passed_threshold:
        return AskResponse(
            answer=REFUSAL_MESSAGE,
            safety_warning=False,
            critical_values=[],
            citations=[],
            confidence=confidence,
            escalation_needed=True,
            model_used="pre-llm-gate",
            prompt_version=PROMPT_VERSION,
            best_rerank_score=best_score,
            refused_pre_llm=True,
            fallback_used=False,
            provider_attempts=[],
        )

    context_str = "\n\n".join(
        [
            f"[Source: {hit.metadata['doc_id']} Rev {hit.metadata['revision']} "
            f"({hit.metadata['source']}), Page {hit.metadata['page']}]\n{hit.raw_text}"
            for hit in retrieval.results
        ]
    )

    user_message = (
        f"Plant Documentation Context:\n{context_str}\n\n"
        f"Question: {query}\n\nAnswer:"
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

    return AskResponse(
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
    )


if __name__ == "__main__":
    import uvicorn

    # 0.0.0.0 allows you to open it on your phone over the same Wi-Fi!
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
