"""FastAPI web server for BiztelAI Shop-Floor Copilot."""

from __future__ import annotations

from typing import Optional

import ollama
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from app.config import DEFAULT_TOP_K, OLLAMA_MODEL
from app.retrieval import HybridRetriever

app = FastAPI(title="Shop Floor Copilot")
templates = Jinja2Templates(directory="templates")

retriever = HybridRetriever()

REFUSAL_MESSAGE = (
    "I cannot find this information in the provided plant documents. "
    "Please consult your Shift Manager or Safety Officer."
)

SYSTEM_PROMPT = """You are a Shop Floor AI Assistant for Kaveri Precision Components.
Supervisors rely on you for quick, exact answers derived EXCLUSIVELY from the provided SOPs and manuals.

STRICT INSTRUCTIONS:
1. Base your answer ONLY on the provided context below.
2. Note on Document Revisions: If you see conflicting procedures (e.g. QC-SOP-014 Rev 03 vs Rev 04), ALWAYS follow the higher/latest revision (Rev 04 is the active version, Rev 03 is superseded).
3. Missing Information: If the question CANNOT be answered using the context provided below, you MUST reply EXACTLY with:
   "I cannot find this information in the provided plant documents. Please consult your Shift Manager or Safety Officer."
4. Format: Be concise, clear, and action-oriented. Bold any critical numbers, pressures, torques, or part numbers.
"""


class AskRequest(BaseModel):
    question: str
    include_superseded: bool = False
    department: Optional[str] = None
    machine: Optional[str] = None


@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/api/ask")
async def ask(req: AskRequest) -> dict:
    query = req.question.strip()
    if not query:
        return {"answer": "Please enter a valid question.", "sources": []}

    retrieval = retriever.search(
        query=query,
        top_k=DEFAULT_TOP_K,
        include_superseded=req.include_superseded,
        department=req.department,
        machine=req.machine,
    )

    if not retrieval.passed_threshold:
        return {
            "answer": REFUSAL_MESSAGE,
            "sources": [],
            "best_rerank_score": round(retrieval.best_score, 4)
            if retrieval.results
            else None,
            "refused_pre_llm": True,
        }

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

    try:
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
        )
        answer = response["message"]["content"]
    except Exception as e:
        return {"answer": f"Error running local LLM: {str(e)}", "sources": []}

    if "cannot find this information" in answer.lower():
        sources = []
    else:
        sources = [
            {
                "document": (
                    f"{hit.metadata['doc_id']} Rev {hit.metadata['revision']} "
                    f"({hit.metadata['source']})"
                ),
                "page": hit.metadata["page"],
                "snippet": hit.raw_text[:180] + "...",
                "rerank_score": round(hit.rerank_score, 4),
            }
            for hit in retrieval.results
        ]

    return {
        "answer": answer,
        "sources": sources,
    }


if __name__ == "__main__":
    import uvicorn

    # 0.0.0.0 allows you to open it on your phone over the same Wi-Fi!
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
