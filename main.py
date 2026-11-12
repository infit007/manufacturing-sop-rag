import chromadb
from chromadb.utils import embedding_functions
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import ollama

app = FastAPI(title="Shop Floor Copilot")
templates = Jinja2Templates(directory="templates")

# Initialize local ChromaDB and free local embeddings
emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection("shopfloor_docs", embedding_function=emb_fn)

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

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.post("/api/ask")
async def ask(req: AskRequest):
    query = req.question.strip()
    if not query:
        return {"answer": "Please enter a valid question.", "sources": []}

    # Retrieve top 4 most relevant chunks
    results = collection.query(
        query_texts=[query],
        n_results=4
    )

    docs = results["documents"][0] if results["documents"] else []
    metas = results["metadatas"][0] if results["metadatas"] else []

    context_str = "\n\n".join([
        f"[Source: {m['document']}, Page {m['page']}]\n{text}"
        for text, m in zip(docs, metas)
    ])

    user_message = f"Plant Documentation Context:\n{context_str}\n\nQuestion: {query}\n\nAnswer:"

    # Call local Ollama Llama 3.2
    try:
        response = ollama.chat(
            model="llama3.2:1b",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message}
            ]
        )
        answer = response["message"]["content"]
    except Exception as e:
        return {"answer": f"Error running local LLM: {str(e)}", "sources": []}

    # If the app couldn't find the answer in the docs, don't show citations
    if "cannot find this information" in answer.lower():
        sources = []
    else:
        sources = [{"document": m["document"], "page": m["page"], "snippet": text[:180] + "..."} for text, m in zip(docs, metas)]

    return {
        "answer": answer,
        "sources": sources
    }

if __name__ == "__main__":
    import uvicorn
    # 0.0.0.0 allows you to open it on your phone over the same Wi-Fi!
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)