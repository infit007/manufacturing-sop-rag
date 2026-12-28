# Manufacturing SOP RAG Copilot

A mobile-friendly, local-first Hybrid RAG copilot for manufacturing supervisors to query plant maintenance, quality, and safety SOP PDFs — with active-revision filtering, page-exact citations, a resilient LLM router, and deterministic pre-LLM refusals.

*Answers are grounded strictly in the active SOPs inside `docs/`. When a question is outside the documents, the app refuses deterministically **before** calling the LLM and returns zero citations.*

---

## Key Features (Current)
- **Table-Aware Hybrid RAG (`app/ingestion.py`, `app/retrieval.py`):**
  - Parses tables into intact Markdown chunks via `pdfplumber` (with bbox-excluded overlapping prose and `pypdf` fallback)
  - Dynamically detects SOP metadata (`doc_id`, `revision`, `effective_date`, `status`, `department`, `machine`, `page`, `chunk_type`) and skips non-SOP PDFs
  - Enforces a hard `status == "active"` filter in **both** ChromaDB (`$and` clauses) and the BM25 candidate pool so superseded revisions (e.g., `QC-SOP-014 Rev 03`) never leak unless `include_superseded=true`
  - Combines code-preserving BM25 (`AL-104`, `SF-12`, `QF-07A`, `BH-220`) + ChromaDB (`all-MiniLM-L6-v2`) via Reciprocal Rank Fusion (`k=60`) and CPU Cross-Encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
  - Refuses out-of-domain queries before inference when `best_rerank_score < RERANK_MIN_SCORE` (default `-2.0`)
- **Hybrid LLM Router & Strict Schemas (`app/llm_router.py`, `app/schemas.py`):**
  - Provider-agnostic `httpx` client defaulting to local Ollama (`llama3.2:1b`, zero API keys) with optional OpenAI-compatible endpoints (Gemini, Groq, OpenRouter, vLLM) configured solely via `.env`
  - Configurable timeouts, exponential-backoff retries (`TimeoutException`, `ConnectError`, HTTP `429`/`5xx`), `OLLAMA_KEEP_ALIVE` (default `10m`), and safe `fallback-escalation` returning HTTP `200` (`confidence: 0.0`) instead of `500`
  - JSON repair fallback (strips code fences, extracts outermost `{...}`, removes trailing commas, wraps broken text with LOTO/hazard detection)
  - Strict Pydantic v2 `AskResponse` schema with calibrated sigmoid confidence (separate from `best_rerank_score`) and versioned system prompt (`sop-qa-v2.0`)

---

## Verified Benchmark Results (v1 vs v2)

Run locally on CPU via `python experiments/retrieval_benchmark.py` (8 in-domain queries + 2 out-of-domain queries, `31` indexed chunks):

| System | Hit@1 | Recall@3 | Rev-03 Leaks (top-3) | OOD Pre-LLM Refusal | Avg Latency (ms) |
| --- | :---: | :---: | :---: | :---: | :---: |
| v1 Naive (`pypdf` + Vector) | 5/8 | 8/8 | 2 | 0/2 | 16.6 |
| v2 Hybrid (Table + Filter + BM25 + RRF + Rerank) | **8/8** | **8/8** | **0** | **2/2** | 300.8 |

- **Score separation (threshold `-2.0`):** lowest in-domain `+2.067` (`Quarantine Cage Q1`), highest in-domain `+7.021` (`TX-200 Chuck Torque 110 Nm`), highest out-of-domain `-11.157` (`Kubernetes TLS`) — **13.2-logit margin**.
- **Live LLM verification (`ollama/llama3.2:1b` on GTX 1650, 100% GPU):** `0.06s` warm inference (`0.02s` eval) vs ~`92s` cold load (mitigated via `OLLAMA_KEEP_ALIVE=10m`).

---

Answers are grounded **only** in the PDFs in `docs/`, with page-exact citations
(`VERIFIED SOP` badge) — or an explicit refusal with zero citations
(`NOT FOUND IN DOCS` badge) when the documents don't cover the question.

## Setup & Running Locally

### 1. Prerequisites
- **Python 3.10–3.12** — `chromadb` depends on `onnxruntime`, which may lack wheels on Python 3.13+.
- **[Ollama](https://ollama.com)** installed with `llama3.2:1b`:
  ```bash
  ollama pull llama3.2:1b
  ```
  *(Optional: switch to any OpenAI-compatible free-tier API via `.env` instead — see `.env.example`.)*

### 2. Install Dependencies
```bash
git clone https://github.com/infit007/manufacturing-sop-rag.git
cd manufacturing-sop-rag
python3.12 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # optional: defaults work offline with Ollama
```

### 3. Build the Knowledge Base (Ingest)
Parses SOP PDFs in `docs/`, skips non-SOP files, indexes ChromaDB (`chroma_db/`, collection `shopfloor_docs_v2`), and writes the synced BM25 corpus (`data/bm25_corpus.json`):

```bash
python ingest.py
```

Re-run whenever you add or update PDFs in `docs/`. Both `chroma_db/` and `data/` are gitignored, so ingestion is required once per fresh clone.

### 4. Run the Web App
Ensure Ollama is running (`ollama serve` or systemd service on Linux), then start FastAPI:

```bash
python main.py
```

Open:
- `http://localhost:8000/` on this machine
- `http://<host-ip>:8000/` from a phone on the same Wi-Fi (server binds `0.0.0.0`)

*(On Fedora/Linux, if the phone cannot connect, allow port 8000: `sudo firewall-cmd --add-port=8000/tcp`.)*

### 5. Smoke Tests & Verification
```bash
# In-domain query (returns validated AskResponse with citations)
curl -s -X POST http://localhost:8000/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the recommended coolant concentration for the TX-200 CNC turning centre?"}'

# Out-of-domain query (refused before calling the LLM)
curl -s -X POST http://localhost:8000/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is travel meal reimbursement?"}'

# Optional filters: include_superseded, department, machine
curl -s -X POST http://localhost:8000/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What form is used for incoming inspection?","include_superseded":false,"department":"quality"}'

# Run retrieval benchmark & router verification
python experiments/retrieval_benchmark.py
HF_HUB_OFFLINE=1 python experiments/verify_issue2_router.py
```

---

## Project Layout
```text
manufacturing-sop-rag/
├── main.py                              # FastAPI app, UI route, POST /api/ask
├── ingest.py                            # Thin CLI wrapper calling app.ingestion.build_index()
├── app/
│   ├── config.py                        # Env settings (.env), paths, model & threshold defaults
│   ├── ingestion.py                     # pdfplumber table-aware chunking + metadata + indexing
│   ├── retrieval.py                     # Dual-filtered BM25 + ChromaDB + RRF + Cross-Encoder
│   ├── schemas.py                       # Pydantic v2 models (AskRequest, AskResponse, Citation)
│   └── llm_router.py                    # httpx router, retries, fallback, JSON repair, prompts
├── experiments/
│   ├── retrieval_benchmark.py           # v1 naive vs v2 hybrid RAG benchmark
│   └── verify_issue2_router.py          # JSON repair, retry/fallback, env-switch & live checks
├── templates/index.html                 # Single-page mobile-friendly UI
├── docs/                                # Source manufacturing SOP PDFs
├── chroma_db/                           # Generated vector store (gitignored)
├── data/                                # Generated BM25 corpus (gitignored)
├── .env.example                         # Provider switch & tuning reference (no secrets)
├── requirements.txt
└── THINKING.md                          # User research, journey, AI critique & reflection
```

---

## Troubleshooting
- **`pip` fails resolving `chromadb` / `onnxruntime` / `numpy`:** use Python 3.12 instead of 3.13+:
  ```bash
  rm -rf venv && python3.12 -m venv venv && source venv/bin/activate
  pip install -r requirements.txt
  ```
- **Empty or refused answers on a fresh clone:** run `python ingest.py` first (`chroma_db/` and `data/bm25_corpus.json` are generated locally).
- **Responses return `model_used: "fallback-escalation"` (`confidence: 0.0`):** Ollama isn't running, `llama3.2:1b` isn't pulled, or cold-loading exceeded `LLM_TIMEOUT_SECONDS`. Verify `curl http://localhost:11434/api/tags` and `ollama list`. Increase `OLLAMA_KEEP_ALIVE` or `LLM_TIMEOUT_SECONDS` in `.env` if needed.
- **First query is slow on GPU:** cold-loading weights into VRAM can take tens of seconds; warm queries run in ~`0.06s` on a GTX 1650 (`OLLAMA_KEEP_ALIVE=10m` keeps it loaded).

---

## Roadmap
- [x] **#1** Hybrid RAG (BM25 + ChromaDB + RRF + Cross-Encoder) & revision metadata filtering
- [x] **#2** Hybrid LLM Router (Ollama + OpenAI-compatible APIs), retries, fallback & Pydantic v2 outputs
- [ ] **#3** Prompt-injection guardrails, PII redaction & SQLite trace logging
- [ ] **#4** RDF/Turtle ontology layer & `DECISIONS.md` (ontology vs RAG vs prompt)
- [ ] **#5** FastMCP tool server with auth, retries & mock SQLite ERP
- [ ] **#6** LangGraph agent with human-in-the-loop approval
- [ ] **#7** Session memory, SSE streaming & Trace/Approval UI
- [ ] **#8** `pytest` suite, golden dataset evals & failure taxonomy
- [ ] **#9** Dockerfile, `docker-compose.yml` & GitHub Actions CI