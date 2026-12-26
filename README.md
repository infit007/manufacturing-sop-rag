# BiztelAI Shop-Floor Copilot

A mobile-friendly, local offline RAG copilot for manufacturing supervisors to query SOPs, maintenance manuals, and safety procedures.

Answers are grounded **only** in the PDFs in `docs/`, with page-exact citations
(`VERIFIED SOP` badge) — or an explicit refusal with zero citations
(`NOT FOUND IN DOCS` badge) when the documents don't cover the question.

## Setup & Running Locally

### 1. Prerequisites
- **Python 3.10–3.12** — `chromadb` depends on `onnxruntime`, which currently has no
  wheels for Python 3.13+ (installing on 3.13+ fails while resolving `chromadb`).
- [Ollama](https://ollama.com) installed with `llama3.2:1b` model:
  ```bash
  ollama run llama3.2:1b
  ```

### 2. Install dependencies
```bash
cd biztel-copilot
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Build the knowledge base (ingest)
Reads every `*.pdf` in `docs/`, chunks it, and writes the vector store to `./chroma_db`:

```bash
python ingest.py
```

Expected output ends with:
```
SUCCESS: Knowledge base built and saved in './chroma_db'!
```

> Re-run this whenever you add or change PDFs in `docs/`. `chroma_db/` is gitignored,
> so ingestion is required once per fresh clone.

### 4. Run the web app
With the Ollama daemon running (`ollama serve`, or after `ollama run llama3.2:1b`):

```bash
python main.py
```

Then open:
- `http://localhost:8000/` on this machine
- `http://<host-ip>:8000/` from a phone on the same Wi-Fi (the server binds `0.0.0.0`)

### 5. Smoke test
```bash
curl -s -X POST http://localhost:8000/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the chuck mounting bolt torque?"}'
```

Expected: JSON with `answer` (mentions **110 Nm**) and non-empty `sources` citing
`MNT-MAN-CNC-02_TX-200_Preventive_Maintenance.pdf`.

## Project Layout
```
biztel-copilot/
├── main.py            # FastAPI app + /api/ask RAG endpoint
├── ingest.py          # offline ingestion pipeline (docs/ → chroma_db/)
├── templates/index.html  # the entire frontend (single page)
├── docs/              # source PDFs (knowledge base)
├── chroma_db/         # generated vector store (gitignored)
├── requirements.txt
├── agent.md           # AI agent operating guide (commands, rules, checklist)
├── context.md         # project context + Work Progress & Session Log
├── skills.md          # reusable task playbooks
└── AGENTS.md          # session entry point for AI agents
```

## Troubleshooting
- **`ModuleNotFoundError: ollama`** — `ollama` is the Python client; it's in
  `requirements.txt`, so reinstall: `pip install -r requirements.txt`.
- **pip fails resolving `chromadb` / `onnxruntime` / building `numpy` from source** —
  you're on Python 3.13+. Recreate the venv with Python 3.12:
  ```bash
  rm -rf venv && python3.12 -m venv venv && source venv/bin/activate
  pip install -r requirements.txt
  ```
- **Empty/missing answers on a fresh clone** — run `python ingest.py` first
  (`chroma_db/` doesn't exist until you do).
- **`Error running local LLM: ...`** — Ollama isn't running or `llama3.2:1b` isn't
  pulled. Start it with `ollama run llama3.2:1b`.
