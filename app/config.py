"""Central configuration for the Shop-Floor Copilot RAG pipeline."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DOCS_DIR: Path = BASE_DIR / "docs"
CHROMA_DIR: Path = BASE_DIR / "chroma_db"
DATA_DIR: Path = BASE_DIR / "data"
BM25_CORPUS_PATH: Path = DATA_DIR / "bm25_corpus.json"
TELEMETRY_DB_PATH: Path = DATA_DIR / "telemetry.db"

COLLECTION_NAME: str = "shopfloor_docs_v2"
EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Chunking defaults
CHUNK_SIZE: int = 700
CHUNK_OVERLAP: int = 120
MIN_CHUNK_CHARS: int = 25

# Hybrid retrieval & reranking defaults
VECTOR_TOP_K: int = 10
BM25_TOP_K: int = 10
RRF_K: int = 60
RERANK_CANDIDATE_POOL: int = 10
DEFAULT_TOP_K: int = 4

RERANK_MIN_SCORE: float = float(os.getenv("RERANK_MIN_SCORE", "-2.0"))

# LLM & Prompt governance settings
PROMPT_VERSION: str = os.getenv("PROMPT_VERSION", "sop-qa-v2.0")
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "ollama")  # "ollama" | "openai_compat"
LLM_FALLBACK_PROVIDER: str = os.getenv("LLM_FALLBACK_PROVIDER", "")  # "" | "ollama" | "openai_compat"
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
OLLAMA_KEEP_ALIVE: str = os.getenv("OLLAMA_KEEP_ALIVE", "10m")
OPENAI_COMPAT_BASE_URL: str = os.getenv("OPENAI_COMPAT_BASE_URL", "")
OPENAI_COMPAT_API_KEY: str = os.getenv("OPENAI_COMPAT_API_KEY", "")
OPENAI_COMPAT_MODEL: str = os.getenv("OPENAI_COMPAT_MODEL", "")
LLM_TIMEOUT_SECONDS: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "30.0"))
LLM_MAX_RETRIES: int = int(os.getenv("LLM_MAX_RETRIES", "2"))
LLM_RETRY_BACKOFF_SECONDS: float = float(os.getenv("LLM_RETRY_BACKOFF_SECONDS", "0.5"))

# Guardrails & telemetry settings
ENABLE_GUARDRAILS: bool = os.getenv("ENABLE_GUARDRAILS", "true").lower() == "true"
GUARDRAIL_MIN_CONFIDENCE: float = float(os.getenv("GUARDRAIL_MIN_CONFIDENCE", "0.25"))
