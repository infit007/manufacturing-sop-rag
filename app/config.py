"""Central configuration for the Shop-Floor Copilot RAG pipeline."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DOCS_DIR: Path = BASE_DIR / "docs"
CHROMA_DIR: Path = BASE_DIR / "chroma_db"
DATA_DIR: Path = BASE_DIR / "data"
BM25_CORPUS_PATH: Path = DATA_DIR / "bm25_corpus.json"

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
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
