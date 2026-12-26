"""Hybrid RAG retriever: ChromaDB vector + BM25 + RRF + CrossEncoder rerank."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from app.config import (
    BM25_CORPUS_PATH,
    BM25_TOP_K,
    CHROMA_DIR,
    COLLECTION_NAME,
    DEFAULT_TOP_K,
    EMBEDDING_MODEL,
    RERANK_CANDIDATE_POOL,
    RERANK_MIN_SCORE,
    RERANKER_MODEL,
    RRF_K,
    VECTOR_TOP_K,
)

_HYPHENATED_CODE_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)+")
_ALNUM_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Tokenize text while preserving intact hyphenated codes and split parts.

    Example: 'AL-104' -> ['al-104', 'al', '104'].
    """
    lowered = text.lower()
    intact_codes = _HYPHENATED_CODE_RE.findall(lowered)
    split_tokens = _ALNUM_TOKEN_RE.findall(lowered)
    return intact_codes + split_tokens


@dataclass
class RetrievalHit:
    """Single retrieved and reranked chunk with fusion/rerank telemetry."""

    chunk_id: str
    vector_rank: Optional[int]
    bm25_rank: Optional[int]
    rrf_score: float
    rerank_score: float
    metadata: dict[str, Any]
    raw_text: str


@dataclass
class RetrievalResponse:
    """Structured output of HybridRetriever.search."""

    results: list[RetrievalHit]
    best_score: float
    passed_threshold: bool
    threshold: float


def _build_chroma_where(
    include_superseded: bool = False,
    department: Optional[str] = None,
    machine: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Build a ChromaDB `where` filter using `$and` when >1 clause exists."""
    clauses: list[dict[str, Any]] = []
    if not include_superseded:
        clauses.append({"status": "active"})
    if department:
        clauses.append({"department": department.lower()})
    if machine:
        clauses.append({"machine": machine})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _matches_filters(
    meta: dict[str, Any],
    include_superseded: bool = False,
    department: Optional[str] = None,
    machine: Optional[str] = None,
) -> bool:
    """Enforce identical metadata filters on the BM25 candidate pool."""
    if not include_superseded and meta.get("status") != "active":
        return False
    if department and str(meta.get("department", "")).lower() != department.lower():
        return False
    if machine and str(meta.get("machine", "")).lower() != machine.lower():
        return False
    return True


class HybridRetriever:
    """Hybrid retriever combining Vector search, BM25, RRF fusion, and CrossEncoder."""

    def __init__(
        self,
        chroma_dir: Path = CHROMA_DIR,
        bm25_path: Path = BM25_CORPUS_PATH,
        collection_name: str = COLLECTION_NAME,
        embedding_model: str = EMBEDDING_MODEL,
        reranker_model: str = RERANKER_MODEL,
        rerank_min_score: float = RERANK_MIN_SCORE,
    ) -> None:
        self.rerank_min_score = rerank_min_score
        self._emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=embedding_model
        )
        self._client = chromadb.PersistentClient(path=str(chroma_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=self._emb_fn,
        )

        self._corpus: list[dict[str, Any]] = []
        self._corpus_by_id: dict[str, dict[str, Any]] = {}
        self._tokenized_corpus: list[list[str]] = []
        self._load_bm25_corpus(bm25_path)

        self._reranker = CrossEncoder(reranker_model, device="cpu")

    def _load_bm25_corpus(self, bm25_path: Path) -> None:
        if not bm25_path.exists():
            return
        with bm25_path.open("r", encoding="utf-8") as f:
            self._corpus = json.load(f)
        self._corpus_by_id = {c["id"]: c for c in self._corpus}
        self._tokenized_corpus = [tokenize(c["text"]) for c in self._corpus]

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        include_superseded: bool = False,
        department: Optional[str] = None,
        machine: Optional[str] = None,
    ) -> RetrievalResponse:
        """Run filtered Vector + BM25 search, RRF fusion, and CrossEncoder rerank."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return RetrievalResponse(
                results=[],
                best_score=float("-inf"),
                passed_threshold=False,
                threshold=self.rerank_min_score,
            )

        # 1. Filtered Vector search (ChromaDB)
        where_filter = _build_chroma_where(
            include_superseded=include_superseded,
            department=department,
            machine=machine,
        )
        vector_ranks: dict[str, int] = {}
        candidates: dict[str, dict[str, Any]] = {}

        total_docs = self._collection.count()
        if total_docs > 0:
            n_results = min(VECTOR_TOP_K, total_docs)
            vec_res = self._collection.query(
                query_texts=[cleaned_query],
                n_results=n_results,
                where=where_filter,
            )
            ids = vec_res.get("ids", [[]])[0]
            docs = vec_res.get("documents", [[]])[0]
            metas = vec_res.get("metadatas", [[]])[0]
            for rank_idx, (cid, doc_text, meta) in enumerate(zip(ids, docs, metas), start=1):
                vector_ranks[cid] = rank_idx
                candidates[cid] = {
                    "id": cid,
                    "text": doc_text,
                    "metadata": meta,
                }

        # 2. Filtered BM25 search (hard filter applied BEFORE scoring)
        bm25_ranks: dict[str, int] = {}
        eligible_indices = [
            idx
            for idx, item in enumerate(self._corpus)
            if _matches_filters(
                item.get("metadata", {}),
                include_superseded=include_superseded,
                department=department,
                machine=machine,
            )
        ]

        if eligible_indices:
            eligible_tokens = [self._tokenized_corpus[i] for i in eligible_indices]
            bm25 = BM25Okapi(eligible_tokens)
            query_tokens = tokenize(cleaned_query)
            scores = bm25.get_scores(query_tokens)

            scored_pairs = sorted(
                zip(eligible_indices, scores),
                key=lambda pair: pair[1],
                reverse=True,
            )[:BM25_TOP_K]

            for rank_idx, (corpus_idx, score) in enumerate(scored_pairs, start=1):
                if score <= 0.0:
                    continue
                item = self._corpus[corpus_idx]
                cid = item["id"]
                bm25_ranks[cid] = rank_idx
                if cid not in candidates:
                    candidates[cid] = {
                        "id": cid,
                        "text": item["text"],
                        "metadata": item["metadata"],
                    }

        if not candidates:
            return RetrievalResponse(
                results=[],
                best_score=float("-inf"),
                passed_threshold=False,
                threshold=self.rerank_min_score,
            )

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores: dict[str, float] = {}
        for cid in candidates:
            score = 0.0
            if cid in vector_ranks:
                score += 1.0 / (RRF_K + vector_ranks[cid])
            if cid in bm25_ranks:
                score += 1.0 / (RRF_K + bm25_ranks[cid])
            rrf_scores[cid] = score

        fused_ids = sorted(
            candidates.keys(),
            key=lambda cid: rrf_scores[cid],
            reverse=True,
        )[:RERANK_CANDIDATE_POOL]

        # 4. CrossEncoder reranking
        pairs = [(cleaned_query, candidates[cid]["text"]) for cid in fused_ids]
        rerank_scores = self._reranker.predict(pairs)

        hits: list[RetrievalHit] = []
        for cid, r_score in zip(fused_ids, rerank_scores):
            item = candidates[cid]
            hits.append(
                RetrievalHit(
                    chunk_id=cid,
                    vector_rank=vector_ranks.get(cid),
                    bm25_rank=bm25_ranks.get(cid),
                    rrf_score=float(rrf_scores[cid]),
                    rerank_score=float(r_score),
                    metadata=item["metadata"],
                    raw_text=item["text"],
                )
            )

        hits.sort(key=lambda h: h.rerank_score, reverse=True)
        top_hits = hits[:top_k]

        best_score = top_hits[0].rerank_score if top_hits else float("-inf")
        passed = bool(top_hits and best_score >= self.rerank_min_score)

        return RetrievalResponse(
            results=top_hits,
            best_score=best_score,
            passed_threshold=passed,
            threshold=self.rerank_min_score,
        )
