"""Benchmark comparing v1 naive pypdf+vector retrieval vs v2 HybridRetriever."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader

# Ensure repo root is importable when running `python experiments/retrieval_benchmark.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import DOCS_DIR, EMBEDDING_MODEL  # noqa: E402
from app.retrieval import HybridRetriever  # noqa: E402


@dataclass(frozen=True)
class BenchmarkQuery:
    name: str
    query: str
    expected_keywords: tuple[str, ...]
    expected_doc_id: str
    in_domain: bool


BENCHMARK_QUERIES: list[BenchmarkQuery] = [
    BenchmarkQuery(
        name="Digital Form QF-07A vs QF-07",
        query="Which digital form is used to record incoming inspection results, QF-07A or QF-07?",
        expected_keywords=("qf-07a",),
        expected_doc_id="QC-SOP-014",
        in_domain=True,
    ),
    BenchmarkQuery(
        name="Quarantine Cage Q1 vs Gate 2",
        query="Where are rejected incoming materials quarantined — Quarantine Cage Q1 or Gate 2?",
        expected_keywords=("cage q1", "quarantine"),
        expected_doc_id="QC-SOP-014",
        in_domain=True,
    ),
    BenchmarkQuery(
        name="Alarm AL-104",
        query="The machine is showing alarm AL-104. What does it mean and what should the operator do?",
        expected_keywords=("al-104", "way lube"),
        expected_doc_id="MNT-MAN-CNC-02",
        in_domain=True,
    ),
    BenchmarkQuery(
        name="LOTO Form SF-12",
        query="Which form records absent-owner lockout lock removal (SF-12)?",
        expected_keywords=("sf-12",),
        expected_doc_id="SAF-SOP-003",
        in_domain=True,
    ),
    BenchmarkQuery(
        name="BH-220 OD Tolerance",
        query="What is the outer diameter nominal and tolerance for the BH-220?",
        expected_keywords=("90.000", "0.050"),
        expected_doc_id="QC-SOP-014",
        in_domain=True,
    ),
    BenchmarkQuery(
        name="TX-200 Coolant Concentration",
        query="What is the recommended coolant concentration for the TX-200 CNC turning centre?",
        expected_keywords=("6 - 8", "refractometer"),
        expected_doc_id="MNT-MAN-CNC-02",
        in_domain=True,
    ),
    BenchmarkQuery(
        name="TX-200 Chuck Torque 110 Nm",
        query="What is the chuck mounting bolt torque on the TX-200?",
        expected_keywords=("110 nm",),
        expected_doc_id="MNT-MAN-CNC-02",
        in_domain=True,
    ),
    BenchmarkQuery(
        name="TX-200 Spindle Runout",
        query="What is the maximum spindle runout at the chuck face?",
        expected_keywords=("0.005", "spindle runout"),
        expected_doc_id="MNT-MAN-CNC-02",
        in_domain=True,
    ),
    BenchmarkQuery(
        name="OOD: Travel Meal Reimbursement",
        query="What is the travel meal expense reimbursement limit for supervisors?",
        expected_keywords=(),
        expected_doc_id="",
        in_domain=False,
    ),
    BenchmarkQuery(
        name="OOD: Kubernetes TLS",
        query="How do I configure Kubernetes ingress TLS certificates?",
        expected_keywords=(),
        expected_doc_id="",
        in_domain=False,
    ),
]


def build_v1_ephemeral_collection() -> chromadb.Collection:
    """Replicate v1 naive ingestion: pypdf '\\n\\n' split into ephemeral ChromaDB."""
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )
    client = chromadb.EphemeralClient()
    collection = client.create_collection(name="v1_naive", embedding_function=emb_fn)

    ids: list[str] = []
    docs: list[str] = []
    metas: list[dict[str, str | int]] = []

    for pdf_path in sorted(DOCS_DIR.glob("*.pdf")):
        filename = pdf_path.name
        if "sample" in filename.lower() and "question" in filename.lower():
            continue
        reader = PdfReader(str(pdf_path))
        for page_idx, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""
            paragraphs = [p.strip() for p in page_text.split("\n\n") if len(p.strip()) > 25]
            if not paragraphs:
                paragraphs = [page_text.strip()]
            for para_idx, p in enumerate(paragraphs):
                ids.append(f"{filename}_p{page_idx + 1}_c{para_idx}")
                docs.append(p)
                metas.append({"document": filename, "page": page_idx + 1})

    collection.add(ids=ids, documents=docs, metadatas=metas)
    return collection


def _is_hit(text: str, keywords: tuple[str, ...]) -> bool:
    normalized = " ".join(text.lower().split())
    return all(kw in normalized for kw in keywords)


def _is_rev03_leak_v1(meta: dict[str, str | int]) -> bool:
    return "rev03" in str(meta.get("document", "")).lower()


def _is_rev03_leak_v2(meta: dict[str, object]) -> bool:
    return (
        meta.get("doc_id") == "QC-SOP-014" and meta.get("revision") == "03"
    ) or meta.get("status") == "superseded"


def evaluate_system(
    name: str,
    run_query: Callable[[str], tuple[list[tuple[str, dict]], bool, float]],
) -> dict[str, str]:
    """Evaluate a retrieval system across all benchmark queries."""
    in_domain_queries = [q for q in BENCHMARK_QUERIES if q.in_domain]
    ood_queries = [q for q in BENCHMARK_QUERIES if not q.in_domain]

    hit_at_1 = 0
    recall_at_3 = 0
    rev03_leaks = 0
    ood_refused = 0
    latencies_ms: list[float] = []

    print(f"\n=== {name} Per-Query Results ===")
    for bq in BENCHMARK_QUERIES:
        t0 = time.perf_counter()
        top_hits, passed_threshold, best_score = run_query(bq.query)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        if bq.in_domain:
            h1 = bool(top_hits and _is_hit(top_hits[0][0], bq.expected_keywords))
            r3 = any(_is_hit(txt, bq.expected_keywords) for txt, _ in top_hits[:3])
            leaks = sum(
                1
                for _, meta in top_hits[:3]
                if (_is_rev03_leak_v2(meta) if "doc_id" in meta else _is_rev03_leak_v1(meta))
            )
            hit_at_1 += int(h1)
            recall_at_3 += int(r3)
            rev03_leaks += leaks
            top_doc = (
                f"{top_hits[0][1].get('doc_id', top_hits[0][1].get('document'))} "
                f"Rev {top_hits[0][1].get('revision', '?')} p{top_hits[0][1].get('page')}"
                if top_hits
                else "NONE"
            )
            print(
                f"- [{bq.name}] Hit@1={h1} Recall@3={r3} Leaks@3={leaks} "
                f"BestScore={best_score:.3f} Passed={passed_threshold} "
                f"Top1=({top_doc}) ({elapsed_ms:.1f} ms)"
            )
        else:
            refused = not passed_threshold
            ood_refused += int(refused)
            print(
                f"- [{bq.name}] PreLLM_Refused={refused} "
                f"BestScore={best_score:.3f} ({elapsed_ms:.1f} ms)"
            )

    avg_latency = sum(latencies_ms) / len(latencies_ms)
    return {
        "System": name,
        "Hit@1": f"{hit_at_1}/{len(in_domain_queries)}",
        "Recall@3": f"{recall_at_3}/{len(in_domain_queries)}",
        "Rev-03 Leaks (top-3)": str(rev03_leaks),
        "OOD Pre-LLM Refusal": f"{ood_refused}/{len(ood_queries)}",
        "Avg Latency (ms)": f"{avg_latency:.1f}",
    }


def main() -> None:
    print("Building v1 naive ephemeral ChromaDB collection...")
    v1_col = build_v1_ephemeral_collection()

    print("Initializing v2 HybridRetriever...")
    v2_retriever = HybridRetriever()

    def run_v1(query: str) -> tuple[list[tuple[str, dict]], bool, float]:
        res = v1_col.query(query_texts=[query], n_results=3)
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        # v1 had no relevance threshold and always passed to LLM
        return list(zip(docs, metas)), True, 0.0

    def run_v2(query: str) -> tuple[list[tuple[str, dict]], bool, float]:
        res = v2_retriever.search(query=query, top_k=4)
        hits = [(h.raw_text, h.metadata) for h in res.results]
        return hits, res.passed_threshold, res.best_score

    v1_summary = evaluate_system("v1 Naive (pypdf + Vector)", run_v1)
    v2_summary = evaluate_system("v2 Hybrid (Table + Filter + BM25 + RRF + Rerank)", run_v2)

    print("\n## Retrieval Benchmark Summary\n")
    headers = [
        "System",
        "Hit@1",
        "Recall@3",
        "Rev-03 Leaks (top-3)",
        "OOD Pre-LLM Refusal",
        "Avg Latency (ms)",
    ]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in (v1_summary, v2_summary):
        print("| " + " | ".join(row[h] for h in headers) + " |")


if __name__ == "__main__":
    main()
