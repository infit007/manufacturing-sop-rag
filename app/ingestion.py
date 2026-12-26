"""Table-aware PDF ingestion with dynamic SOP metadata classification."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import chromadb
import pdfplumber
from chromadb.utils import embedding_functions
from pypdf import PdfReader

from app.config import (
    BM25_CORPUS_PATH,
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DATA_DIR,
    DOCS_DIR,
    EMBEDDING_MODEL,
    MIN_CHUNK_CHARS,
)


def is_sample_questions_pdf(full_text: str, filename: str) -> bool:
    """Return True if the PDF is an assignment sample questions document to skip."""
    lowered = f"{filename}\n{full_text}".lower()
    return "sample questions" in lowered and "assignment" in lowered


def classify_sop_metadata(full_text: str, filename: str) -> dict[str, str]:
    """Classify SOP metadata dynamically from extracted PDF text.

    Checks Rev 04 markers for QC-SOP-014 before Rev 03 markers so that
    Rev 04's Revision History table does not falsely trigger Rev 03.
    """
    lowered = full_text.lower()

    if "qc-sop-014" in lowered:
        # Check Rev 04 markers FIRST
        rev04_markers = (
            "qf-07a",
            "01-jul-2026",
            "supersedes rev 03",
            "quarantine cage q1",
        )
        if any(marker in lowered for marker in rev04_markers):
            return {
                "doc_id": "QC-SOP-014",
                "revision": "04",
                "effective_date": "2026-07-01",
                "status": "active",
                "department": "quality",
                "machine": "BH-220",
            }
        return {
            "doc_id": "QC-SOP-014",
            "revision": "03",
            "effective_date": "2023-03-15",
            "status": "superseded",
            "department": "quality",
            "machine": "general",
        }

    if "mnt-man-cnc-02" in lowered:
        return {
            "doc_id": "MNT-MAN-CNC-02",
            "revision": "02",
            "effective_date": "2026-01-20",
            "status": "active",
            "department": "maintenance",
            "machine": "TX-200",
        }

    if "saf-sop-003" in lowered:
        return {
            "doc_id": "SAF-SOP-003",
            "revision": "05",
            "effective_date": "2026-02-12",
            "status": "active",
            "department": "safety",
            "machine": "general",
        }

    # Generic fallback for any future SOP added to docs/
    doc_match = re.search(r"([A-Z]{2,5}-[A-Z]{2,5}-[\w-]+)", full_text)
    doc_id = doc_match.group(1) if doc_match else Path(filename).stem
    return {
        "doc_id": doc_id,
        "revision": "01",
        "effective_date": "unknown",
        "status": "active",
        "department": "general",
        "machine": "general",
    }


def _clean_cell(cell: str | None) -> str:
    """Normalize table cell whitespace for Markdown rendering."""
    if not cell:
        return ""
    return re.sub(r"\s+", " ", cell.replace("|", "\\|")).strip()


def table_to_markdown(rows: list[list[str | None]]) -> str:
    """Convert extracted pdfplumber table rows into a Markdown table string."""
    cleaned_rows = [
        [_clean_cell(cell) for cell in row]
        for row in rows
        if row and any((cell or "").strip() for cell in row)
    ]
    if not cleaned_rows:
        return ""

    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]

    header = "| " + " | ".join(padded[0]) + " |"
    separator = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, separator, *body])


def chunk_text_with_overlap(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    min_chars: int = MIN_CHUNK_CHARS,
) -> list[str]:
    """Split prose into overlapping chunks while respecting paragraph boundaries."""
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(cleaned) < min_chars:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking on paragraph or sentence/line boundary
            split_at = max(
                cleaned.rfind("\n\n", start + min_chars, end),
                cleaned.rfind("\n", start + min_chars, end),
                cleaned.rfind(". ", start + min_chars, end),
                cleaned.rfind(" ", start + min_chars, end),
            )
            if split_at > start:
                end = split_at + (1 if cleaned[split_at] == "." else 0)

        segment = cleaned[start:end].strip()
        if len(segment) >= min_chars:
            chunks.append(segment)

        if end >= text_len:
            break
        start = max(end - overlap, start + 1)

    return chunks


def _extract_prose_excluding_tables(
    page: pdfplumber.page.Page,
    table_bboxes: list[tuple[float, float, float, float]],
) -> str:
    """Extract page text excluding characters inside detected table bounding boxes."""
    if not table_bboxes:
        return page.extract_text() or ""

    def not_in_tables(obj: dict[str, Any]) -> bool:
        if "x0" not in obj or "top" not in obj:
            return True
        cx = (float(obj["x0"]) + float(obj.get("x1", obj["x0"]))) / 2.0
        cy = (float(obj["top"]) + float(obj.get("bottom", obj["top"]))) / 2.0
        for x0, top, x1, bottom in table_bboxes:
            if (x0 - 1.0) <= cx <= (x1 + 1.0) and (top - 1.0) <= cy <= (bottom + 1.0):
                return False
        return True

    filtered_page = page.filter(not_in_tables)
    return filtered_page.extract_text() or ""


def _format_chunk_header(meta: dict[str, Any]) -> str:
    """Build compact contextual metadata header prepended to every chunk."""
    return (
        f"[{meta['doc_id']} | Rev {meta['revision']} | {meta['status'].upper()} | "
        f"{meta['department']} | machine:{meta['machine']} | Page {meta['page']} | "
        f"{meta['chunk_type']}]"
    )


def _extract_pdf_full_text(pdf_path: Path) -> str:
    """Extract full document text for SOP metadata classification."""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            text = "\n".join((p.extract_text() or "") for p in pdf.pages)
            if text.strip():
                return text
    except Exception:
        pass

    reader = PdfReader(str(pdf_path))
    return "\n".join((p.extract_text() or "") for p in reader.pages)


def extract_chunks(docs_dir: Path = DOCS_DIR) -> list[dict[str, Any]]:
    """Extract table-aware, metadata-enriched chunks from all SOP PDFs in docs_dir."""
    if not docs_dir.exists():
        docs_dir.mkdir(parents=True, exist_ok=True)
        print(f"Folder '{docs_dir}' created. Place your PDFs inside it.")
        return []

    pdf_files = sorted(docs_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in '{docs_dir}'.")
        return []

    all_chunks: list[dict[str, Any]] = []

    for pdf_path in pdf_files:
        filename = pdf_path.name
        full_text = _extract_pdf_full_text(pdf_path)

        if is_sample_questions_pdf(full_text, filename):
            print(f"Skipping Assignment Sample Questions PDF: {filename}")
            continue

        base_meta = classify_sop_metadata(full_text, filename)
        print(
            f"Processing PDF: {filename} -> "
            f"{base_meta['doc_id']} Rev {base_meta['revision']} ({base_meta['status']})"
        )

        pypdf_reader: PdfReader | None = None
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_idx, page in enumerate(pdf.pages):
                    page_num = page_idx + 1
                    chunk_counter = 0

                    tables = page.find_tables()
                    table_bboxes = [t.bbox for t in tables]

                    # 1. Extract intact Markdown table chunks
                    for tbl in tables:
                        md_table = table_to_markdown(tbl.extract())
                        if len(md_table) < MIN_CHUNK_CHARS:
                            continue
                        meta = {
                            **base_meta,
                            "source": filename,
                            "page": page_num,
                            "chunk_type": "table",
                        }
                        header = _format_chunk_header(meta)
                        all_chunks.append(
                            {
                                "id": f"{filename}_p{page_num}_c{chunk_counter}",
                                "text": f"{header}\n{md_table}",
                                "metadata": meta,
                            }
                        )
                        chunk_counter += 1

                    # 2. Extract surrounding prose excluding table bboxes
                    prose = _extract_prose_excluding_tables(page, table_bboxes)
                    if not prose.strip():
                        if pypdf_reader is None:
                            pypdf_reader = PdfReader(str(pdf_path))
                        if page_idx < len(pypdf_reader.pages):
                            prose = pypdf_reader.pages[page_idx].extract_text() or ""

                    for segment in chunk_text_with_overlap(prose):
                        meta = {
                            **base_meta,
                            "source": filename,
                            "page": page_num,
                            "chunk_type": "text",
                        }
                        header = _format_chunk_header(meta)
                        all_chunks.append(
                            {
                                "id": f"{filename}_p{page_num}_c{chunk_counter}",
                                "text": f"{header}\n{segment}",
                                "metadata": meta,
                            }
                        )
                        chunk_counter += 1
        except Exception as exc:
            print(f"pdfplumber failed on {filename} ({exc}); falling back to pypdf.")
            reader = PdfReader(str(pdf_path))
            for page_idx, page in enumerate(reader.pages):
                page_num = page_idx + 1
                prose = page.extract_text() or ""
                for idx, segment in enumerate(chunk_text_with_overlap(prose)):
                    meta = {
                        **base_meta,
                        "source": filename,
                        "page": page_num,
                        "chunk_type": "text",
                    }
                    header = _format_chunk_header(meta)
                    all_chunks.append(
                        {
                            "id": f"{filename}_p{page_num}_c{idx}",
                            "text": f"{header}\n{segment}",
                            "metadata": meta,
                        }
                    )

    return all_chunks


def build_index(
    docs_dir: Path = DOCS_DIR,
    chroma_dir: Path = CHROMA_DIR,
    bm25_path: Path = BM25_CORPUS_PATH,
    collection_name: str = COLLECTION_NAME,
) -> int:
    """Rebuild ChromaDB vector collection and synced BM25 corpus JSON."""
    chunks = extract_chunks(docs_dir=docs_dir)
    if not chunks:
        print("No content to index. Make sure SOP PDFs are in the docs/ folder.")
        return 0

    print(f"Extracted {len(chunks)} chunks. Loading local embedding model ({EMBEDDING_MODEL})...")
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )

    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))

    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        embedding_function=emb_fn,
    )

    print(f"Indexing {len(chunks)} chunks into ChromaDB collection '{collection_name}'...")
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )

    bm25_path.parent.mkdir(parents=True, exist_ok=True)
    with bm25_path.open("w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print(f"Synced BM25 corpus written to '{bm25_path}'.")
    print(f"SUCCESS: Knowledge base built and saved in '{chroma_dir}'!")
    return len(chunks)
