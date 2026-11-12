import os
import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader

DOCS_DIR = "./docs"
CHROMA_DIR = "./chroma_db"

def extract_chunks():
    if not os.path.exists(DOCS_DIR):
        os.makedirs(DOCS_DIR)
        print(f"Folder '{DOCS_DIR}' created. Place your 4 PDFs inside it.")
        return []

    pdf_files = [f for f in os.listdir(DOCS_DIR) if f.lower().endswith(".pdf")]
    if not pdf_files:
        print(f"No PDFs found in '{DOCS_DIR}'. Please drop your 4 PDF files there.")
        return []

    all_chunks = []
    
    for pdf_filename in pdf_files:
        pdf_path = os.path.join(DOCS_DIR, pdf_filename)
        print(f"Processing PDF: {pdf_filename}")
        reader = PdfReader(pdf_path)
        
        for page_idx, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""
            # Split page text into distinct paragraphs
            paragraphs = [p.strip() for p in page_text.split("\n\n") if len(p.strip()) > 25]
            
            # If standard splitting gives very few blocks, fall back to line splits
            if not paragraphs:
                paragraphs = [page_text.strip()]

            for para_idx, p in enumerate(paragraphs):
                chunk_id = f"{pdf_filename}_p{page_idx+1}_c{para_idx}"
                all_chunks.append({
                    "id": chunk_id,
                    "text": p,
                    "metadata": {
                        "document": pdf_filename,
                        "page": page_idx + 1
                    }
                })
                
    return all_chunks
    
def build_db():
    chunks = extract_chunks()
    if not chunks:
        print("No content to index. Make sure PDFs are in the docs/ folder.")
        return

    print(f"Extracted {len(chunks)} text chunks. Loading local embedding model...")
    
    # 100% free CPU-based local sentence transformer embeddings
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    
    # Clean recreate of collection
    try:
        client.delete_collection("shopfloor_docs")
    except Exception:
        pass

    collection = client.create_collection(
        name="shopfloor_docs",
        embedding_function=emb_fn
    )

    print("Indexing chunks into Chroma vector DB...")
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks]
    )

    print(f"SUCCESS: Knowledge base built and saved in '{CHROMA_DIR}'!")

if __name__ == "__main__":
    build_db()