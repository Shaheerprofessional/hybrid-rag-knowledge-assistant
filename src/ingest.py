import os
import pickle
import fitz  # PyMuPDF
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

RAW_DOCS_DIR = "data/raw_docs"
CHROMA_DIR = "data/chroma_db"
BM25_PATH = "data/bm25_chunks.pkl"
COLLECTION_NAME = "enterprise_docs"

def load_and_chunk_pdfs():
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = []
    for filename in os.listdir(RAW_DOCS_DIR):
        if not filename.endswith(".pdf"):
            continue
        path = os.path.join(RAW_DOCS_DIR, filename)
        doc = fitz.open(path)
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if not text:
                continue
            for idx, piece in enumerate(splitter.split_text(text)):
                chunks.append({
                    "id": f"{filename}_p{page_num}_c{idx}",
                    "text": piece,
                    "metadata": {"source": filename, "page": page_num}
                })
    return chunks

def main():
    chunks = load_and_chunk_pdfs()
    if not chunks:
        print("No PDFs found in data/raw_docs/. Add at least one PDF and retry.")
        return

    print(f"Loaded {len(chunks)} chunks. Generating embeddings...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(texts, show_progress_bar=True).tolist()

    # Save to ChromaDB (Dense Vector Store)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)
    # Insert into ChromaDB in batches of 500 to avoid the max batch size limit
    batch_size = 500
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        collection.add(
            ids=[c["id"] for c in batch],
            documents=texts[i : i + batch_size],
            metadatas=[c["metadata"] for c in batch],
            embeddings=embeddings[i : i + batch_size],
        )
    

    # Save chunks for BM25 (Keyword Search)
    with open(BM25_PATH, "wb") as f:
        pickle.dump(chunks, f)

    print(f"Success! Indexed {len(chunks)} chunks into ChromaDB and BM25.")

if __name__ == "__main__":
    main()