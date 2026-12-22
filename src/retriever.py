import pickle
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

CHROMA_DIR = "data/chroma_db"
BM25_PATH = "data/bm25_chunks.pkl"
COLLECTION_NAME = "enterprise_docs"

class HybridRetriever:
    def __init__(self):
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

        # Load ChromaDB
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        self.collection = client.get_collection(COLLECTION_NAME)

        # Load BM25 index
        with open(BM25_PATH, "rb") as f:
            self.chunks = pickle.load(f)
        tokenized_corpus = [c["text"].lower().split() for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(self, query: str, top_k_candidates: int = 20, final_k: int = 5):
        # 1. Dense Vector Search (ChromaDB)
        query_emb = self.embedder.encode([query]).tolist()
        vec_res = self.collection.query(
            query_embeddings=query_emb,
            n_results=top_k_candidates
        )
        vec_hits = vec_res["ids"][0]

        # 2. Sparse Keyword Search (BM25)
        scores = self.bm25.get_scores(query.lower().split())
        bm25_top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:top_k_candidates]
        bm25_hits = [self.chunks[i]["id"] for i in bm25_top_indices]

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores = {}
        k_rrf = 60
        for rank, doc_id in enumerate(vec_hits):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (k_rrf + rank + 1)
        for rank, doc_id in enumerate(bm25_hits):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (k_rrf + rank + 1)

        top_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k_candidates]
        id_to_chunk = {c["id"]: c for c in self.chunks}
        candidates = [id_to_chunk[doc_id] for doc_id in top_ids if doc_id in id_to_chunk]

        # 4. Cross-Encoder Reranking
        pairs = [(query, c["text"]) for c in candidates]
        rerank_scores = self.reranker.predict(pairs)
        ranked = sorted(
            zip(candidates, rerank_scores), key=lambda x: x[1], reverse=True
        )
        return [item[0] for item in ranked[:final_k]]

if __name__ == "__main__":
    retriever = HybridRetriever()
    question = input("Enter a test question about your PDF: ")
    results = retriever.retrieve(question)
    print("\n--- Top 5 Retrieved Chunks ---")
    for i, r in enumerate(results, 1):
        print(f"\n[{i}] {r['metadata']['source']} (page {r['metadata']['page']})")
        print(r["text"][:300] + "...")