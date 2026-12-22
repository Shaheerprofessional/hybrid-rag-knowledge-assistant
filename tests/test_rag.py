import os
import sys

sys.path.insert(0, os.path.abspath("src"))

from retriever import HybridRetriever

def test_retrieval_returns_citations():
    retriever = HybridRetriever()
    results = retriever.retrieve("forward-looking statements", final_k=3)
    assert len(results) == 3
    assert all("source" in r["metadata"] and "page" in r["metadata"] for r in results)

def test_retrieval_hits_expected_document():
    retriever = HybridRetriever()
    results = retriever.retrieve("Bank of America forward-looking statements", final_k=5)
    sources = [r["metadata"]["source"] for r in results]
    assert "NYSE_BAC_2025.pdf" in sources