# Hybrid RAG Knowledge Assistant

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-qwen2.5%3A1.5b-black)
![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-orange)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)

A **100% offline, privacy-first Retrieval-Augmented Generation (RAG)** application for enterprise PDF question-answering. Upload any PDF document and ask natural-language questions to receive accurate, grounded answers with exact source citations—running locally with **zero external API costs** and **no internet dependency**.

---

## Why This Project Stands Out

- **Hybrid Search Architecture:** Combines dense semantic vector search (**ChromaDB**) with sparse keyword matching (**BM25**) to capture both conceptual meaning and exact terminology (acronyms, IDs, financial figures).
- **Cross-Encoder Reranking:** Re-scores merged retrieval candidates to pass only the highest-relevance context chunks to the LLM, sharply reducing hallucinations.
- **100% Offline LLM Inference:** Runs locally using **Ollama (`qwen2.5:1.5b`)**, keeping sensitive company documents completely private.
- **Strict Grounding & Citations:** Automatically deduplicates and returns exact source citations for every generated answer.
- **Production-Ready API + Minimal UI:** Exposes clean REST endpoints via **FastAPI** (`GET /health`, `POST /upload`, `POST /ask`) alongside a lightweight landing page (`/`) and interactive chat interface (`/app`).
- **Portable Deployment:** Containerized with **Docker** (`python:3.12-slim`) for consistent runs across local machines and cloud VMs.

---

## System Architecture

```text
PDF Upload (POST /upload)
        │
        ▼
  Text Extraction (PyMuPDF) & Chunking
        │
        ├──► ChromaDB (Dense Vector Embeddings)
        └──► BM25 Index (Exact Keyword Matching)

User Question (POST /ask)
        │
        ├──► Vector Search (ChromaDB) ──┐
        └──► Keyword Search (BM25)  ────┼──► Cross-Encoder Reranker
                                        │            │
                                        │            ▼
                                        │    Top Relevant Chunks
                                        │            │
                                        │            ▼
                                        │   Ollama (qwen2.5:1.5b)
                                        │            │
                                        │            ▼
                                        └──► Answer + Source Citations


