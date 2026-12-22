import os
import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from generator import RAGGenerator
from ingest import main as run_ingestion

RAW_DOCS_DIR = "data/raw_docs"
os.makedirs(RAW_DOCS_DIR, exist_ok=True)

BASE_DIR = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="Enterprise Hybrid RAG API",
    description="Offline Hybrid Search (ChromaDB + BM25 + Cross-Encoder) with local Ollama generation.",
    version="1.0.0",
)

# Load models once when the server starts
rag = RAGGenerator()


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[str]


HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Enterprise Knowledge Assistant</title>
  <style>
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #f4f6f9;
      margin: 0;
      padding: 24px;
      color: #1f2937;
    }
    .container {
      max-width: 780px;
      margin: 0 auto;
      background: #ffffff;
      border-radius: 12px;
      padding: 24px;
      box-shadow: 0 4px 16px rgba(0, 0, 0, 0.06);
    }
    h1 {
      margin-top: 0;
      font-size: 22px;
      color: #111827;
    }
    .upload-box {
      border: 2px dashed #cbd5e1;
      border-radius: 10px;
      padding: 16px;
      background: #f8fafc;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 18px;
      flex-wrap: wrap;
    }
    .upload-box input[type="file"] {
      font-size: 14px;
    }
    button {
      background: #2563eb;
      color: #fff;
      border: none;
      padding: 9px 16px;
      border-radius: 8px;
      font-size: 14px;
      cursor: pointer;
      font-weight: 500;
    }
    button:hover { background: #1d4ed8; }
    button:disabled { background: #94a3b8; cursor: not-allowed; }
    #status {
      font-size: 13px;
      color: #475569;
      margin-bottom: 16px;
      min-height: 18px;
    }
    #chat-box {
      border: 1px solid #e2e8f0;
      border-radius: 10px;
      padding: 14px;
      height: 360px;
      overflow-y: auto;
      background: #fcfdff;
      margin-bottom: 14px;
    }
    .msg {
      margin-bottom: 12px;
      padding: 10px 14px;
      border-radius: 10px;
      line-height: 1.5;
      font-size: 14px;
      white-space: pre-wrap;
    }
    .user {
      background: #dbeafe;
      margin-left: 18%;
      text-align: right;
    }
    .bot {
      background: #f1f5f9;
      margin-right: 12%;
    }
    .citations {
      margin-top: 6px;
      font-size: 12px;
      color: #475569;
      font-weight: 500;
    }
    .input-row {
      display: flex;
      gap: 10px;
    }
    .input-row input {
      flex: 1;
      padding: 10px 12px;
      border: 1px solid #cbd5e1;
      border-radius: 8px;
      font-size: 14px;
    }
  </style>
</head>
<body>
  <div class="container">
    <h1>Enterprise Knowledge Assistant </h1>

    <div class="upload-box">
      <input type="file" id="pdfInput" accept=".pdf" />
      <button id="uploadBtn" onclick="uploadPDF()">Upload & Index PDF</button>
    </div>
    <div id="status">Ready. Ask a question about your indexed PDFs or upload a new one.</div>

    <div id="chat-box"></div>

    <div class="input-row">
      <input type="text" id="questionInput" placeholder="Ask a question about the PDF..." onkeydown="if(event.key==='Enter') askQuestion()" />
      <button id="askBtn" onclick="askQuestion()">Ask</button>
    </div>
  </div>

  <script>
    async function uploadPDF() {
      const fileInput = document.getElementById("pdfInput");
      const status = document.getElementById("status");
      const btn = document.getElementById("uploadBtn");

      if (!fileInput.files.length) {
        status.textContent = "Please choose a PDF file first.";
        return;
      }

      const formData = new FormData();
      formData.append("file", fileInput.files[0]);

      btn.disabled = true;
      status.textContent = "Uploading and indexing PDF (this may take a minute on CPU)...";

      try {
        const res = await fetch("/upload", { method: "POST", body: formData });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Upload failed");
        status.textContent = data.message;
      } catch (err) {
        status.textContent = "Error: " + err.message;
      } finally {
        btn.disabled = false;
      }
    }

    async function askQuestion() {
      const input = document.getElementById("questionInput");
      const chatBox = document.getElementById("chat-box");
      const btn = document.getElementById("askBtn");
      const question = input.value.trim();
      if (!question) return;

      chatBox.innerHTML += `<div class="msg user">${escapeHtml(question)}</div>`;
      input.value = "";
      btn.disabled = true;

      const loadingId = "loading-" + Date.now();
      chatBox.innerHTML += `<div class="msg bot" id="${loadingId}">Thinking...</div>`;
      chatBox.scrollTop = chatBox.scrollHeight;

      try {
        const res = await fetch("/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Request failed");

        const cites = data.citations && data.citations.length
          ? `<div class="citations">Sources: ${data.citations.join(" | ")}</div>`
          : "";

        document.getElementById(loadingId).innerHTML = `${escapeHtml(data.answer)}${cites}`;
      } catch (err) {
        document.getElementById(loadingId).textContent = "Error: " + err.message;
      } finally {
        btn.disabled = false;
        chatBox.scrollTop = chatBox.scrollHeight;
      }
    }

    function escapeHtml(text) {
      const div = document.createElement("div");
      div.textContent = text;
      return div.innerHTML;
    }
  </script>
</body>
</html>
"""


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "templates" / "index.html")


@app.get("/app", response_class=HTMLResponse)
def rag_app():
    return HTML_PAGE


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    global rag
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")

    save_path = os.path.join(RAW_DOCS_DIR, file.filename)
    with open(save_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Re-index documents and reload the retriever
    run_ingestion()
    rag = RAGGenerator()

    return {"message": f"Successfully uploaded and indexed {file.filename}!"}


@app.post("/ask", response_model=QueryResponse)
def ask_question(payload: QueryRequest):
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    result = rag.answer(payload.question)
    unique_citations = list(dict.fromkeys(result["citations"]))
    return QueryResponse(answer=result["answer"], citations=unique_citations)