from ollama import chat
from retriever import HybridRetriever

MODEL_NAME = "qwen2.5:1.5b"

SYSTEM_PROMPT = """You are an accurate enterprise knowledge assistant.
Answer the user's question using ONLY the provided context excerpts.
Rules:
1. Always include inline citations in the format [filename, p. X].
2. If the answer is not in the context, reply: "I don't have enough context in the documents to answer this."
3. Be concise, clear, and factual. Do not make up information."""

class RAGGenerator:
    def __init__(self, model_name: str = MODEL_NAME):
        self.retriever = HybridRetriever()
        self.model_name = model_name

    def answer(self, query: str):
        chunks = self.retriever.retrieve(query)
        context_blocks = []
        for c in chunks:
            src = c["metadata"]["source"]
            page = c["metadata"]["page"]
            context_blocks.append(f"[{src}, p. {page}]\n{c['text']}")
        context = "\n\n---\n\n".join(context_blocks)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"},
        ]
        response = chat(model=self.model_name, messages=messages)
        return {
            "answer": response.message.content,
            "citations": [f"{c['metadata']['source']}, p. {c['metadata']['page']}" for c in chunks],
        }

if __name__ == "__main__":
    rag = RAGGenerator()
    while True:
        q = input("\nAsk a question (or type 'exit' to quit): ")
        if q.lower().strip() == "exit":
            break
        result = rag.answer(q)
        print("\nAnswer:\n" + result["answer"])
        print("\nSources used:", set(result["citations"]))