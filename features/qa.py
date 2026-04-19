from pathlib import Path
from core.retriever import Retriever
from core.llm import chat_completion
from config import Config

PROMPT_TEMPLATE = (Path(__file__).parent.parent / "prompts" / "qa.txt").read_text(encoding="utf-8")


def answer_question(query: str, retriever: Retriever, config: Config) -> dict:
    """RAG Q&A: retrieve context chunks then generate answer with citations."""
    results = retriever.retrieve(query)
    context_parts = []
    sources = []
    for chunk, score in results:
        page = chunk.metadata["page_num"]
        context_parts.append(f"[Page {page}]: {chunk.text}")
        sources.append({"page_num": page, "score": score, "text": chunk.text[:200]})

    context = "\n\n".join(context_parts)
    system_prompt = PROMPT_TEMPLATE.replace("{context}", context)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]
    answer = chat_completion(messages, config)
    return {"answer": answer, "sources": sources}
