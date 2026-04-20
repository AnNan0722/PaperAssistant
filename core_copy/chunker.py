from dataclasses import dataclass
import tiktoken
@dataclass
class Chunk:
    text: str
    metadata: dict

MODEL_TO_ENCODING = {
    "qwen3.6-plus": "cl100k_base",
    "qwen-max": "cl100k_base",
    "qwen-turbo": "cl100k_base",
    # ... 其他Qwen模型
}
def get_encoding_safe(model: str):
    if model in MODEL_TO_ENCODING:
        return tiktoken.encoding_for_model(MODEL_TO_ENCODING[model])
    else:
        return tiktoken.encoding_for_model(model)
def split_text(pages: list[dict],chunk_size: int = 500, overlap = 50):
    """Split page texts into overlapping chunks with metadata"""
    enc = get_encoding_safe("qwen3.6-plus")
    chunks = []
    for page in pages:
        text = page["text"]
        if not text.strip():
            continue
        tokens = enc(text)
        start = 0
        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            chunk_text = enc.decode(tokens[start:end])
            chunks.append(Chunk(
                text= chunk_text,
                metadata={"page_num": page["page_num"], "chunk_index":len(chunks)}
                )
            )
            if end >= len(tokens):
                break
            start += chunk_size - overlap

    return chunks