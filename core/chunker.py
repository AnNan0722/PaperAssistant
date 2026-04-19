from dataclasses import dataclass
import tiktoken


@dataclass
class Chunk:
    text: str
    metadata: dict


def split_text(pages: list[dict], chunk_size: int = 500, overlap: int = 50) -> list[Chunk]:
    """Split page texts into overlapping chunks with metadata."""
    enc = tiktoken.encoding_for_model("gpt-4o-mini")
    chunks = []
    for page in pages:
        text = page["text"]
        if not text.strip():
            continue
        tokens = enc.encode(text)
        start = 0
        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            chunk_text = enc.decode(tokens[start:end])
            chunks.append(Chunk(
                text=chunk_text,
                metadata={"page_num": page["page_num"], "chunk_index": len(chunks)},
            ))
            if end >= len(tokens):
                break
            start += chunk_size - overlap
    return chunks
