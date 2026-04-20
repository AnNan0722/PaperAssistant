from pathlib import Path
from core.llm import chat_completion,chat_completion_stream
from config import Config
import tiktoken
from features.summarizer import get_tokenizer

PROMPT_TEMPLATE = (Path(__file__).parent.parent / "prompts" / "translate.txt").read_text(encoding="utf-8")

DIRECTION_MAP = {
    "en2zh": "English → Chinese (英译中)",
    "zh2en": "Chinese → English (中译英)",
}
def _split_text_by_tokens(text: str,enc, max_chunk: int) -> list[str]:
    """按段落边界切分，每块不超过 max_chunk tokens"""
    paragraphs = text.split("\n\n")
    chunks = []
    current = []
    current_len = 0
    for para in paragraphs:
        para_len = len(enc.encode(para))
        if current_len + para_len > max_chunk and current:
            chunks.append("\n".join(current))
            current = []
            current_len = 0
        current.append(para)
        current_len += para_len
    if current:
        chunks.append("\n".join(current))
    return chunks
def translate_text(text: str, direction: str, config: Config):
    enc = get_tokenizer(config.chat_model)
    tokens = enc.encode(text)
    max_chunk = 8000

    if len(tokens) <= max_chunk:
        # 短文本直接翻译
        direction_desc = DIRECTION_MAP.get(direction, direction)
        prompt = PROMPT_TEMPLATE.replace("{direction}", direction_desc).replace("{content}", text)
        messages = [{"role": "user", "content": prompt}]
        yield from chat_completion_stream(messages, config)
        return

    # 长文本分块翻译
    chunks = _split_text_by_tokens(text, enc, max_chunk)
    prev_tail = ""  # 前一块的最后几句，作为上下文

    for chunk in chunks:
        direction_desc = DIRECTION_MAP.get(direction, direction)
        context_hint = ""
        if prev_tail:
            context_hint = f"\n\n[Context from previous section (DO NOT translate this, just use it for coherence)]:\n{prev_tail}\n\n[Now translate the following]:\n"

        prompt = PROMPT_TEMPLATE.replace("{direction}", direction_desc).replace(
            "{content}", context_hint + chunk
        )
        messages = [{"role": "user", "content": prompt}]
        yield from chat_completion_stream(messages, config)
        yield "\n\n"  # chunk 之间加分隔

        # 取当前 chunk 最后 ~500 字符作为下一块的上下文
        prev_tail = chunk[-500:]
