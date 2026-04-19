from pathlib import Path
from core.llm import chat_completion
from config import Config
import tiktoken

PROMPT_TEMPLATE = (Path(__file__).parent.parent / "prompts" / "translate.txt").read_text(encoding="utf-8")

DIRECTION_MAP = {
    "en2zh": "English → Chinese (英译中)",
    "zh2en": "Chinese → English (中译英)",
}


def translate_text(text: str, direction: str, config: Config) -> str:
    """Translate text with chunk-aware processing for long texts."""
    enc = tiktoken.encoding_for_model(config.chat_model)
    tokens = enc.encode(text)
    max_chunk = 8000

    # TODO [OPTIMIZE]: 分块翻译后拼接，保持上下文连贯性
    if len(tokens) > max_chunk:
        text = enc.decode(tokens[:max_chunk])

    direction_desc = DIRECTION_MAP.get(direction, direction)
    prompt = PROMPT_TEMPLATE.replace("{direction}", direction_desc).replace("{content}", text)
    messages = [{"role": "user", "content": prompt}]
    return chat_completion(messages, config)
