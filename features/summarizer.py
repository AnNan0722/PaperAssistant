from pathlib import Path
from core.llm import chat_completion
from config import Config
import tiktoken

PROMPT_TEMPLATE = (Path(__file__).parent.parent / "prompts" / "summarize.txt").read_text(encoding="utf-8")


def summarize_paper(full_text: str, config: Config) -> str:
    """Generate a structured summary. Truncates if text exceeds token budget."""
    enc = tiktoken.encoding_for_model(config.chat_model)
    tokens = enc.encode(full_text)
    # TODO [OPTIMIZE]: 对超长论文使用 map-reduce 摘要策略，而非截断
    max_input = 12000
    if len(tokens) > max_input:
        full_text = enc.decode(tokens[:max_input])

    prompt = PROMPT_TEMPLATE.replace("{content}", full_text)
    messages = [{"role": "user", "content": prompt}]
    return chat_completion(messages, config)
