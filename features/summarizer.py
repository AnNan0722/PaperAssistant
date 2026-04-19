from pathlib import Path
from core.llm import chat_completion
from config import Config
import tiktoken

PROMPT_TEMPLATE = (Path(__file__).parent.parent / "prompts" / "summarize.txt").read_text(encoding="utf-8")

# 在 summarizer.py 开头定义映射表
MODEL_TO_ENCODING = {
    "qwen3.6-plus": "o200k_base",   # 适用于较新模型
    "qwen-max": "o200k_base",
    "qwen-turbo": "cl100k_base",
    # 添加其他需要的映射
}

def get_tokenizer(model: str):
    if model in MODEL_TO_ENCODING:
        return tiktoken.get_encoding(MODEL_TO_ENCODING[model])
    else:
        return tiktoken.encoding_for_model(model)
def summarize_paper(full_text: str, config: Config) -> str:
    """Generate a structured summary. Truncates if text exceeds token budget."""
    enc = get_tokenizer(config.chat_model)
    tokens = enc.encode(full_text)
    # TODO [OPTIMIZE]: 对超长论文使用 map-reduce 摘要策略，而非截断
    max_input = 12000
    if len(tokens) > max_input:
        full_text = enc.decode(tokens[:max_input])

    prompt = PROMPT_TEMPLATE.replace("{content}", full_text)
    messages = [{"role": "user", "content": prompt}]
    return chat_completion(messages, config)
