from pathlib import Path
from core.llm import chat_completion
from config import Config
import tiktoken

PROMPT_TEMPLATE = (Path(__file__).parent.parent / "prompts" / "extract.txt").read_text(encoding="utf-8")

AVAILABLE_FIELDS = [
    "Research Objective / 研究目标",
    "Methodology / 研究方法",
    "Datasets / 数据集",
    "Evaluation Metrics / 评估指标",
    "Key Results / 关键结果",
    "Contributions / 主要贡献",
    "Limitations / 局限性",
    "Future Work / 未来工作",
]


def extract_info(full_text: str, fields: list[str], config: Config) -> str:
    enc = tiktoken.encoding_for_model(config.chat_model)
    tokens = enc.encode(full_text)
    max_input = 12000
    if len(tokens) > max_input:
        full_text = enc.decode(tokens[:max_input])

    fields_str = "\n".join(f"- {f}" for f in fields)
    prompt = PROMPT_TEMPLATE.replace("{fields}", fields_str).replace("{content}", full_text)
    messages = [{"role": "user", "content": prompt}]
    return chat_completion(messages, config)
