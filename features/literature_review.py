from pathlib import Path
from core.llm import chat_completion,chat_completion_stream
from config import Config

PROMPT_TEMPLATE = (Path(__file__).parent.parent / "prompts" / "review.txt").read_text(encoding="utf-8")


def generate_review(paper_summaries: list[dict], topic: str, config: Config):
    """
    Generate a literature review from multiple paper summaries.
    paper_summaries: [{"title": str, "summary": str}, ...]

    TODO [OPTIMIZE]: 支持从多个已上传 PDF 自动提取摘要后生成综述
    """
    summaries_text = ""
    for i, p in enumerate(paper_summaries, 1):
        summaries_text += f"\n[{i}] {p['title']}\n{p['summary']}\n"

    prompt = PROMPT_TEMPLATE.replace("{topic}", topic).replace("{summaries}", summaries_text)
    messages = [{"role": "user", "content": prompt}]
    yield from chat_completion_stream(messages, config)
