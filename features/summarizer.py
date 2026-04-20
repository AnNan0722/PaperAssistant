from pathlib import Path
from core.llm import chat_completion,chat_completion_stream
from config import Config
import tiktoken
from core.chunker import Chunk

PROMPT_TEMPLATE = (Path(__file__).parent.parent / "prompts" / "summarize.txt").read_text(encoding="utf-8")
PROMPT_MAP_TEMPLATE = (Path(__file__).parent.parent / "prompts" / "summarize_map.txt").read_text(encoding="utf-8")
# 在 summarizer.py 开头定义映射表
MODEL_TO_ENCODING = {
    "qwen3.6-plus": "o200k_base",   # 适用于较新模型
    "qwen-max": "o200k_base",
    "qwen-turbo": "cl100k_base",
    "qwen3.6-flash": "o200k_base",
    # 添加其他需要的映射
}

def get_tokenizer(model: str):
    if model in MODEL_TO_ENCODING:
        return tiktoken.get_encoding(MODEL_TO_ENCODING[model])
    else:
        return tiktoken.encoding_for_model(model)
def summarize_map(chunks, config, on_progress=None):
    """Map阶段：并发提取要点，返回合并后的文本。
    on_progress(done, total) 每完成一个 chunk 时回调。"""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _process_one(chunk):
        prompt = PROMPT_MAP_TEMPLATE.replace("{content}", chunk.text)
        messages = [{"role": "user", "content": prompt}]
        return chat_completion(messages, config)

    total = len(chunks)
    results = [None] * total
    done_count = 0

    with ThreadPoolExecutor(max_workers=min(8, total)) as pool:
        future_to_idx = {pool.submit(_process_one, c): i for i, c in enumerate(chunks)}
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            results[idx] = future.result()
            done_count += 1
            if on_progress:
                on_progress(done_count, total)

    return "\n\n".join(results)
    
def summarize_paper(full_text: str, chunks: list[Chunk], config: Config) -> str:
    """Generate a structured summary. Truncates if text exceeds token budget."""
    enc = get_tokenizer(config.chat_model)
    tokens = enc.encode(full_text)
    # TODO [OPTIMIZE]: 对超长论文使用 map-reduce 摘要策略，而非截断
    max_input = 12000
    print(f"[DEBUG] token count: {len(tokens)}, max_input: {max_input}")  # 看终端输出
    if len(tokens) > max_input:
        print(f"[DEBUG] Entering Map phase, {len(chunks)} chunks to process...")
        map_results = []
        for chunk in chunks:
            prompt = PROMPT_MAP_TEMPLATE.replace("{content}",chunk.text)
            messages = [{"role": "user","content":prompt}]
            result = chat_completion(messages,config)
            map_results.append(result)
        full_text = "\n\n".join(map_results)

    prompt = PROMPT_TEMPLATE.replace("{content}", full_text)
    messages = [{"role": "user", "content": prompt}]
    return chat_completion(messages, config)

def summarize_reduce_stream(text, config):
    """Reduce阶段：流式生成最终摘要"""
    prompt = PROMPT_TEMPLATE.replace("{content}", text)
    messages = [{"role": "user", "content": prompt}]
    yield from chat_completion_stream(messages, config)