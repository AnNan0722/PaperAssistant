from openai import OpenAI
from config import Config


def chat_completion(messages: list[dict], config: Config) -> str:
    """非流式：等全部生成完，返回完整字符串。Map阶段等场景用这个。"""
    client = OpenAI(api_key=config.openai_api_key, base_url=config.openai_base_url)
    system_msg = {"role": "system", "content": f"Always respond in {config.language}."}
    messages = [system_msg] + messages
    resp = client.chat.completions.create(
        model=config.chat_model,
        messages=messages,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )
    return resp.choices[0].message.content or ""


def chat_completion_stream(messages: list[dict], config: Config):
    """流式：yield 一段段文本。UI 层用 st.write_stream() 消费。"""
    client = OpenAI(api_key=config.openai_api_key, base_url=config.openai_base_url)
    system_msg = {"role": "system", "content": f"Always respond in {config.language}."}
    messages = [system_msg] + messages
    resp = client.chat.completions.create(
        model=config.chat_model,
        messages=messages,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        stream=True,
   
    )
    for chunk in resp:
        text = chunk.choices[0].delta.content
        if text:
            yield text

