from config import Config
from openai import OpenAI

def chat_completion(messages: list[dict], config: Config) -> str:
    client = OpenAI(api_key=config.openai_api_key,base_url=config.openai_base_url)
    resp = client.chat.completions.create(
        messages=messages,
        model=config.chat_model,
        temperature=config.temperature,
        max_tokens=config.max_tokens
    )
    return resp.choices[0].message.content or ""