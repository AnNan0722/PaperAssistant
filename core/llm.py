from openai import OpenAI
from config import Config


def chat_completion(messages: list[dict], config: Config) -> str:
    client = OpenAI(api_key=config.openai_api_key, base_url=config.openai_base_url)
    resp = client.chat.completions.create(
        model=config.chat_model,
        messages=messages,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )
    return resp.choices[0].message.content or ""
