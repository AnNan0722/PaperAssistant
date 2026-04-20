from openai import OpenAI
from config import Config
c = Config()
client = OpenAI(api_key=c.openai_api_key, base_url=c.openai_base_url)
resp = client.chat.completions.create(model=c.chat_model, messages=[{'role':'user','content':'hello'}], stream=True)
for chunk in resp:
    text = chunk.choices[0].delta.content
    if text:
        print(text, end='', flush=True)
print()