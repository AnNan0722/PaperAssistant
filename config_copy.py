from dotenv import load_dotenv
from dataclasses import dataclass, field
import os


load_dotenv()

@dataclass
class Config:
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_base_url: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", ""))
    embedding_model: str = "text-embedding-v4"
    chat_model: str = "qwen3.6-plus"
    chunk_size: int = 500
    chunk_overlap: int = 50
    temperature: int = 0.3
    max_tokens: int = 2000