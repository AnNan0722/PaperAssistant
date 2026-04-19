import numpy as np
from openai import OpenAI


def get_embeddings(texts: list[str], api_key: str, base_url: str, model: str = "text-embedding-v4") -> np.ndarray:
    """Batch embed texts via OpenAI API. Returns (N, dim) numpy array, L2-normalized."""
    client = OpenAI(api_key=api_key, base_url=base_url)
    batch_size = 20
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        resp = client.embeddings.create(input=batch, model=model)
        all_embeddings.extend([d.embedding for d in resp.data])
    arr = np.array(all_embeddings, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return arr / norms
