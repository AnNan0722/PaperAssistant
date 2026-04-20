from vector_store import VectorStore
from config import Config
from chunker import Chunk
from embedding import get_embeddings

class Retriever:

    def __init__(self, vector_store: VectorStore, config: Config):
        self.vector_store = vector_store
        self.config = config
    def retriever(self, query: str) -> list[tuple[Chunk, float]]:
        embedding = get_embeddings(
            [query],
            api_key=self.config.openai_api_key,
            base_url=self.config.openai_base_url,
            model=self.config.embedding_model
        )
        
        return self.vector_store.search(embedding[0],top_k=self.config.top_k)