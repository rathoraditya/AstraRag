from sentence_transformers import SentenceTransformer
import numpy as np

class ScratchEmbedder:
    def __init__(self, model_name="BAAI/bge-base-en-v1.5"):
        print(f"[Embedder] Loading local model {model_name}... (No API, 100% local)")
        
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        print(f"[Embedder] Model loaded. Dim={self.dim}")

    def embed_scratch(self, texts):
        """
        From scratch: We convert text to vectors using local BGE model.
        We manually normalize for cosine similarity.
        """
        embeddings = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / norms
        print(f"[Embedder] Embedded {len(texts)} texts -> Shape {embeddings.shape}")
        return embeddings

    def embed_query_scratch(self, query):
        
        query = f"Represent this sentence for searching relevant passages: {query}"
        return self.embed_scratch([query])


if __name__ == "__main__":
    embedder = ScratchEmbedder()
    test_chunks = ["HR policy says 20 holidays", "Resume of Aditya has Python skills"]
    embs = embedder.embed_scratch(test_chunks)
    print(embs[0][:5]) 