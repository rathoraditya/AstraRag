import faiss
import numpy as np
import pickle
import os

class ScratchVectorStore:
    def __init__(self, dim=768):
        self.dim = dim
        
        self.index = faiss.IndexFlatL2(dim)
        self.documents = []
        print(f"[VectorStore Scratch] Created FAISS IndexFlatL2 dim={dim} - This is our own Qdrant")

    def add_scratch(self, embeddings, chunks):
        
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings.astype('float32'))
        self.documents.extend(chunks)
        print(f"[VectorStore Scratch] Added {len(chunks)} chunks. Total in DB: {self.index.ntotal}")

    def search_scratch(self, query_embedding, k=5):
        faiss.normalize_L2(query_embedding)
        scores, indices = self.index.search(query_embedding.astype('float32'), k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx!= -1:
                
                results.append({"text": self.documents[idx], "score": float(score), "id": int(idx)})
        return results

    def save_scratch(self, path="../data/scratch_db"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        faiss.write_index(self.index, f"{path}.index")
        with open(f"{path}.pkl", "wb") as f:
            pickle.dump(self.documents, f)
        print(f"[VectorStore Scratch] Saved to {path}")


if __name__ == "__main__":
    import numpy as np
    vs = ScratchVectorStore(dim=4)
    embs = np.array([[0.1,0.2,0.3,0.4],[0.4,0.3,0.2,0.1]], dtype='float32')
    vs.add_scratch(embs, ["doc1 text", "doc2 text"])
    q = np.array([[0.1,0.2,0.3,0.4]], dtype='float32')
    print(vs.search_scratch(q))