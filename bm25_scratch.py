import math
from collections import Counter
import re

class ScratchBM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.docs = []
        self.doc_freqs = []
        self.idf = {}
        self.doc_len = []
        self.avgdl = 0
        print(f"[BM25 Scratch] Initialized with k1={k1}, b={b}")

    def tokenize_scratch(self, text):
        
        return re.findall(r'\w+', text.lower())

    def fit_scratch(self, documents):
        """Build BM25 index from scratch"""
        self.docs = documents
        self.doc_len = [len(self.tokenize_scratch(doc)) for doc in documents]
        self.avgdl = sum(self.doc_len) / len(self.doc_len) if self.doc_len else 0

        
        df = {}
        for doc in documents:
            tokens = set(self.tokenize_scratch(doc))
            for token in tokens:
                df[token] = df.get(token, 0) + 1

        
        N = len(documents)
        for token, freq in df.items():
            self.idf[token] = math.log((N - freq + 0.5) / (freq + 0.5) + 1)

        self.doc_freqs = [Counter(self.tokenize_scratch(doc)) for doc in documents]
        print(f"[BM25 Scratch] Indexed {N} docs, AvgDL={self.avgdl:.2f}, Vocab={len(self.idf)}")

    def search_scratch(self, query, k=5):
        """Search using BM25 formula from scratch"""
        tokens = self.tokenize_scratch(query)
        scores = []
        for idx, doc_freq in enumerate(self.doc_freqs):
            score = 0
            for token in tokens:
                if token not in doc_freq:
                    continue
                tf = doc_freq[token]
                idf = self.idf.get(token, 0)
                
                numerator = idf * tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * self.doc_len[idx] / self.avgdl)
                score += numerator / denominator
            scores.append((score, idx))

        scores.sort(reverse=True)
        results = []
        for score, i in scores[:k]:
            results.append({"text": self.docs[i], "score": score, "id": i})
        return results


if __name__ == "__main__":
    docs = ["HR policy has 20 casual leaves", "Aditya knows Python and Java", "Company holiday is on Monday"]
    bm25 = ScratchBM25()
    bm25.fit_scratch(docs)
    res = bm25.search_scratch("holiday leaves")
    print(res)