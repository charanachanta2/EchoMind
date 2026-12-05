"""
Personalized Memory Module
-----------------------------
FINAL PLAN:      Sentence-embedding model (e.g. all-MiniLM) + FAISS/ChromaDB,
                  storing selected preferences/context, not every turn.
PROTOTYPE STAGE: Real FAISS index (same library as the final plan) using
                  TF-IDF vectors as a stand-in for the neural sentence
                  embeddings -- this proves the retrieval mechanics
                  (store -> embed -> nearest-neighbour search -> return
                  relevant memories) end-to-end without needing an internet
                  download of a pretrained embedding model in this
                  environment.
"""
from dataclasses import dataclass, field
from typing import List
import numpy as np
import faiss
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class MemoryItem:
    text: str
    tag: str  # e.g. "preference", "context", "fact"


class VectorMemory:
    def __init__(self, dim: int = 64):
        self.dim = dim
        self.items: List[MemoryItem] = []
        self.vectorizer = TfidfVectorizer(max_features=dim)
        self.index = faiss.IndexFlatL2(dim)
        self._fitted = False

    def _embed(self, texts: List[str], fit: bool) -> np.ndarray:
        if fit:
            mat = self.vectorizer.fit_transform(texts).toarray()
            self._fitted = True
        else:
            mat = self.vectorizer.transform(texts).toarray()
        if mat.shape[1] < self.dim:
            mat = np.pad(mat, ((0, 0), (0, self.dim - mat.shape[1])))
        return mat.astype(np.float32)

    def add(self, text: str, tag: str = "context"):
        self.items.append(MemoryItem(text=text, tag=tag))
        all_texts = [i.text for i in self.items]
        vectors = self._embed(all_texts, fit=True)
        # Rebuild the index since re-fitting TF-IDF changes the vocabulary/dims.
        self.index = faiss.IndexFlatL2(self.dim)
        self.index.add(vectors)

    def retrieve(self, query: str, k: int = 2) -> List[MemoryItem]:
        if not self.items or not self._fitted:
            return []
        qvec = self._embed([query], fit=False)
        k = min(k, len(self.items))
        _, idxs = self.index.search(qvec, k)
        return [self.items[i] for i in idxs[0] if i != -1]


if __name__ == "__main__":
    mem = VectorMemory()
    mem.add("User prefers short, direct answers over long explanations.", tag="preference")
    mem.add("User is preparing for final semester project reviews.", tag="context")
    mem.add("User mentioned they get stressed before deadlines.", tag="preference")

    hits = mem.retrieve("I have a review coming up and I'm nervous.")
    for h in hits:
        print(h)
