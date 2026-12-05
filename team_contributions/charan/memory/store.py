"""
ConversationMemory: embedding-indexed store of past conversation turns,
used to supply "relevant memory" as an input to the reasoning module —
per the Review-2 methodology slide's design principle ("the reasoning
module takes the current statement, recent conversation, detected
emotion and relevant memory as input"). This is the "Memory module
(FAISS/ChromaDB)" PENDING roadmap item.

Backed by sentence-transformers for embeddings and FAISS (flat, exact,
inner-product-on-normalized-vectors = cosine similarity) for retrieval —
appropriate at conversation scale (hundreds to low thousands of turns per
user), where an approximate index would be premature.

Both dependencies are optional at import time: if `faiss` or
`sentence-transformers` aren't installed, `ConversationMemory.available`
is False and `add`/`retrieve` raise a clear error rather than the module
failing to import at all (same pattern as reasoning.llm_reasoner.LLMReasoner
for the `anthropic` package), so the rest of the codebase still works
without these installed.
"""

import json
import time
from dataclasses import asdict, dataclass, field
from typing import List, Optional


@dataclass
class MemoryTurn:
    text: str
    emotion: Optional[str] = None
    category: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
    metadata: dict = field(default_factory=dict)


class ConversationMemory:
    def __init__(self, embedding_model_name: str = "all-MiniLM-L6-v2"):
        self.embedding_model_name = embedding_model_name
        self.turns: List[MemoryTurn] = []
        self.available = False
        self._model = None
        self._index = None

        try:
            import faiss
            from sentence_transformers import SentenceTransformer

            self._faiss = faiss
            self._model = SentenceTransformer(embedding_model_name)
            self._dim = self._model.get_sentence_embedding_dimension()
            self._index = faiss.IndexFlatIP(self._dim)
            self.available = True
        except ImportError:
            pass  # `pip install faiss-cpu sentence-transformers` not done yet

    def _require_available(self):
        if not self.available:
            raise RuntimeError(
                "ConversationMemory needs `faiss-cpu` and `sentence-transformers` "
                "installed (see requirements.txt)."
            )

    def _embed(self, texts: List[str]):
        import numpy as np
        vectors = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return vectors.astype(np.float32)

    def add(
        self,
        text: str,
        emotion: Optional[str] = None,
        category: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> MemoryTurn:
        self._require_available()
        turn = MemoryTurn(text=text, emotion=emotion, category=category, metadata=metadata or {})
        vector = self._embed([text])
        self._index.add(vector)
        self.turns.append(turn)
        return turn

    def retrieve(self, query: str, top_k: int = 3) -> List[MemoryTurn]:
        """Return the top_k most semantically similar past turns to `query`,
        most similar first. Empty list if memory is empty or unavailable."""
        self._require_available()
        if not self.turns:
            return []

        query_vector = self._embed([query])
        k = min(top_k, len(self.turns))
        _scores, indices = self._index.search(query_vector, k)
        return [self.turns[i] for i in indices[0] if i != -1]

    def recent(self, n: int = 5) -> List[MemoryTurn]:
        """Return the last n turns in chronological order, regardless of
        relevance — for "recent conversation history" as distinct from
        "relevant memory" in the Section 4 design principle."""
        return self.turns[-n:]

    def save(self, path: str):
        """Persist turns (JSON) and the FAISS index (binary) as `<path>.json`
        and `<path>.faiss`."""
        self._require_available()
        with open(f"{path}.json", "w") as f:
            json.dump([asdict(t) for t in self.turns], f)
        self._faiss.write_index(self._index, f"{path}.faiss")

    def load(self, path: str):
        self._require_available()
        with open(f"{path}.json", "r") as f:
            self.turns = [MemoryTurn(**t) for t in json.load(f)]
        self._index = self._faiss.read_index(f"{path}.faiss")
