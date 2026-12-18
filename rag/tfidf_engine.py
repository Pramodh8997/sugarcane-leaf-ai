"""
Lightweight, portable TF-IDF vector similarity engine
Serializes to pure JSON / dictionary structure without class pickling dependency.
"""

import math
import json
from pathlib import Path
from collections import Counter
from typing import List, Dict, Tuple
import numpy as np

class SimpleTfidfEngine:
    def __init__(self, texts: List[str] = None):
        self.vocab = {}
        self.idf = {}
        self.doc_vectors = []
        if texts:
            self._fit(texts)

    def _fit(self, texts: List[str]):
        doc_freqs = Counter()
        docs_words = []
        
        for doc in texts:
            words = [w.strip(".,;:()[]\"'!?").lower() for w in doc.split() if len(w) > 2]
            docs_words.append(words)
            unique_words = set(words)
            for w in unique_words:
                doc_freqs[w] += 1
                
        for idx, word in enumerate(doc_freqs.keys()):
            self.vocab[word] = idx
            
        N = len(texts)
        self.idf = {w: math.log((N + 1) / (df + 1)) + 1.0 for w, df in doc_freqs.items()}
        
        vecs = []
        for words in docs_words:
            vec = np.zeros(len(self.vocab), dtype=np.float32)
            tf = Counter(words)
            total = len(words) or 1
            for w, count in tf.items():
                if w in self.vocab:
                    vec[self.vocab[w]] = (count / total) * self.idf[w]
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            vecs.append(vec.tolist())
        self.doc_vectors = vecs

    def query(self, query_text: str, top_k: int = 3) -> List[Tuple[int, float]]:
        if not self.doc_vectors or not self.vocab:
            return []
            
        words = [w.strip(".,;:()[]\"'!?").lower() for w in query_text.split() if len(w) > 2]
        q_vec = np.zeros(len(self.vocab), dtype=np.float32)
        tf = Counter(words)
        total = len(words) or 1
        for w, count in tf.items():
            if w in self.vocab:
                q_vec[self.vocab[w]] = (count / total) * self.idf.get(w, 1.0)
        norm = np.linalg.norm(q_vec)
        if norm > 0:
            q_vec = q_vec / norm
            
        doc_matrix = np.array(self.doc_vectors, dtype=np.float32)
        scores = np.dot(doc_matrix, q_vec)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def save(self, filepath: Path):
        data = {
            "vocab": self.vocab,
            "idf": self.idf,
            "doc_vectors": self.doc_vectors
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, filepath: Path):
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        engine = cls()
        engine.vocab = data.get("vocab", {})
        engine.idf = data.get("idf", {})
        engine.doc_vectors = data.get("doc_vectors", [])
        return engine
