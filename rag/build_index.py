"""
Sugarcane RAG Vector Index Builder
Generates dense vector embeddings using all-MiniLM-L6-v2 and builds a FAISS index,
with a robust fallback similarity index for offline/isolated environments.
"""

import os
import sys
import json
import math
import pickle
from pathlib import Path
from collections import Counter
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
DATA_DIR = BASE_DIR / "data" / "rag_corpus"
KNOWLEDGE_FILE = DATA_DIR / "sugarcane_knowledge.json"
CHUNKS_FILE = DATA_DIR / "sugarcane_chunks.json"
FAISS_INDEX_FILE = DATA_DIR / "sugarcane_faiss.index"
TFIDF_INDEX_FILE = DATA_DIR / "sugarcane_tfidf.pkl"

def load_or_generate_corpus():
    if not KNOWLEDGE_FILE.exists():
        print(f"Corpus file not found. Generating from scripts/build_rag_corpus.py...")
        from scripts.build_rag_corpus import build_corpus
        build_corpus()
        
    with open(KNOWLEDGE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def create_chunks(corpus_items):
    """
    Transforms structured agronomic entries into retrievable passage chunks.
    """
    chunks = []
    chunk_id = 0
    
    for item in corpus_items:
        disease = item.get("disease", "General")
        title = item.get("title", "")
        content = item.get("content", "")
        symptoms = item.get("symptoms", [])
        management = item.get("management", {})
        source = item.get("source", "TNAU / Kaggle")
        source_url = item.get("source_url", "")
        
        # Primary descriptive chunk
        symptom_str = "; ".join(symptoms) if isinstance(symptoms, list) else str(symptoms)
        chunk_1 = {
            "chunk_id": chunk_id,
            "disease": disease,
            "title": title,
            "text": f"{title}\nDisease: {disease}\nDetails: {content}\nDiagnostic Symptoms: {symptom_str}",
            "source": source,
            "source_url": source_url,
            "type": "symptom_description"
        }
        chunks.append(chunk_1)
        chunk_id += 1
        
        # Treatment / Management chunk
        if management:
            mgmt_text = []
            if "cultural" in management:
                mgmt_text.append(f"Cultural Control: {management['cultural']}")
            if "chemical" in management:
                mgmt_text.append(f"Chemical Spray / Sett Treatment: {management['chemical']}")
            if "biological" in management:
                mgmt_text.append(f"Biological Control: {management['biological']}")
            if "resistant_varieties" in management:
                mgmt_text.append(f"Recommended Resistant Varieties: {management['resistant_varieties']}")
            
            chunk_2 = {
                "chunk_id": chunk_id,
                "disease": disease,
                "title": f"{disease} - Comprehensive Agronomic Management & Chemical Dosages",
                "text": f"Management and Treatment Protocols for {disease}:\n" + "\n".join(mgmt_text),
                "source": source,
                "source_url": source_url,
                "type": "treatment_guidelines"
            }
            chunks.append(chunk_2)
            chunk_id += 1
            
    return chunks

class SimpleTfidfEngine:
    """Lightweight TF-IDF fallback that runs everywhere without external C-extensions."""
    def __init__(self, texts):
        self.texts = texts
        self.doc_freqs = Counter()
        self.docs_words = []
        self.vocab = {}
        
        for doc in texts:
            words = [w.strip(".,;:()[]\"'!?").lower() for w in doc.split() if len(w) > 2]
            self.docs_words.append(words)
            unique_words = set(words)
            for w in unique_words:
                self.doc_freqs[w] += 1
                
        # Vocabulary mapping
        for idx, word in enumerate(self.doc_freqs.keys()):
            self.vocab[word] = idx
            
        N = len(texts)
        self.idf = {w: math.log((N + 1) / (df + 1)) + 1.0 for w, df in self.doc_freqs.items()}
        
        # Compute doc vectors
        self.doc_vectors = []
        for words in self.docs_words:
            vec = np.zeros(len(self.vocab), dtype=np.float32)
            tf = Counter(words)
            total = len(words) or 1
            for w, count in tf.items():
                if w in self.vocab:
                    vec[self.vocab[w]] = (count / total) * self.idf[w]
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            self.doc_vectors.append(vec)
        self.doc_vectors = np.array(self.doc_vectors)

    def query(self, query_text, top_k=3):
        words = [w.strip(".,;:()[]\"'!?").lower() for w in query_text.split() if len(w) > 2]
        q_vec = np.zeros(len(self.vocab), dtype=np.float32)
        tf = Counter(words)
        total = len(words) or 1
        for w, count in tf.items():
            if w in self.vocab:
                q_vec[self.vocab[w]] = (count / total) * self.idf[w]
        norm = np.linalg.norm(q_vec)
        if norm > 0:
            q_vec = q_vec / norm
        scores = np.dot(self.doc_vectors, q_vec)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

from rag.tfidf_engine import SimpleTfidfEngine
TFIDF_INDEX_FILE = DATA_DIR / "sugarcane_tfidf.json"

def build_index():
    print("Building Sugarcane RAG Vector Index...")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    corpus_items = load_or_generate_corpus()
    chunks = create_chunks(corpus_items)
    
    # Save chunk metadata
    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
    print(f"Generated {len(chunks)} retrievable text chunks into {CHUNKS_FILE}")
    
    texts = [c["text"] for c in chunks]
    
    # Always save portable TF-IDF engine for guaranteed fallback
    tfidf_engine = SimpleTfidfEngine(texts)
    tfidf_engine.save(TFIDF_INDEX_FILE)
    print(f"Saved portable TF-IDF vector index to {TFIDF_INDEX_FILE}")
    
    # Attempt FAISS + Sentence Transformers embedding
    faiss_built = False
    try:
        from sentence_transformers import SentenceTransformer
        import faiss
        
        print("Loading all-MiniLM-L6-v2 embedding model...")
        model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension) # Inner Product on normalized vectors = Cosine Similarity
        index.add(embeddings)
        
        faiss.write_index(index, str(FAISS_INDEX_FILE))
        print(f"Successfully built FAISS vector database with {index.ntotal} entries at: {FAISS_INDEX_FILE}")
        faiss_built = True
    except Exception as e:
        print(f"Notice: Sentence-Transformers / FAISS not loaded ({e}).")
        print("TF-IDF fallback index is ready and fully functional!")
        
    return {
        "chunks_count": len(chunks),
        "faiss_built": faiss_built,
        "tfidf_built": True,
        "chunks_file": str(CHUNKS_FILE)
    }

if __name__ == "__main__":
    build_index()
