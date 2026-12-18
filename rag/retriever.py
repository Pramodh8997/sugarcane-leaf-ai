
"""
Sugarcane RAG Knowledge Retriever

Retrieves relevant sugarcane disease knowledge using FAISS or TF-IDF,
with a keyword-search fallback. Preserves source metadata and supports
optional relevance filtering.
"""

import json
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

BASE_DIR = Path(__file__).resolve().parent.parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

DATA_DIR = BASE_DIR / "data" / "rag_corpus"
CHUNKS_FILE = DATA_DIR / "sugarcane_chunks.json"
FAISS_INDEX_FILE = DATA_DIR / "sugarcane_faiss.index"
TFIDF_INDEX_FILE = DATA_DIR / "sugarcane_tfidf.json"

from rag.tfidf_engine import SimpleTfidfEngine


class SugarcaneRetriever:
    def __init__(self):
        self.chunks = []
        self.faiss_index = None
        self.embedding_model = None
        self.tfidf_engine = None
        self._initialize()

    def _initialize(self):
        """Load the knowledge corpus and available retrieval indexes."""

        if not CHUNKS_FILE.exists():
            print(f"RAG knowledge file not found: {CHUNKS_FILE}")
            return

        try:
            with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
                self.chunks = json.load(file)

            if not isinstance(self.chunks, list):
                print("RAG corpus must contain a JSON list.")
                self.chunks = []
                return

        except (OSError, json.JSONDecodeError) as error:
            print(f"Unable to load RAG corpus: {error}")
            self.chunks = []
            return

        # Attempt FAISS retrieval when its index is available.
        try:
            import faiss
            from sentence_transformers import SentenceTransformer

            if FAISS_INDEX_FILE.exists():
                self.faiss_index = faiss.read_index(
                    str(FAISS_INDEX_FILE)
                )
                self.embedding_model = SentenceTransformer(
                    "all-MiniLM-L6-v2"
                )
                print("RAG: FAISS index loaded.")

        except Exception as error:
            print(f"RAG: FAISS unavailable; checking TF-IDF. ({error})")
            self.faiss_index = None
            self.embedding_model = None

        # Load the existing TF-IDF fallback.
        if TFIDF_INDEX_FILE.exists():
            try:
                self.tfidf_engine = SimpleTfidfEngine.load(
                    TFIDF_INDEX_FILE
                )
                print("RAG: TF-IDF index loaded.")

            except Exception as error:
                print(f"RAG: Unable to load TF-IDF index: {error}")

        if self.faiss_index is None and self.tfidf_engine is None:
            print("RAG warning: No retrieval index is available.")

    @staticmethod
    def _matches_disease(chunk, disease_filter):
        """Match a disease filter against the document's disease field."""

        if not disease_filter:
            return True

        disease = str(chunk.get("disease", ""))
        return disease_filter.strip().lower() in disease.lower()

    @staticmethod
    def _prepare_result(chunk, score):
        """Copy a chunk while preserving its source and other metadata."""

        result = dict(chunk)
        result["similarity_score"] = round(float(score), 4)

        # Normalize source fields without inventing source information.
        result.setdefault("source", "Unknown")
        result.setdefault("source_url", "")
        result.setdefault("disease", "Unknown")
        result.setdefault("text", "")

        return result

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        disease_filter: Optional[str] = None,
        threshold: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant knowledge chunks.

        Args:
            query: Search question or disease-related query.
            top_k: Maximum number of results.
            disease_filter: Optional substring filter on the disease field.
            threshold: Minimum score required by the active retrieval engine.

        Returns:
            Retrieved documents with source metadata and similarity scores.

        Note:
            FAISS and TF-IDF scores may use different scales. Select a
            threshold appropriate for the active engine and validate it
            against representative queries before using it in production.
        """

        if not isinstance(query, str) or not query.strip():
            return []

        if not self.chunks:
            return []

        top_k = max(1, int(top_k))
        threshold = float(threshold)

        if threshold < 0:
            raise ValueError("threshold must be zero or greater")

        results = []

        # 1. Try FAISS semantic retrieval.
        if self.faiss_index is not None and self.embedding_model is not None:
            try:
                query_embedding = self.embedding_model.encode(
                    [query],
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                )

                fetch_k = min(max(top_k * 3, top_k), len(self.chunks))
                scores, indices = self.faiss_index.search(
                    query_embedding,
                    fetch_k,
                )

                for idx, score in zip(indices[0], scores[0]):
                    idx = int(idx)
                    score = float(score)

                    if idx < 0 or idx >= len(self.chunks):
                        continue

                    # Skip invalid scores and weak matches.
                    if score < threshold:
                        continue

                    chunk = self.chunks[idx]

                    if not self._matches_disease(chunk, disease_filter):
                        continue

                    results.append(self._prepare_result(chunk, score))

                    if len(results) >= top_k:
                        break

            except Exception as error:
                print(f"RAG: FAISS retrieval failed: {error}")
                results = []

        # 2. Use TF-IDF when FAISS is unavailable or produces no results.
        if not results and self.tfidf_engine is not None:
            try:
                fetch_k = min(max(top_k * 5, top_k), len(self.chunks))
                scored_indices = self.tfidf_engine.query(
                    query,
                    top_k=fetch_k,
                )

                for idx, score in scored_indices:
                    idx = int(idx)
                    score = float(score)

                    if idx < 0 or idx >= len(self.chunks):
                        continue

                    if score < threshold:
                        continue

                    chunk = self.chunks[idx]

                    if not self._matches_disease(chunk, disease_filter):
                        continue

                    results.append(self._prepare_result(chunk, score))

                    if len(results) >= top_k:
                        break

            except Exception as error:
                print(f"RAG: TF-IDF retrieval failed: {error}")
                results = []

        # 3. Keyword fallback only when no indexed result was found.
        # This fallback uses its own normalized overlap score.
        if not results:
            query_words = {
                word.lower().strip(".,!?():;")
                for word in query.split()
                if len(word.strip(".,!?():;")) > 3
            }

            if query_words:
                keyword_results = []

                for chunk in self.chunks:
                    if not self._matches_disease(chunk, disease_filter):
                        continue

                    text = str(chunk.get("text", "")).lower()
                    disease = str(chunk.get("disease", "")).lower()
                    searchable_text = f"{text} {disease}"

                    matches = sum(
                        1 for word in query_words
                        if word in searchable_text
                    )

                    score = matches / len(query_words)

                    if matches > 0 and score >= threshold:
                        keyword_results.append(
                            self._prepare_result(chunk, score)
                        )

                keyword_results.sort(
                    key=lambda item: item["similarity_score"],
                    reverse=True,
                )
                results = keyword_results[:top_k]

        return results

    def format_context(
        self,
        retrieved_chunks: List[Dict[str, Any]],
    ) -> str:
        """
        Format retrieved documents for an LLM prompt.

        Source labels and URLs are preserved. Retrieved text is evidence,
        not an automatic guarantee that a recommendation is medically or
        agronomically correct.
        """

        if not retrieved_chunks:
            return (
                "No sufficiently relevant agricultural documents were "
                "retrieved. Do not invent source-backed recommendations. "
                "State that the available evidence is insufficient."
            )

        formatted = []

        for index, chunk in enumerate(retrieved_chunks, start=1):
            source = chunk.get("source") or "Unknown"
            source_url = chunk.get("source_url") or "Not provided"
            disease = chunk.get("disease") or "Unknown"
            score = chunk.get("similarity_score", 0.0)
            text = chunk.get("text") or ""

            formatted.append(
    f"Source {index}: {source} | Disease: {disease} | "
    f"Relevance: {score:.2f}\n"
    f"{text}\n"
    f"Source URL: {source_url}"
)

        return "\n\n".join(formatted)


# Global singleton
_retriever = None


def get_retriever():
    global _retriever

    if _retriever is None:
        _retriever = SugarcaneRetriever()

    return _retriever
