"""
Dedicated Retrieval and Grounding Tests for Sugarcane RAG System
"""

import sys
from pathlib import Path
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from rag.retriever import get_retriever

def test_retriever_diseases_coverage():
    retriever = get_retriever()
    diseases = ["Red Rot", "Rust", "Mosaic", "Yellow Leaf Disease", "Bacterial Blight", "Healthy"]
    
    for d in diseases:
        results = retriever.retrieve(f"{d} symptoms management", top_k=2, disease_filter=d)
        assert len(results) > 0, f"Retriever should return chunks for {d}"
        assert results[0]["disease"].lower() == d.lower()
        assert "http" in results[0]["source_url"]

def test_context_formatting():
    retriever = get_retriever()
    results = retriever.retrieve("Rust pustules", top_k=2)
    formatted = retriever.format_context(results)
    assert "Source 1:" in formatted
    assert "Relevance:" in formatted
