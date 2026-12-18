# Antigravity One-Shot Initial Execution Prompt

You are tasked with building an end-to-end sugarcane leaf disease diagnostic system combining Computer Vision, Retrieval-Augmented Generation (RAG), FastAPI, and Streamlit.

### 1. Vision Model & Dataset Preparation
- Target datasets:
  - `akilesh253/sugarcane-plant-diseases-dataset` (19,926 images, 6 classes: Bacterial Blight, Healthy, Mosaic, Red Rot, Rust, Yellow Leaf Disease).
  - `nirmalsankalana/sugarcane-leaf-disease-dataset` (2,569 images).
- Clean, merge, de-duplicate, and create stratified train/val/test splits (70/15/15).
- Train EfficientNet-B0 with PyTorch, data augmentations (flip, rotation, color jitter), and early stopping.
- Evaluate model: Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.
- Save trained weights to `models/efficientnet_b0_sugarcane.pth`.

### 2. Sugarcane Knowledge Base & RAG Pipeline
- Curate agricultural disease monographs from TNAU Agritech portal (Red Rot, Smut, Rust, Pokkah Boeng, Yellow Leaf, Mosaic).
- Incorporate Kaggle agricultural Q&A dataset filtered to sugarcane.
- Chunk text and generate dense vector embeddings using `all-MiniLM-L6-v2`.
- Store embeddings in a FAISS vector index (`data/rag_corpus/sugarcane_faiss.index`).
- Build retriever with top-k similarity search and metadata filtering.

### 3. LLM Grounded Diagnosis
- Connect LLM (OpenAI API or local Ollama) with fallback offline agronomic rule-engine.
- Ground LLM answers strictly on retrieved TNAU/Kaggle disease knowledge.
- Generate structured response: Disease Name, Confidence, Key Symptoms to inspect, Cultural/Chemical Prevention, and Source URLs.

### 4. Application Layer
- Build FastAPI backend (`backend/main.py`) with `/predict`, `/rag/query`, `/diagnose`, `/health`.
- Build Streamlit frontend (`app/streamlit_app.py`) for uploading sugarcane leaf images, viewing top-3 predictions with confidence bars, and reading grounded agricultural recommendations.
- Provide comprehensive tests in `tests/test_basic.py`.
