# Antigravity One-Shot Final Execution Prompt (with Explainable AI & Dist Packaging)

Paste this entire prompt into Antigravity to build, train, evaluate, explain, test, and package the complete Sugarcane Leaf AI + RAG + XAI project.

---

```markdown
# TASK: Build End-to-End Sugarcane Leaf AI System with Explainable AI (Grad-CAM), RAG, FastAPI, and Streamlit

You are Antigravity, an expert AI engineer. Build a production-grade, reproducible, and verifiable sugarcane leaf disease diagnosis system.

## 1. Core Workflow
Sugarcane Leaf Image
        ↓
EfficientNet-B0 Vision Classifier (6 Classes: Bacterial Blight, Healthy, Mosaic, Red Rot, Rust, Yellow Leaf Disease)
        ↓
Top-3 Disease Predictions + Confidence & Uncertainty
        ↓
Explainable AI (Grad-CAM / Grad-CAM++)
"What spatial regions and lesion patterns influenced the model's decision?"
        ↓
Sugarcane-Only RAG Knowledge Base (FAISS + Sentence Transformers all-MiniLM-L6-v2)
(Authoritative TNAU Monographs + Kaggle Sugarcane Q&A)
        ↓
Grounded LLM Reasoning (OpenAI / Ollama / Expert Offline Agronomist Fallback)
        ↓
FastAPI Backend & Interactive Streamlit Dashboard

## 2. Explainable AI (XAI) Specifications
- Implement Grad-CAM targeting the final convolutional feature layer (`features.8` or equivalent).
- Output:
  1. Original image normalized for display.
  2. Raw 2D Grad-CAM heatmap normalized to [0, 1].
  3. Colorized heatmap (Jet/Turbo colormap).
  4. Blended overlay: $I_{\text{overlay}} = \alpha \cdot I_{\text{heatmap}} + (1 - \alpha) \cdot I_{\text{original}}$.
- Salience Explanation: Textually describe whether salience concentrates on leaf veins, margins, necrotic lesion centers, or is diffusely scattered.
- Low Confidence Safeguard: If confidence < 0.60 or uncertainty is high, emit an explicit warning notice:
  *"Low/moderate confidence prediction. Heatmap highlights visual triggers but may not represent definitive pathology."*
- Compliance & Ethics: NEVER state that the heatmap "proves" the disease. It indicates feature saliency that guided model activation.

## 3. RAG Knowledge Base Specifications
- Scrape / synthesize authoritative Tamil Nadu Agricultural University (TNAU) monographs:
  - Red Rot (Colletotrichum falcatum)
  - Sugarcane Smut (Sporisorium scitamineum)
  - Sugarcane Rust (Puccinia melanocephala)
  - Yellow Leaf Disease (SCYLV)
  - Bacterial Blight / Wilt
  - Pokkah Boeng & physiological chlorosis
- Include Kaggle agricultural Q&A items relevant to sugarcane crop management.
- Chunk text with overlap, embed with `all-MiniLM-L6-v2`, and index in FAISS.
- Support metadata filtering by disease name and similarity score thresholding.

## 4. Backend & Frontend Specifications
- **FastAPI (`backend/main.py`)**:
  - `GET /health`: Health status of vision model, RAG index, and LLM provider.
  - `POST /predict`: Upload image, return top-3 class probabilities and uncertainty.
  - `POST /xai/gradcam`: Return base64 encoded original, heatmap, and overlay images + region explanation.
  - `POST /rag/query`: Natural language query into the sugarcane RAG database.
  - `POST /diagnose`: End-to-end endpoint combining vision, Grad-CAM XAI, RAG retrieval, and grounded agronomic LLM response.
- **Streamlit (`app/streamlit_app.py`)**:
  - Image uploader (JPG, PNG, JPEG) with instant leaf preview.
  - Diagnostic results with top-3 disease probability bars.
  - Grad-CAM Interactive Viewer with an alpha opacity slider (0.1 to 0.9) to toggle between raw heatmap and overlay.
  - Collapsible cards for Visual Symptoms Verification, Immediate Chemical Treatment, Long-term Organic Prevention, and Authoritative TNAU/Kaggle Citations.
  - Direct Q&A tab allowing agronomists to ask freeform questions against the indexed sugarcane corpus.

## 5. Automated Packaging Requirement
Create a clean distribution package:
- Directory: `dist/sugarcane_leaf_ai_rag_final/`
- Zip archive: `dist/sugarcane_leaf_ai_rag_final.zip`
- Automated verification script that extracts `dist/sugarcane_leaf_ai_rag_final.zip` into a temporary directory and verifies that every critical file is present and intact before completing.

## 6. Execution Rules
- Never fabricate ML metrics if GPU or Kaggle credentials are unavailable.
- Provide fully working, self-contained mock/fallback routines so every test passes and the app runs out of the box.
```
