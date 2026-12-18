# Sugarcane Leaf AI: Explainable AI (Grad-CAM) & RAG Diagnostic System

An end-to-end precision agriculture system for diagnosing sugarcane leaf diseases using **EfficientNet-B0**, interpreting predictions via **Grad-CAM Explainable AI**, retrieving authoritative agronomic management guidelines using **FAISS + Sentence Transformers**, and synthesizing expert farmer recommendations via **Grounded LLM Reasoning**.

---

## 🌟 Key Features

1. **Computer Vision (EfficientNet-B0)**:
   - Diagnoses 6 distinct sugarcane conditions:
     - `Bacterial Blight` (*Acidovorax avenae*)
     - `Healthy`
     - `Mosaic` (*Sugarcane mosaic virus*)
     - `Red Rot` (*Colletotrichum falcatum*)
     - `Rust` (*Puccinia melanocephala*)
     - `Yellow Leaf Disease` (*Sugarcane yellow leaf virus*)
   - Returns Top-3 ranked predictions with confidence percentages and Shannon entropy uncertainty scores.

2. **Explainable AI (Grad-CAM / Grad-CAM++)**:
   - Visualizes exact spatial regions and lesion features that activated the neural network.
   - Outputs side-by-side: Original Image, Jet/Turbo Heatmap, and Alpha-Blended Overlay.
   - Explains regional focus (e.g. vascular streaks, midrib necrosis, rust pustules).
   - Flags low-confidence predictions (< 60%) to prevent farmer misdiagnosis.

3. **Sugarcane-Only RAG Knowledge Base**:
   - Curated from authoritative **Tamil Nadu Agricultural University (TNAU)** Agritech disease compendiums and **Kaggle Agricultural Q&A** challenge data.
   - Dense semantic vector search powered by **FAISS** and `all-MiniLM-L6-v2`.
   - Returns exact treatment dosages, resistant varieties (Co 86032, Co 0212), and cultural sanitation rules.

4. **Grounded LLM Layer**:
   - Supports **OpenAI** (`gpt-4o-mini`), local private **Ollama** (`llama3`), or an **Expert Offline Agronomist Engine** (works 100% offline without API keys).
   - Strictly references retrieved agronomic evidence with clickable source citations.

5. **Dual Application Interface**:
   - **FastAPI REST API**: High-performance asynchronous endpoints (`/predict`, `/xai/gradcam`, `/rag/query`, `/diagnose`, `/health`).
   - **Streamlit Dashboard**: Rich, farmer-friendly web UI with interactive Grad-CAM opacity slider, disease probability charts, and interactive RAG Q&A.

---

## 🚀 Quickstart Guide

### 1. Environment Setup

```powershell
# Clone or navigate to the project directory
cd C:\Users\pramo\.gemini\antigravity\scratch\sugarcane_leaf_ai_rag_project

# Create and activate virtual environment (Python 3.10 recommended)
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 2. Build Agricultural RAG Knowledge Base

```powershell
# Generate the TNAU disease corpus and build FAISS vector index
python scripts/build_rag_corpus.py
python rag/build_index.py
```

### 3. Launch Services

#### Option A: One-Click Runner (PowerShell)
```powershell
.\scripts\run_all.ps1
```

#### Option B: Manual Service Launch
```powershell
# Terminal 1: Launch FastAPI Backend
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2: Launch Streamlit Dashboard
streamlit run app/streamlit_app.py --server.port 8501
```

Access the Streamlit Dashboard at: `http://localhost:8501`  
Access the FastAPI Interactive Swagger Docs at: `http://127.0.0.1:8000/docs`

---

## 🔬 Explainable AI (Grad-CAM) Visualizer

Grad-CAM extracts the gradients flowing into the final convolutional feature extractor (`features.8` of EfficientNet-B0):

$$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right) \quad \text{where} \quad \alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A_{i,j}^k}$$

The interactive Streamlit UI allows you to smoothly adjust the alpha overlay blend:
$$I_{\text{blended}} = \alpha \cdot I_{\text{heatmap}} + (1 - \alpha) \cdot I_{\text{original}}$$

---

## 📦 Downloadable Distribution Package

The project is packaged for distribution:
- Distribution Directory: `dist/sugarcane_leaf_ai_rag_final/`
- Downloadable ZIP Archive: `dist/sugarcane_leaf_ai_rag_final.zip`
- Verification: Tested with automated SHA256 integrity and extraction verification.

To generate or re-verify the distribution package anytime:
```powershell
python scripts/package_dist.py
```

---

## 🧪 Testing

Run the automated test suite:
```powershell
pytest tests/ -v
```

### Additional Agronomic Modules

#### 1. Sugarcane Irrigation Advisor
- Accepts soil moisture, crop growth stage, expected rainfall, and waterlogging status.
- Returns preliminary irrigation guidance.
- API endpoint: `POST /irrigation/recommend`.

#### 2. Sugarcane Fertilizer Advisor
- Accepts soil nitrogen, phosphorus, potassium, soil pH, and crop growth stage.
- Provides preliminary soil-pH observations and general fertilizer guidance.
- API endpoint: `POST /fertilizer/recommend`.
- Does not calculate fertilizer dosage.

### Testing
- Automated tests are executed using pytest.
- Latest recorded test result: 14 tests passed.
- Run tests with: `py -3.10 -m pytest -q`.

### Limitations
- Irrigation thresholds are illustrative and have not been validated for every soil type or growth stage.
- Fertilizer dosage is not calculated.
- Recommendations must be checked against soil-test results and locally validated agricultural guidance.


---

## Additional Agronomic Intelligence Modules

### 1. Sugarcane Irrigation Advisor

**Endpoint:** `POST /irrigation/recommend`

Inputs:
- Soil moisture percentage
- Crop growth stage
- Expected rainfall
- Waterlogging status

Returns preliminary irrigation guidance based on predefined rules.

### 2. Sugarcane Fertilizer Advisor

**Endpoint:** `POST /fertilizer/recommend`

Inputs:
- Soil nitrogen (N)
- Soil phosphorus (P)
- Soil potassium (K)
- Soil pH
- Crop growth stage

Returns soil-pH observations and general fertilizer guidance.
The current module does not calculate fertilizer dosage.

### 3. Sugarcane Pest-Management Advisor

**Endpoint:** `POST /pest/recommend`

Inputs:
- Observed pest category
- Crop growth stage
- Reported severity

Returns possible symptoms, field-monitoring actions, and
preliminary management guidance. It is not an image-based
pest classifier.

### 4. Experimental Q-Learning Irrigation Simulation

**Endpoint:** `POST /rl/irrigation/train`

Uses tabular Q-learning to explore simulated irrigation decisions.

- States: 6 combinations of moisture category and rainfall expectation
- Actions: Wait and reassess, or apply simulated irrigation
- Output: Learned action preferences and Q-values
- Default training episodes: 3,000

This is a simulation using illustrative transitions and rewards.
It must not be used to control real irrigation equipment.

## Existing AI Modules

- **Disease diagnosis:** EfficientNet-B0 classifies sugarcane leaf images.
- **Grad-CAM:** Visualizes image regions influencing predictions.
- **RAG:** Retrieves relevant agricultural knowledge.
- **LLM:** Generates disease explanations using the configured provider
  and fallback logic.

## Testing

Run the automated test suite from the project root:

```powershell
py -3.10 -m pytest -q
```

Latest recorded result: **25 tests passed**.

The test result covers the automated tests present at that run.
It does not prove that all agricultural recommendations are validated.

## Limitations and Responsible Use

- Verify disease predictions against field observations.
- Confirm pest identity with a qualified agricultural expert.
- Use soil-test results and locally validated recommendations for
  fertilizer and irrigation decisions.
- Do not treat the experimental Q-learning policy as field-validated.
