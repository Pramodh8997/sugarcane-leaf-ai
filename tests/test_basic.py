"""
Unit and Integration Tests for Sugarcane Leaf AI System
Tests: Vision Inference, Grad-CAM XAI, RAG Retriever, LLM Grounding, and FastAPI Endpoints.
"""

import sys
import io
import json
import base64
from pathlib import Path
from PIL import Image
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.model import get_vision_model
from backend.xai import get_explainer
from rag.retriever import get_retriever
from backend.llm import get_llm_advisor

@pytest.fixture
def sample_test_image():
    # Create test image in memory
    img = Image.new("RGB", (224, 224), color=(34, 139, 34))
    return img

def test_classes_config():
    config_path = BASE_DIR / "config" / "classes.json"
    assert config_path.exists(), "config/classes.json must exist"
    with open(config_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert "classes" in data
    assert len(data["classes"]) == 5
    assert "Red Rot" in data["classes"]
    assert "Healthy" in data["classes"]

def test_vision_model_predict(sample_test_image):
    model = get_vision_model()
    result = model.predict(sample_test_image, top_k=3)
    
    assert "primary_prediction" in result
    assert "confidence" in result
    assert "confidence_percent" in result
    assert "uncertainty" in result
    assert "top_predictions" in result
    assert len(result["top_predictions"]) == 3
    assert result["primary_prediction"] in model.classes
    assert 0.0 <= result["uncertainty"] <= 1.0

def test_xai_gradcam(sample_test_image):
    explainer = get_explainer()
    cam_result = explainer.generate_gradcam(sample_test_image, target_class_idx=3, alpha=0.5)
    
    assert "original_image_base64" in cam_result
    assert "heatmap_base64" in cam_result
    assert "overlay_base64" in cam_result
    assert "explanation" in cam_result
    
    # Test valid base64 decodability
    decoded_overlay = base64.b64decode(cam_result["overlay_base64"])
    assert len(decoded_overlay) > 100
    
    expl = cam_result["explanation"]
    assert "focus_region" in expl
    assert "lesion_pattern" in expl
    assert "disclaimer" in expl
    assert "summary" in expl

def test_rag_retrieval():
    retriever = get_retriever()
    assert len(retriever.chunks) > 0, "RAG chunks must be populated"
    
    # Test Red Rot search
    results = retriever.retrieve("Red Rot sett treatment carbendazim", top_k=2)
    assert len(results) > 0
    top_chunk = results[0]
    assert "text" in top_chunk
    assert "source" in top_chunk
    assert "similarity_score" in top_chunk
    assert "Colletotrichum" in top_chunk["text"] or "Red Rot" in top_chunk["text"] or "Carbendazim" in top_chunk["text"]

def test_llm_grounding():
    llm = get_llm_advisor()
    prediction = {
        "primary_prediction": "Red Rot",
        "confidence": 0.88,
        "confidence_percent": 88.0,
        "uncertainty": 0.15
    }
    xai_expl = {
        "focus_region": "Central Midrib",
        "lesion_pattern": "Extensive Discoloration Bands",
        "summary": "Attention centered on midrib."
    }
    retriever = get_retriever()
    contexts = retriever.retrieve("Red Rot chemical spray TNAU", top_k=2)
    
    report = llm.generate_grounded_diagnosis(prediction, xai_expl, contexts)
    assert report is not None
    assert "sources" in report
    if "report_markdown" in report:
        assert "Carbendazim" in report["report_markdown"] or "Red Rot" in report["report_markdown"]

def test_fastapi_endpoints():
    from fastapi.testclient import TestClient
    from backend.main import app
    
    client = TestClient(app)
    
    # Test Health
    res_health = client.get("/health")
    assert res_health.status_code == 200
    data = res_health.json()
    assert data["status"] == "healthy"
    assert data["total_classes"] == 5
    
    # Test RAG query endpoint
    res_rag = client.post("/rag/query", json={"query": "Sugarcane Rust Mancozeb spray", "top_k": 2})
    assert res_rag.status_code == 200
    rag_data = res_rag.json()
    assert len(rag_data["results"]) > 0

    # Test Predict endpoint with in-memory image
    test_img = Image.new("RGB", (224, 224), color=(20, 120, 20))
    buf = io.BytesIO()
    test_img.save(buf, format="JPEG")
    buf.seek(0)
    
    res_predict = client.post("/predict", files={"file": ("leaf.jpg", buf, "image/jpeg")})
    assert res_predict.status_code == 200
    p_data = res_predict.json()
    assert "primary_prediction" in p_data
    assert "confidence" in p_data
