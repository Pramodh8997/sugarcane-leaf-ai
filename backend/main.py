
"""
Sugarcane Leaf AI: FastAPI REST Service
Provides endpoints for Vision Inference, Grad-CAM Explainable AI,
Sugarcane RAG retrieval, and full Grounded Diagnosis.
"""

import io
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, File, UploadFile, Query, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image, UnidentifiedImageError

from backend.rl_irrigation import train_q_learning
from backend.pest_management import recommend_pest_management
from backend.fertilizer import recommend_fertilizer
from backend.model import get_vision_model
from backend.input_validator import validate_sugarcane_leaf
from backend.xai import get_explainer
from backend.llm import get_llm_advisor
from backend.irrigation import recommend_irrigation
from rag.retriever import get_retriever


app = FastAPI(
    title="Sugarcane Leaf AI Diagnostic & Explainability API",
    description="EfficientNet-B0 + Grad-CAM XAI + TNAU/Kaggle RAG + Grounded LLM",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def read_image(contents):
    try:
        image = Image.open(io.BytesIO(contents))
        image.load()
        return image.convert("RGB")
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file. Please upload a valid image."
        )


def check_sugarcane_image(image):
    try:
        validation = validate_sugarcane_leaf(image)
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Image validation failed: {str(error)}"
        )

    if not validation["is_sugarcane"]:
        raise HTTPException(
            status_code=400,
            detail="Invalid image. Please upload a sugarcane leaf image."
        )

    return validation


class RagQueryRequest(BaseModel):
    query: str
    top_k: int = 4
    disease_filter: Optional[str] = None


@app.get("/")
def root():
    return {
        "system": "Sugarcane Leaf AI Diagnostic System",
        "status": "online",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "gradcam": "/xai/gradcam",
            "rag_query": "/rag/query",
            "diagnose": "/diagnose",
            "docs": "/docs"
        }
    }


@app.get("/health")
def health_check():
    v_model = get_vision_model()
    retriever = get_retriever()
    llm = get_llm_advisor()

    return {
        "status": "healthy",
        "vision_model_loaded": v_model.model is not None,
        "vision_device": str(v_model.device),
        "total_classes": len(v_model.classes),
        "classes": v_model.classes,
        "rag_chunks_loaded": len(retriever.chunks),
        "rag_faiss_active": retriever.faiss_index is not None,
        "rag_tfidf_active": retriever.tfidf_engine is not None,
        "llm_provider": llm.provider
    }


@app.post("/predict")
async def predict_leaf(
    file: UploadFile = File(...),
    top_k: int = Query(3, ge=1, le=6)
):
    contents = await file.read()
    pil_img = read_image(contents)

    check_sugarcane_image(pil_img)

    model = get_vision_model()
    result = model.predict(pil_img, top_k=top_k)

    return result


@app.post("/xai/gradcam")
async def explain_gradcam(
    file: UploadFile = File(...),
    target_class_idx: Optional[int] = Form(None),
    alpha: float = Form(0.55)
):
    contents = await file.read()
    pil_img = read_image(contents)

    check_sugarcane_image(pil_img)

    explainer = get_explainer()
    cam_result = explainer.generate_gradcam(
        pil_img,
        target_class_idx=target_class_idx,
        alpha=alpha
    )

    return cam_result


@app.post("/rag/query")
def query_rag(req: RagQueryRequest):
    retriever = get_retriever()

    chunks = retriever.retrieve(
        req.query,
        top_k=req.top_k,
        disease_filter=req.disease_filter
    )

    return {
        "query": req.query,
        "disease_filter": req.disease_filter,
        "retrieved_count": len(chunks),
        "results": chunks
    }


@app.post("/diagnose")
async def full_diagnosis(
    file: UploadFile = File(...),
    farmer_notes: Optional[str] = Form(None),
    alpha: float = Form(0.55)
):
    contents = await file.read()
    pil_img = read_image(contents)

    check_sugarcane_image(pil_img)

    # 1. Vision Model Inference
    vision_model = get_vision_model()
    prediction = vision_model.predict(pil_img, top_k=3)

    primary_disease = prediction["primary_prediction"]
    primary_idx = vision_model.class_to_idx[primary_disease]

    # 2. Grad-CAM Explainable AI
    explainer = get_explainer()
    xai_res = explainer.generate_gradcam(
        pil_img,
        target_class_idx=primary_idx,
        alpha=alpha
    )

    # 3. RAG Retrieval
    retriever = get_retriever()

    rag_query = (
        f"{primary_disease} leaf symptoms chemical spray "
        "fungicides sett treatment TNAU"
    )

    retrieved_chunks = retriever.retrieve(
        rag_query,
        top_k=3,
        disease_filter=primary_disease
    )

    if not retrieved_chunks:
        retrieved_chunks = retriever.retrieve(
            rag_query,
            top_k=3
        )

    # 4. LLM Grounding
    llm = get_llm_advisor()

    grounded_report = llm.generate_grounded_diagnosis(
        prediction=prediction,
        xai_explanation=xai_res["explanation"],
        retrieved_contexts=retrieved_chunks,
        farmer_notes=farmer_notes
    )

    return {
        "status": "success",
        "prediction": prediction,
        "xai": {
            "target_class": xai_res["target_class"],
            "confidence": xai_res["confidence"],
            "explanation": xai_res["explanation"],
            "original_image_base64": xai_res["original_image_base64"],
            "heatmap_base64": xai_res["heatmap_base64"],
            "overlay_base64": xai_res["overlay_base64"]
        },
        "retrieved_knowledge": retrieved_chunks,
        "grounded_guidance": grounded_report
    }


class IrrigationRequest(BaseModel):
    soil_moisture: float
    crop_stage: str
    rainfall_forecast_mm: float = 0.0
    waterlogging: bool = False


@app.post("/irrigation/recommend")
def irrigation_recommendation(request: IrrigationRequest):
    try:
        return recommend_irrigation(
            soil_moisture=request.soil_moisture,
            crop_stage=request.crop_stage,
            rainfall_forecast_mm=request.rainfall_forecast_mm,
            waterlogging=request.waterlogging
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))


class FertilizerRequest(BaseModel):
    nitrogen: float
    phosphorus: float
    potassium: float
    soil_ph: float
    crop_stage: str


@app.post("/fertilizer/recommend")
def fertilizer_recommendation(request: FertilizerRequest):
    try:
        return recommend_fertilizer(
            nitrogen=request.nitrogen,
            phosphorus=request.phosphorus,
            potassium=request.potassium,
            soil_ph=request.soil_ph,
            crop_stage=request.crop_stage
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))


class PestManagementRequest(BaseModel):
    pest_type: str
    crop_stage: str
    severity: str


@app.post("/pest/recommend")
def pest_recommendation(request: PestManagementRequest):
    try:
        return recommend_pest_management(
            pest_type=request.pest_type,
            crop_stage=request.crop_stage,
            severity=request.severity
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))


class RLTrainingRequest(BaseModel):
    episodes: int = 3000


@app.post("/rl/irrigation/train")
def rl_irrigation_training(request: RLTrainingRequest):
    if not 1 <= request.episodes <= 100000:
        raise HTTPException(
            status_code=422,
            detail="Episodes must be between 1 and 100000."
        )

    try:
        return train_q_learning(episodes=request.episodes)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
