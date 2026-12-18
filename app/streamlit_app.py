
"""
Sugarcane Leaf AI: Interactive Streamlit Dashboard
Features:
- Image Upload & Instant Sample Leaf Testing
- EfficientNet-B0 Top-3 Classification & Shannon Entropy Uncertainty
- Explainable AI (Grad-CAM) Visualizer
- Sugarcane Agricultural RAG Knowledge Base Search
- Grounded Agronomic Intervention Protocols
"""

import os
import sys
import io
import base64
import requests
from pathlib import Path
from PIL import Image
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.model import get_vision_model
from backend.input_validator import validate_sugarcane_leaf
from backend.xai import get_explainer
from rag.retriever import get_retriever
from backend.llm import get_llm_advisor


st.set_page_config(
    page_title="Sugarcane Leaf AI Diagnostic & Explainability System",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1b5e20;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #424242;
        margin-bottom: 1.5rem;
    }
    .status-badge {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-right: 0.4rem;
        background-color: #e8f5e9;
        color: #2e7d32;
        border: 1px solid #c8e6c9;
    }
    .xai-card {
        background-color: #f1f8e9;
        border-left: 5px solid #7cb342;
        padding: 1rem;
        border-radius: 6px;
        margin-top: 1rem;
    }
    .warning-box {
        background-color: #fff3e0;
        border-left: 5px solid #ff9800;
        padding: 1rem;
        border-radius: 6px;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ----------------- SIDEBAR CONTROLS -----------------

with st.sidebar:

    st.image(
        "https://images.unsplash.com/photo-1595855759920-86582396756a?auto=format&fit=crop&w=400&q=80",
        width="stretch"
    )

    st.markdown("### 🌾 Sugarcane AI Controller")
    st.markdown("---")

    sample_dir = BASE_DIR / "data" / "sample_images"
    sample_files = list(sample_dir.glob("*.jpg")) if sample_dir.exists() else []

    st.markdown("#### 🧪 Instant Verification Samples")

    selected_sample = None

    if sample_files:
        sample_options = ["None (Upload custom image)"] + [
            f.name for f in sample_files
        ]

        choice = st.selectbox("Choose sample leaf:", sample_options)

        if choice != "None (Upload custom image)":
            selected_sample = sample_dir / choice

    else:
        st.info("Run `python scripts/download_data.py` to generate sample images.")

    st.markdown("---")

    st.markdown("#### 🔍 Explainable AI (Grad-CAM)")

    cam_alpha = st.slider(
        "Heatmap Overlay Opacity (α)",
        min_value=0.1,
        max_value=0.9,
        value=0.55,
        step=0.05
    )

    st.caption("Adjusts blending between raw leaf texture and neural activation map.")

    st.markdown("---")

    st.markdown("#### ⚙️ System Diagnostics")
    st.markdown('<span class="status-badge">EfficientNet-B0</span>', unsafe_allow_html=True)
    st.markdown('<span class="status-badge">Grad-CAM XAI</span>', unsafe_allow_html=True)
    st.markdown('<span class="status-badge">TNAU RAG</span>', unsafe_allow_html=True)


    st.markdown("---")
    st.markdown("#### 🧭 Navigation")
    selected_page = st.radio(
        "Select Section",
        [
            "🍃 Leaf Diagnosis & Explainable AI",
            "💧 Irrigation Advisor",
            "🌱 Fertilizer Advisor",
            "🐛 Pest Management Advisor",
            "📚 Sugarcane Agricultural Knowledge Base (RAG)",
            "🧠 RL-Based Irrigation Simulation",
            "📊 Model Evaluation",
            "📖 System Documentation"
        ],
        key="main_navigation"
    )

# ----------------- MAIN PANEL -----------------

st.markdown(
    '<div class="main-header">🌿 Sugarcane Leaf AI: Diagnosis & Explainability</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-header">Multimodal Agronomic Intelligence: <b>Computer Vision + Grad-CAM Heatmaps + TNAU Knowledge Base RAG</b></div>',
    unsafe_allow_html=True
)



# ----------------- TAB 1: DIAGNOSIS & XAI -----------------

if selected_page == "🍃 Leaf Diagnosis & Explainable AI":

    uploaded_file = st.file_uploader(
        "Upload Sugarcane Leaf Image (JPG, PNG, JPEG)",
        type=["jpg", "jpeg", "png"],
        key="sugarcane_leaf_upload"
    )

    target_img = None
    img_source_desc = ""

    if uploaded_file is not None:
        try:
            target_img = Image.open(uploaded_file).convert("RGB")
            img_source_desc = f"Uploaded File: {uploaded_file.name}"
        except Exception:
            st.error("Unable to read this image. Please upload a valid image.")
            target_img = None

    elif selected_sample is not None and selected_sample.exists():
        try:
            target_img = Image.open(selected_sample).convert("RGB")
            img_source_desc = f"Sample: {selected_sample.name}"
        except Exception:
            st.error("Unable to read the selected sample image.")
            target_img = None

    if target_img is not None:

        st.markdown(f"**Selected Image:** `{img_source_desc}`")

        st.image(
            target_img,
            caption="Selected Image",
            width="stretch"
        )

        analyze_btn = st.button(
            "🚀 Analyze & Diagnose Sugarcane Leaf",
            type="primary",
            use_container_width=True
        )

        if analyze_btn:

            with st.spinner("Validating image and processing diagnosis..."):

                # 1. Input Image Validation
                try:
                    validation = validate_sugarcane_leaf(target_img)
                except Exception as error:
                    st.error(f"Image validation failed: {error}")
                    st.stop()

                if not validation["is_sugarcane"]:
                    st.error(
                        "Invalid Image! Please upload a genuine sugarcane leaf image."
                    )
                    st.stop()

                st.success(
                    f"Sugarcane image accepted. Validator confidence: "
                    f"{validation['confidence']}%"
                )

                # 2. Vision Model
                vision_model = get_vision_model()

                prediction = vision_model.predict(
                    target_img,
                    top_k=3
                )

                primary_disease = prediction["primary_prediction"]

                primary_idx = vision_model.class_to_idx[
                    primary_disease
                ]

                # 3. Explainable AI
                explainer = get_explainer()

                xai_result = explainer.generate_gradcam(
                    target_img,
                    target_class_idx=primary_idx,
                    alpha=cam_alpha
                )

                # 4. RAG Retrieval
                retriever = get_retriever()

                rag_query = (
                    f"{primary_disease} leaf lesions spray "
                    "fungicide treatment TNAU"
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

                # 5. LLM Grounded Report
                llm = get_llm_advisor()

                grounded_report = llm.generate_grounded_diagnosis(
                    prediction=prediction,
                    xai_explanation=xai_result["explanation"],
                    retrieved_contexts=retrieved_chunks
                )

            # ---------------- DISPLAY RESULTS ----------------

            col1, col2, col3 = st.columns([1, 1.2, 1.3])

            with col1:

                st.markdown("### 📷 Input & Diagnosis")

                st.image(
                    target_img,
                    caption="Verified Sugarcane Leaf",
                    width="stretch"
                )

                color_map = {
                    "Healthy": "#2e7d32",
                    "Red Rot": "#c62828",
                    "Rust": "#d84315",
                    "Mosaic": "#f9a825",
                    "Yellow Leaf Disease": "#fbc02d"
                }

                theme_color = color_map.get(
                    primary_disease,
                    "#1b5e20"
                )

                st.markdown(f"""
                <div style="background-color: {theme_color}15;
                border: 2px solid {theme_color};
                border-radius: 8px; padding: 12px;
                margin-bottom: 12px;">

                    <div style="font-size: 0.85rem; color: #555;">
                        Primary Classification
                    </div>

                    <div style="font-size: 1.5rem;
                    font-weight: 700; color: {theme_color};">
                        {primary_disease}
                    </div>

                    <div style="font-size: 1.1rem; font-weight: 600;">
                        Confidence: {prediction['confidence_percent']}%
                    </div>

                    <div style="font-size: 0.85rem; color: #666;">
                        Uncertainty (Entropy): {prediction['uncertainty']}
                    </div>

                </div>
                """, unsafe_allow_html=True)

                st.markdown("#### Top-3 Ranked Predictions")

                for p in prediction["top_predictions"]:

                    c_name = p["class"]
                    conf = p["confidence_percent"]

                    st.write(f"**{c_name}**: {conf}%")
                    st.progress(int(conf))

            with col2:

                st.markdown("### 🔬 Explainable AI (Grad-CAM)")

                heatmap_bytes = base64.b64decode(
                    xai_result["heatmap_base64"]
                )

                overlay_bytes = base64.b64decode(
                    xai_result["overlay_base64"]
                )

                heatmap_img = Image.open(
                    io.BytesIO(heatmap_bytes)
                )

                overlay_img = Image.open(
                    io.BytesIO(overlay_bytes)
                )

                view_mode = st.radio(
                    "Display Mode:",
                    [
                        "Blended Overlay",
                        "Raw Grad-CAM Heatmap",
                        "Side-by-Side"
                    ],
                    horizontal=True
                )

                if view_mode == "Blended Overlay":

                    st.image(
                        overlay_img,
                        caption=f"Grad-CAM Overlay (α = {cam_alpha})",
                        width="stretch"
                    )

                elif view_mode == "Raw Grad-CAM Heatmap":

                    st.image(
                        heatmap_img,
                        caption="Raw Saliency Heatmap",
                        width="stretch"
                    )

                else:

                    subcol1, subcol2 = st.columns(2)

                    with subcol1:
                        st.image(
                            heatmap_img,
                            caption="Saliency Heatmap",
                            width="stretch"
                        )

                    with subcol2:
                        st.image(
                            overlay_img,
                            caption="Overlay",
                            width="stretch"
                        )

                expl = xai_result["explanation"]

                st.markdown(f"""
                <div class="xai-card">

                    <b>🎯 Salience Focus:</b>
                    {expl['focus_region']}<br>

                    <b>🧬 Lesion Signature:</b>
                    {expl['lesion_pattern']}<br>

                    <b>📊 High-Activation Coverage:</b>
                    {expl['high_activation_coverage_percent']}%<br>

                    <p style="margin-top: 6px; font-size: 0.9rem;">
                        {expl['summary']}
                    </p>

                    <p style="font-size: 0.78rem;
                    color: #555; font-style: italic;">
                        {expl['disclaimer']}
                    </p>

                </div>
                """, unsafe_allow_html=True)

                if prediction["is_low_confidence"]:

                    st.markdown(f"""
                    <div class="warning-box">
                        <b>⚠️ Low-Confidence Warning:</b>
                        {prediction['warning']}
                    </div>
                    """, unsafe_allow_html=True)

            with col3:

                st.markdown("### 🌾 Grounded Agronomic Protocol")

                if "report_markdown" in grounded_report:

                    st.markdown(
                        grounded_report["report_markdown"]
                    )

                else:

                    st.markdown(
                        grounded_report.get(
                            "raw_report",
                            "Generating report..."
                        )
                    )

                st.markdown("---")

                st.markdown("#### 📖 Retrieved TNAU / Kaggle Evidence")

                for source in grounded_report.get("sources", []):

                    with st.expander(
                        f"📌 {source.get('title')} ({source.get('disease')})"
                    ):

                        st.markdown(
                            f"**Authority:** {source.get('source')}"
                        )

                        url = source.get("url")

                        if url:
                            st.markdown(
                                f"**Reference Link:** [{url}]({url})"
                            )

    else:

        st.info(
            "👆 Please upload a sugarcane leaf photo or choose a sample "
            "from the left sidebar to start analysis."
        )


# ----------------- TAB 2: RAG SEARCH -----------------

if selected_page == "📚 Sugarcane Agricultural Knowledge Base (RAG)":

    st.markdown("### 🔍 Search Sugarcane Disease Knowledge Base")

    st.markdown(
        "Search agricultural information from the available "
        "TNAU and Kaggle knowledge documents."
    )

    rag_query_input = st.text_input(
        "Ask an agronomic question:",
        value="What is the chemical spray dosage for controlling Sugarcane Red Rot?"
    )

    filter_choice = st.selectbox(
        "Optional Disease Filter:",
        [
            "All Diseases",
            "Red Rot",
            "Rust",
            "Mosaic",
            "Yellow Leaf Disease",
            "Healthy"
        ]
    )

    if st.button("Search Knowledge Base", type="primary"):

        retriever = get_retriever()

        disease_filter = (
            None if filter_choice == "All Diseases"
            else filter_choice
        )

        results = retriever.retrieve(
            rag_query_input,
            top_k=5,
            disease_filter=disease_filter
        )

        st.markdown(
            f"**Retrieved {len(results)} relevant documents:**"
        )

        for i, result in enumerate(results, 1):

            with st.container():

                st.markdown(
                    f"#### {i}. {result.get('title')}"
                )

                st.markdown(
                    f"**Disease:** `{result.get('disease')}` | "
                    f"**Relevance Score:** "
                    f"`{result.get('similarity_score', 0):.4f}` | "
                    f"**Source:** *{result.get('source')}*"
                )

                st.info(result.get("text"))

                source_url = result.get("source_url")

                if source_url:
                    st.markdown(
                        f"🔗 [Authoritative Source Link]({source_url})"
                    )

                st.markdown("---")


# ----------------- TAB 3: DOCUMENTATION -----------------

if selected_page == "📖 System Documentation":

    st.markdown("### 📋 System Architecture & Compliance")

    st.markdown("""
    #### 1. Computer Vision (EfficientNet-B0)
    - Five sugarcane leaf categories.
    - Top-3 predictions and confidence scores.
    - Shannon entropy uncertainty computation.

    #### 2. Input Image Validation
    - Binary classification into sugarcane and not_sugarcane.
    - Rejects images that the validator identifies as non-sugarcane.

    #### 3. Explainable AI (Grad-CAM)
    - Gradient-weighted Class Activation Mapping.
    - Highlights image regions influencing the model prediction.
    - Heatmap and blended overlay visualization.

    #### 4. Retrieval-Augmented Generation (RAG)
    - Retrieves relevant agricultural information.
    - Uses retrieved documents as context for grounded guidance.

    #### 5. Grounded LLM Layer
    - Generates natural-language agricultural guidance.
    - Uses retrieved knowledge as supporting context.
    """)


# ---------------- IRRIGATION ADVISOR ----------------

if selected_page == "💧 Irrigation Advisor":
    st.header("💧 Sugarcane Irrigation Advisor")

    st.write(
        "Get a preliminary irrigation recommendation based on field conditions."
    )

    with st.form("irrigation_form"):

        soil_moisture = st.slider(
            "Soil Moisture (%)",
            min_value=0,
            max_value=100,
            value=20
        )

        crop_stage = st.selectbox(
            "Sugarcane Growth Stage",
            [
                "establishment",
                "tillering",
                "grand_growth",
                "maturity"
            ]
        )

        rainfall_forecast = st.number_input(
            "Expected Rainfall (mm)",
            min_value=0.0,
            value=0.0,
            step=1.0
        )

        waterlogging = st.checkbox(
            "Is standing water present in the field?"
        )

        submitted = st.form_submit_button(
            "Get Irrigation Recommendation"
        )

    if submitted:

        payload = {
            "soil_moisture": soil_moisture,
            "crop_stage": crop_stage,
            "rainfall_forecast_mm": rainfall_forecast,
            "waterlogging": waterlogging
        }

        try:

            response = requests.post(
                "http://127.0.0.1:8000/irrigation/recommend",
                json=payload,
                timeout=15
            )

            if response.status_code == 200:

                result = response.json()

                st.subheader("Recommendation")
                st.success(result["recommendation"])

                st.write("**Reason:**", result["reason"])
                st.info(result["disclaimer"])

            else:

                st.error(
                    f"API error ({response.status_code}): {response.text}"
                )

        except requests.exceptions.ConnectionError:

            st.error(
                "Cannot connect to FastAPI. Start the backend on port 8000."
            )

        except requests.exceptions.RequestException as error:

            st.error(f"Request failed: {error}")


    # ---------------- FERTILIZER ADVISOR ----------------

if selected_page == "🌱 Fertilizer Advisor":
    st.header("🌱 Sugarcane Fertilizer Advisor")

    st.write(
        "Enter soil test values to receive preliminary fertilizer guidance."
    )

    with st.form("fertilizer_form"):

        nitrogen = st.number_input(
            "Soil Nitrogen (N)",
            min_value=0.0,
            value=100.0
        )

        phosphorus = st.number_input(
            "Soil Phosphorus (P)",
            min_value=0.0,
            value=30.0
        )

        potassium = st.number_input(
            "Soil Potassium (K)",
            min_value=0.0,
            value=40.0
        )

        soil_ph = st.number_input(
            "Soil pH",
            min_value=0.0,
            max_value=14.0,
            value=6.5,
            step=0.1
        )

        fertilizer_stage = st.selectbox(
            "Crop Growth Stage",
            [
                "establishment",
                "tillering",
                "grand_growth",
                "maturity"
            ],
            key="fertilizer_stage"
        )

        fertilizer_submitted = st.form_submit_button(
            "Get Fertilizer Guidance"
        )

    if fertilizer_submitted:

        fertilizer_payload = {
            "nitrogen": nitrogen,
            "phosphorus": phosphorus,
            "potassium": potassium,
            "soil_ph": soil_ph,
            "crop_stage": fertilizer_stage
        }

        try:

            fertilizer_response = requests.post(
                "http://127.0.0.1:8000/fertilizer/recommend",
                json=fertilizer_payload,
                timeout=15
            )

            if fertilizer_response.status_code == 200:

                fertilizer_result = fertilizer_response.json()

                st.subheader("Fertilizer Guidance")

                st.write(
                    fertilizer_result["ph_observation"]
                )

                st.info(
                    fertilizer_result["recommendation"]
                )

                st.caption(
                    fertilizer_result["disclaimer"]
                )

            else:

                st.error(
                    f"API error: {fertilizer_response.status_code}"
                )

        except requests.exceptions.RequestException as error:

            st.error(
                f"Could not contact the backend: {error}"
            )


    # ---------------- PEST MANAGEMENT ADVISOR ----------------

if selected_page == "🐛 Pest Management Advisor":
    st.header("🐛 Sugarcane Pest-Management Advisor")

    st.write(
        "Report observed pest symptoms to receive preliminary "
        "sugarcane pest-management guidance."
    )

    with st.form("pest_management_form"):

        pest_type = st.selectbox(
            "Observed Pest",
            [
                "early_shoot_borer",
                "internode_borer",
                "top_shoot_borer",
                "unknown"
            ],
            format_func=lambda x: x.replace("_", " ").title()
        )

        pest_stage = st.selectbox(
            "Crop Growth Stage",
            [
                "establishment",
                "tillering",
                "grand_growth",
                "maturity"
            ],
            key="pest_crop_stage"
        )

        pest_severity = st.selectbox(
            "Observed Severity",
            ["low", "moderate", "high"]
        )

        pest_submitted = st.form_submit_button(
            "Get Pest-Management Guidance"
        )

    if pest_submitted:

        pest_payload = {
            "pest_type": pest_type,
            "crop_stage": pest_stage,
            "severity": pest_severity
        }

        try:

            pest_response = requests.post(
                "http://127.0.0.1:8000/pest/recommend",
                json=pest_payload,
                timeout=15
            )

            if pest_response.status_code == 200:

                pest_result = pest_response.json()

                st.subheader(pest_result["pest_name"])

                st.write(
                    "**Urgency:**",
                    pest_result["urgency"]
                )

                st.write("**Possible symptoms to inspect:**")

                for symptom in pest_result["possible_symptoms"]:
                    st.write(f"- {symptom}")

                st.write("**Management actions:**")

                for action in pest_result["management_actions"]:
                    st.write(f"- {action}")

                st.info(pest_result["disclaimer"])

            else:

                st.error(
                    f"API error ({pest_response.status_code}): "
                    f"{pest_response.text}"
                )

        except requests.exceptions.RequestException as error:

            st.error(
                f"Could not contact FastAPI: {error}"
            )


    # ---------------- REINFORCEMENT LEARNING SIMULATION ----------------

if selected_page == "🧠 RL-Based Irrigation Simulation":
    st.header("🧠 RL-Based Irrigation Simulation")

    st.write(
        "Run a Q-learning simulation to explore irrigation decisions "
        "under illustrative soil-moisture and rainfall conditions."
    )

    rl_episodes = st.number_input(
        "Training Episodes",
        min_value=100,
        max_value=100000,
        value=3000,
        step=100
    )

    if st.button("Run RL Simulation"):

        try:

            rl_response = requests.post(
                "http://127.0.0.1:8000/rl/irrigation/train",
                json={"episodes": int(rl_episodes)},
                timeout=30
            )

            if rl_response.status_code == 200:

                rl_result = rl_response.json()

                st.success("Q-learning simulation completed.")

                st.write(
                    "**Algorithm:**",
                    rl_result["algorithm"]
                )

                st.write(
                    "**Episodes:**",
                    rl_result["episodes"]
                )

                st.write(
                    "**States:**",
                    rl_result["state_count"]
                )

                st.write(
                    "**Actions:**",
                    rl_result["action_count"]
                )

                st.subheader("Learned Irrigation Policy")

                st.dataframe(
                    rl_result["learned_policy"],
                    use_container_width=True
                )

                st.info(rl_result["disclaimer"])

            else:

                st.error(
                    f"API error ({rl_response.status_code}): "
                    f"{rl_response.text}"
                )

        except requests.exceptions.RequestException as error:

            st.error(
                f"Could not contact FastAPI: {error}"
            )


    # ---------------- MODEL EVALUATION ----------------

if selected_page == "📊 Model Evaluation":
    st.header("📊 Model Evaluation Charts")

    st.subheader("Model Performance")

    metrics = {
        "Accuracy": 95.16,
        "Macro F1": 95.05
    }

    st.bar_chart(metrics)

    st.subheader("Test Dataset Class Distribution")

    labels = [
        "Healthy",
        "Mosaic",
        "Red Rot",
        "Rust",
        "Yellow Leaf Disease"
    ]

    sizes = [72, 57, 79, 68, 75]

    fig, ax = plt.subplots()

    ax.pie(
        sizes,
        labels=labels,
        autopct="%1.1f%%"
    )

    ax.set_title("Test Dataset Distribution")

    st.pyplot(fig)

    plt.close(fig)
