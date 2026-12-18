
# System Architecture — Sugarcane Leaf AI

## Overview

The system combines sugarcane leaf disease classification,
explainability, agricultural knowledge retrieval, and
rule-based agronomic advisory modules.

The Q-learning component is an experimental irrigation
simulation and is not a real-world irrigation controller.

```mermaid
flowchart TD
    U[Farmer / User]
    UI[Streamlit Frontend]
    API[FastAPI Backend]

    U --> UI
    UI --> API

    API --> D[Disease Diagnosis]
    D --> E[EfficientNet-B0]
    E --> P[Predicted Class and Confidence]

    API --> X[Grad-CAM Explainability]
    E --> X
    X --> H[Visual Heatmap]

    API --> R[RAG Knowledge Retrieval]
    KB[TNAU / Agricultural Knowledge Base] --> R
    R --> L[LLM Explanation]
    L --> G[Grounded Disease Explanation]

    API --> I[Irrigation Advisor]
    I --> IR[Preliminary Irrigation Guidance]

    API --> F[Fertilizer Advisor]
    F --> FR[Soil-pH Observations and General Guidance]

    API --> PM[Pest-Management Advisor]
    PM --> PR[Pest Scouting and Management Guidance]

    API --> RL[Experimental Q-Learning Simulation]
    RL --> Q[Learned Simulated Irrigation Policy]

    P --> OUT[Results Displayed in Streamlit]
    H --> OUT
    G --> OUT
    IR --> OUT
    FR --> OUT
    PR --> OUT
    Q --> OUT
```

## Main Components

1. **Disease diagnosis:** EfficientNet-B0 classifies sugarcane leaf images.
2. **Explainable AI:** Grad-CAM creates heatmaps for model interpretation.
3. **RAG and LLM:** Retrieves relevant agricultural knowledge and
   generates disease explanations.
4. **Irrigation advisor:** Applies predefined rules to farmer-provided
   field conditions.
5. **Fertilizer advisor:** Validates NPK and pH inputs and provides
   preliminary guidance.
6. **Pest-management advisor:** Provides rule-based pest scouting
   and management guidance.
7. **Q-learning simulation:** Learns a simulated irrigation policy
   using a tabular Q-learning algorithm.

## Technology Stack

- Frontend: Streamlit
- Backend: FastAPI
- Disease classification: PyTorch and EfficientNet-B0
- Explainability: Grad-CAM
- Knowledge retrieval: RAG with the configured retriever
- Language model: Configured LLM provider and fallback logic
- Reinforcement learning: Python tabular Q-learning
- Testing: pytest

## Limitations

- Disease predictions depend on the training dataset and model.
- Grad-CAM highlights influential image regions; it does not prove
  that a prediction is correct.
- Retrieved knowledge and generated explanations require verification.
- Irrigation thresholds are illustrative.
- Fertilizer dosage is not calculated.
- Pest guidance is rule-based and does not confirm pest identity.
- Q-learning operates in a simplified simulated environment and
  is not validated for real agricultural control.
