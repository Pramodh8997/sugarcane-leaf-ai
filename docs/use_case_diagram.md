
# Use Case Diagram — Sugarcane Leaf AI

```mermaid
flowchart LR
    Farmer[Farmer / User]

    subgraph System["Sugarcane Leaf AI System"]
        UC1([Upload Sugarcane Leaf Image])
        UC2([Diagnose Leaf Disease])
        UC3([View Grad-CAM Heatmap])
        UC4([View RAG / LLM Explanation])
        UC5([Get Irrigation Guidance])
        UC6([Get Fertilizer Guidance])
        UC7([Get Pest Management Guidance])
        UC8([Run Q-Learning Simulation])
        UC9([View Results])
    end

    Farmer --> UC1
    Farmer --> UC2
    Farmer --> UC3
    Farmer --> UC4
    Farmer --> UC5
    Farmer --> UC6
    Farmer --> UC7
    Farmer --> UC8
    Farmer --> UC9
```
