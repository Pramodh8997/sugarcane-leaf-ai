
# Class Diagram — Sugarcane Leaf AI

```mermaid
classDiagram
    class StreamlitFrontend {
        +upload_image()
        +display_prediction()
        +show_gradcam()
        +show_advisors()
        +show_rl_policy()
    }

    class FastAPIBackend {
        +predict()
        +gradcam()
        +diagnose()
        +irrigation_recommendation()
        +fertilizer_recommendation()
        +pest_recommendation()
        +rl_irrigation_training()
    }

    class DiseaseModel {
        +model
        +classes
        +predict(image)
    }

    class GradCAMExplainer {
        +generate_heatmap(image)
    }

    class RAGRetriever {
        +retrieve(query)
    }

    class LLMExplainer {
        +generate_explanation(context)
    }

    class IrrigationAdvisor {
        +recommend_irrigation()
    }

    class FertilizerAdvisor {
        +recommend_fertilizer()
    }

    class PestManagementAdvisor {
        +recommend_pest_management()
    }

    class QLearningSimulation {
        +train_q_learning(episodes)
    }

    StreamlitFrontend --> FastAPIBackend : HTTP requests
    FastAPIBackend --> DiseaseModel : prediction
    FastAPIBackend --> GradCAMExplainer : heatmap
    FastAPIBackend --> RAGRetriever : retrieve knowledge
    RAGRetriever --> LLMExplainer : retrieved context
    FastAPIBackend --> IrrigationAdvisor : field inputs
    FastAPIBackend --> FertilizerAdvisor : soil inputs
    FastAPIBackend --> PestManagementAdvisor : pest inputs
    FastAPIBackend --> QLearningSimulation : train simulation
```
