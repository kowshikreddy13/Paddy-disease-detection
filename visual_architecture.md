# Paddy Leaf Disease Detection - Visual Architecture

## 1. System Block Diagram
This diagram shows the high-level components and data flow between the User, Flask Backend, and ML Models.

```mermaid
graph TD
    User([User]) -->|Upload Image| Flask[Flask Backend: app.py]
    
    subgraph "Application Core"
        Flask -->|Image Path| Loader[Model Loader & Ensemble]
        
        subgraph "ML Ensemble"
            Loader -->|Preprocessing| CNN[CNN Model: TensorFlow]
            Loader -->|Preprocessing| ViT[ViT Model: PyTorch]
            
            CNN -->|Probabilities| Merge[Weighted Average Merge]
            ViT -->|Probabilities| Merge
        end
        
        Merge -->|Final Probabilities| Heuristic[Heuristic Disambiguation]
        Heuristic -->|Predicted Label| Recs[Recommendation Lookup]
    end
    
    Recs -->|JSON Response| Flask
    Flask -->|Display Results| User
    
    style User fill:#f9f,stroke:#333,stroke-width:2px
    style ML fill:#bbf,stroke:#333,stroke-width:2px
    style Application fill:#dfd,stroke:#333,stroke-width:2px
```

## 2. Methodology Flowchart
This diagram details the step-wise process from input to actionable recommendation.

```mermaid
flowchart LR
    A[Start: Image Input] --> B{Preprocessing}
    
    subgraph CNN_Path [CNN Branch]
        B --> C1[Resize 224x224]
        C1 --> D1[Rescale 0-1]
    end
    
    subgraph ViT_Path [ViT Branch]
        B --> C2[Resize 224x224]
        C2 --> D2[ImageNet Normalization]
    end
    
    D1 --> E1[CNN Inference]
    D2 --> E2[ViT Inference]
    
    E1 --> F{Softmax & Normalization}
    E2 --> F
    
    F --> G[Weighted Average Ensemble]
    G --> H[Heuristic Refinement]
    H --> I[Disease Diagnosis]
    I --> J[Treatment Recommendations]
    J --> K[End: User Output]

    style A fill:#4CAF50,color:white
    style K fill:#2196F3,color:white
    style CNN_Path fill:#e3f2fd,stroke:#2196F3
    style ViT_Path fill:#f3e5f5,stroke:#9c27b0
```
