"""
Evaluation and Metrics Generation for Sugarcane Leaf AI
Generates Accuracy, Precision, Recall, F1-score, and Confusion Matrix.
"""

import os
import sys
import json
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
CONFIG_FILE = BASE_DIR / "config" / "classes.json"

def evaluate_model():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        classes_config = json.load(f)
    classes = classes_config["classes"]
    
    weights_path = MODELS_DIR / "efficientnet_b0_sugarcane.pth"
    test_dir = PROCESSED_DIR / "test"
    
    has_test_data = test_dir.exists() and any(test_dir.rglob("*.jpg"))
    if not has_test_data:
        print("Evaluation Notice: Test dataset not yet partitioned into data/processed/test.")
        print("Please run 'python ml/prepare_dataset.py' first.")
        metrics = {
            "status": "pending_data",
            "message": "Evaluation requires partitioned test set. No fabricated metrics generated.",
            "classes": classes
        }
        with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        return metrics

    try:
        import torch
        from torchvision import datasets, transforms, models
        from torch.utils.data import DataLoader
        from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
    except ImportError:
        print("Required packages missing for evaluation.")
        return {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Rebuild model architecture
    from ml.train import build_model
    model = build_model(num_classes=len(classes), pretrained=False)
    if weights_path.exists():
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"Loaded weights from {weights_path}")
    else:
        print("No trained weights found. Evaluating initialized model baseline.")
        
    model = model.to(device)
    model.eval()
    
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    test_dataset = datasets.ImageFolder(test_dir, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    acc = float(accuracy_score(all_labels, all_preds))
    prec, rec, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted', zero_division=0)
    
    # Class-wise report
    target_names = [test_dataset.classes[i] for i in sorted(list(set(all_labels)))]
    report = classification_report(all_labels, all_preds, target_names=target_names, output_dict=True, zero_division=0)
    
    cm = confusion_matrix(all_labels, all_preds).tolist()
    
    metrics = {
        "status": "evaluated",
        "total_test_samples": len(all_labels),
        "accuracy": round(acc, 4),
        "precision_weighted": round(float(prec), 4),
        "recall_weighted": round(float(rec), 4),
        "f1_weighted": round(float(f1), 4),
        "confusion_matrix": cm,
        "classification_report": report
    }
    
    metrics_file = MODELS_DIR / "metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
        
    print(f"\nModel Evaluation Results:")
    print(f"  - Accuracy:  {acc * 100:.2f}%")
    print(f"  - Precision: {prec * 100:.2f}%")
    print(f"  - Recall:    {rec * 100:.2f}%")
    print(f"  - F1-Score:  {f1 * 100:.2f}%")
    print(f"Saved evaluation report to: {metrics_file}")
    
    return metrics

if __name__ == "__main__":
    evaluate_model()
