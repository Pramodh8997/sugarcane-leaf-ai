
import torch
import torch.nn as nn
from torchvision import models, transforms
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "input_validator.pth"

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = None
classes = None


def load_validator():
    global model, classes

    if model is None:

        if not MODEL_PATH.exists():
            raise RuntimeError(
                f"Validator model not found: {MODEL_PATH}"
            )

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=device
        )

        classes = [
            str(c).strip().lower()
            for c in checkpoint["classes"]
        ]

        if set(classes) != {"sugarcane", "not_sugarcane"}:
            raise RuntimeError(
                f"Incorrect validator classes: {classes}. "
                "Expected sugarcane and not_sugarcane. "
                "Retrain the validator with the correct folders."
            )

        validator = models.efficientnet_b0(
            weights=None
        )

        validator.classifier[1] = nn.Linear(
            validator.classifier[1].in_features,
            len(classes)
        )

        validator.load_state_dict(
            checkpoint["model_state_dict"]
        )

        validator.to(device)
        validator.eval()

        model = validator

    return model


def validate_sugarcane_leaf(image):

    validator = load_validator()

    image = image.convert("RGB")

    image_tensor = transform(
        image
    ).unsqueeze(0).to(device)

    with torch.no_grad():

        output = validator(image_tensor)

        probabilities = torch.softmax(
            output,
            dim=1
        )[0]

    confidence, predicted = torch.max(
        probabilities,
        dim=0
    )

    predicted_class = classes[predicted.item()]

    confidence_percent = round(
        confidence.item() * 100,
        2
    )

    print("Validator classes:", classes)
    print("Predicted class:", predicted_class)
    print("Confidence:", confidence_percent)
    print("Probabilities:", probabilities.cpu().tolist())

    is_sugarcane = (
        predicted_class == "sugarcane"
        and confidence.item() >= 0.95
    )

    return {
        "is_sugarcane": is_sugarcane,
        "predicted_class": predicted_class,
        "confidence": confidence_percent
    }
