"""
Sugarcane Vision Model Inference Engine

5-class EfficientNet-B0 inference:
    Healthy
    Mosaic
    Red Rot
    Rust
    Yellow Leaf Disease

Provides:
- Image preprocessing
- EfficientNet-B0 inference
- Top-3 predictions
- Confidence
- Shannon entropy uncertainty
"""

import json
import math
from pathlib import Path
from typing import Dict, Any

from PIL import Image
import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent

CONFIG_FILE = BASE_DIR / "config" / "classes.json"

MODELS_DIR = BASE_DIR / "models"

DEFAULT_WEIGHTS = (
    MODELS_DIR /
    "efficientnet_b0_sugarcane.pth"
)


class SugarcaneVisionModel:

    def __init__(
        self,
        weights_path: Path = DEFAULT_WEIGHTS
    ):

        self.weights_path = weights_path

        self.device = None

        self.model = None

        self.torch = None

        self.transforms = None

        self.classes = []

        self.class_to_idx = {}

        self.idx_to_class = {}

        self.metadata = {}

        self._load_config()

        self._initialize_model()


    # ========================================================
    # LOAD CLASS CONFIGURATION
    # ========================================================

    def _load_config(self):

        if not CONFIG_FILE.exists():

            raise FileNotFoundError(
                f"Class configuration not found:\n"
                f"{CONFIG_FILE}"
            )


        with open(
            CONFIG_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            cfg = json.load(f)


        self.classes = cfg["classes"]


        # ----------------------------------------------------
        # Build mappings automatically if necessary
        # ----------------------------------------------------

        if "class_to_idx" in cfg:

            self.class_to_idx = {
                str(k): int(v)
                for k, v in cfg["class_to_idx"].items()
            }

        else:

            self.class_to_idx = {
                name: index
                for index, name in enumerate(
                    self.classes
                )
            }


        if "idx_to_class" in cfg:

            self.idx_to_class = {
                int(k): str(v)
                for k, v in cfg["idx_to_class"].items()
            }

        else:

            self.idx_to_class = {
                index: name
                for index, name in enumerate(
                    self.classes
                )
            }


        self.metadata = cfg.get(
            "metadata",
            {}
        )


        # ----------------------------------------------------
        # Safety check
        # ----------------------------------------------------

        expected_classes = [
            "Healthy",
            "Mosaic",
            "Red Rot",
            "Rust",
            "Yellow Leaf Disease"
        ]


        if self.classes != expected_classes:

            print(
                "\nWARNING: Class configuration is:"
            )

            print(
                self.classes
            )

            print(
                "\nExpected new 5-class configuration:"
            )

            print(
                expected_classes
            )


    # ========================================================
    # INITIALIZE EFFICIENTNET-B0
    # ========================================================

    def _initialize_model(self):

        try:

            import torch

            import torch.nn as nn

            from torchvision import (
                models,
                transforms
            )


            self.torch = torch


            self.device = torch.device(
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )


            # ------------------------------------------------
            # Create EfficientNet-B0
            # ------------------------------------------------

            print(
                "\nLoading EfficientNet-B0..."
            )


            try:

                base_weights = (
                    models.EfficientNet_B0_Weights.DEFAULT
                )

                model = models.efficientnet_b0(
                    weights=base_weights
                )

            except Exception as e:

                print(
                    "Could not load ImageNet "
                    "pretrained weights."
                )

                print(
                    f"Reason: {e}"
                )

                model = models.efficientnet_b0(
                    weights=None
                )


            # ------------------------------------------------
            # Replace classifier
            # ------------------------------------------------

            in_features = (
                model.classifier[1].in_features
            )


            model.classifier[1] = nn.Sequential(

                nn.Dropout(
                    p=0.3
                ),

                nn.Linear(
                    in_features,
                    len(self.classes)
                )
            )


            # ------------------------------------------------
            # Load trained model
            # ------------------------------------------------

            if not self.weights_path.exists():

                raise FileNotFoundError(
                    "\nTrained model not found:\n"
                    f"{self.weights_path}\n\n"
                    "Please train the model first."
                )


            state_dict = torch.load(
                self.weights_path,
                map_location=self.device
            )


            model.load_state_dict(
                state_dict
            )


            print(
                "\nLoaded trained weights from:"
            )

            print(
                self.weights_path
            )


            # ------------------------------------------------
            # Move model to device
            # ------------------------------------------------

            model = model.to(
                self.device
            )


            model.eval()


            self.model = model


            # ------------------------------------------------
            # Inference preprocessing
            # ------------------------------------------------

            self.transforms = transforms.Compose([

                transforms.Resize(
                    256
                ),

                transforms.CenterCrop(
                    224
                ),

                transforms.ToTensor(),

                transforms.Normalize(
                    [0.485, 0.456, 0.406],

                    [0.229, 0.224, 0.225]
                )
            ])


            print(
                "\nSugarcaneVisionModel initialized."
            )

            print(
                f"Device: {self.device}"
            )

            print(
                f"Classes: {self.classes}"
            )


        except Exception as e:

            print(
                "\nERROR: Could not initialize "
                "PyTorch vision backend."
            )

            print(
                f"Reason: {e}"
            )

            self.model = None


    # ========================================================
    # PREPROCESS IMAGE
    # ========================================================

    def preprocess(
        self,
        pil_image: Image.Image
    ):

        rgb_image = pil_image.convert(
            "RGB"
        )


        if self.transforms is not None:

            tensor = self.transforms(
                rgb_image
            ).unsqueeze(
                0
            ).to(
                self.device
            )


            return tensor, rgb_image


        # Fallback
        resized = rgb_image.resize(
            (224, 224)
        )


        arr = (
            np.array(
                resized
            ).astype(
                np.float32
            )
            / 255.0
        )


        return arr, rgb_image


    # ========================================================
    # PREDICTION
    # ========================================================

    def predict(
        self,
        pil_image: Image.Image,
        top_k: int = 3
    ) -> Dict[str, Any]:

        if self.model is None:

            raise RuntimeError(
                "Vision model is not initialized."
            )


        preprocessed, original_rgb = (
            self.preprocess(
                pil_image
            )
        )


        # ----------------------------------------------------
        # Model inference
        # ----------------------------------------------------

        with self.torch.no_grad():

            logits = self.model(
                preprocessed
            )


            probs = (
                self.torch.nn.functional.softmax(
                    logits,
                    dim=1
                )
                .cpu()
                .numpy()[0]
            )


        # ----------------------------------------------------
        # Shannon entropy
        # ----------------------------------------------------

        k = len(
            self.classes
        )


        entropy = 0.0


        for p in probs:

            p_value = float(p)

            if p_value > 1e-7:

                entropy -= (
                    p_value
                    *
                    math.log2(
                        p_value
                    )
                )


        uncertainty = (

            entropy
            /
            math.log2(k)

            if k > 1

            else 0.0
        )


        # ----------------------------------------------------
        # Top-K predictions
        # ----------------------------------------------------

        top_indices = np.argsort(
            probs
        )[::-1][:top_k]


        top_predictions = []


        for idx in top_indices:

            idx = int(idx)

            class_name = (
                self.idx_to_class[idx]
            )


            confidence = float(
                probs[idx]
            )


            meta = self.metadata.get(
                class_name,
                {}
            )


            top_predictions.append({

                "class":
                str(class_name),

                "confidence":
                round(
                    confidence,
                    4
                ),

                "confidence_percent":
                round(
                    confidence * 100,
                    2
                ),

                "pathogen":
                str(
                    meta.get(
                        "pathogen",
                        "N/A"
                    )
                ),

                "severity":
                str(
                    meta.get(
                        "severity",
                        "N/A"
                    )
                ),

                "typical_symptoms":
                str(
                    meta.get(
                        "typical_visual_symptoms",
                        "N/A"
                    )
                )
            })


        # ----------------------------------------------------
        # Primary prediction
        # ----------------------------------------------------

        primary_prediction = (
            top_predictions[0]
        )


        is_low_confidence = (
            primary_prediction[
                "confidence"
            ] < 0.60
        )


        # ----------------------------------------------------
        # Final result
        # ----------------------------------------------------

        return {

            "primary_prediction":
            str(
                primary_prediction[
                    "class"
                ]
            ),

            "confidence":
            float(
                primary_prediction[
                    "confidence"
                ]
            ),

            "confidence_percent":
            float(
                primary_prediction[
                    "confidence_percent"
                ]
            ),

            "uncertainty":
            round(
                float(
                    uncertainty
                ),
                4
            ),

            "is_low_confidence":
            bool(
                is_low_confidence
            ),

            "warning": (

                "Prediction confidence is moderate "
                "or low (<60%). Visual inspection "
                "is recommended."

                if is_low_confidence

                else None
            ),

            "top_predictions":
            top_predictions,

            "all_probabilities": {

                self.idx_to_class[
                    int(i)
                ]:

                round(
                    float(
                        probs[i]
                    ),
                    4
                )

                for i in range(
                    len(probs)
                )
            }
        }


# ============================================================
# SINGLETON
# ============================================================

_vision_model = None


def get_vision_model():

    global _vision_model


    if _vision_model is None:

        _vision_model = (
            SugarcaneVisionModel()
        )


    return _vision_model