"""
Improved EfficientNet-B0 Training Pipeline
for 5-Class Sugarcane Leaf Disease Classification

Classes:
1. Healthy
2. Mosaic
3. Red Rot
4. Rust
5. Yellow Leaf Disease
"""

import copy
import json
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix, f1_score


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
CONFIG_DIR = BASE_DIR / "config"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# IMAGE NORMALIZATION
# ============================================================

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# ============================================================
# BUILD EFFICIENTNET-B0 MODEL
# ============================================================

def build_model(num_classes):

    print("\nLoading pretrained EfficientNet-B0...")

    try:
        weights = models.EfficientNet_B0_Weights.DEFAULT

        model = models.efficientnet_b0(
            weights=weights
        )

    except Exception as e:

        print("\nWarning: Could not load pretrained weights.")
        print("Error:", e)
        print("Loading EfficientNet-B0 without pretrained weights...\n")

        model = models.efficientnet_b0(
            weights=None
        )

    in_features = model.classifier[1].in_features

    model.classifier[1] = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(
            in_features,
            num_classes
        )
    )

    return model


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate(
    model,
    loader,
    device,
    classes
):

    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)

            outputs = model(images)

            predictions = outputs.argmax(
                dim=1
            ).cpu().tolist()

            y_pred.extend(predictions)

            y_true.extend(
                labels.tolist()
            )

    report = classification_report(
        y_true,
        y_pred,
        target_names=classes,
        output_dict=True,
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro"
    )

    confusion = confusion_matrix(
        y_true,
        y_pred
    ).tolist()

    return report, macro_f1, confusion


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train(
    epochs=35,
    batch_size=32,
    head_epochs=4,
    head_lr=1e-4,
    backbone_lr=1e-5,
    patience=7
):

    print("\n")
    print("=" * 70)
    print("SUGARCANE LEAF DISEASE MODEL TRAINING")
    print("=" * 70)


    # ========================================================
    # DATASET DIRECTORIES
    # ========================================================

    train_dir = PROCESSED_DIR / "train"
    val_dir = PROCESSED_DIR / "val"
    test_dir = PROCESSED_DIR / "test"


    for folder in [
        train_dir,
        val_dir,
        test_dir
    ]:

        if not folder.exists():

            raise FileNotFoundError(
                f"\nDataset folder not found:\n{folder}"
            )


    # ========================================================
    # TRAINING TRANSFORMS
    # ========================================================

    train_tf = transforms.Compose([

        transforms.RandomResizedCrop(
            224,
            scale=(0.75, 1.0),
            ratio=(0.9, 1.1)
        ),

        transforms.RandomHorizontalFlip(
            p=0.5
        ),

        transforms.RandomRotation(
            10
        ),

        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.10,
            hue=0.03
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            MEAN,
            STD
        )
    ])


    # ========================================================
    # VALIDATION / TEST TRANSFORMS
    # ========================================================

    eval_tf = transforms.Compose([

        transforms.Resize(
            256
        ),

        transforms.CenterCrop(
            224
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            MEAN,
            STD
        )
    ])


    # ========================================================
    # LOAD DATASETS
    # ========================================================

    print("\nLoading datasets...")

    train_ds = datasets.ImageFolder(
        train_dir,
        transform=train_tf
    )

    val_ds = datasets.ImageFolder(
        val_dir,
        transform=eval_tf
    )

    test_ds = datasets.ImageFolder(
        test_dir,
        transform=eval_tf
    )


    # ========================================================
    # DETECT CLASSES
    # ========================================================

    classes = train_ds.classes

    num_classes = len(classes)


    # ========================================================
    # CHECK CLASS CONSISTENCY
    # ========================================================

    if classes != val_ds.classes:

        raise RuntimeError(
            "\nTrain and validation classes do not match.\n"
            f"Train: {classes}\n"
            f"Validation: {val_ds.classes}"
        )


    if classes != test_ds.classes:

        raise RuntimeError(
            "\nTrain and test classes do not match.\n"
            f"Train: {classes}\n"
            f"Test: {test_ds.classes}"
        )


    # ========================================================
    # PRINT DATASET INFORMATION
    # ========================================================

    print("\nDetected Classes:")

    for index, name in enumerate(classes):

        print(
            f"  {index}: {name}"
        )


    print(
        f"\nNumber of Classes: {num_classes}"
    )

    print(
        f"Training Images: {len(train_ds)}"
    )

    print(
        f"Validation Images: {len(val_ds)}"
    )

    print(
        f"Test Images: {len(test_ds)}"
    )


    # ========================================================
    # SAVE CLASS NAMES
    # ========================================================

    with open(
        CONFIG_DIR / "classes.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "classes": classes
            },
            file,
            indent=4
        )


    # ========================================================
    # SELECT DEVICE
    # ========================================================

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


    print(
        f"\nTraining Device: {device}"
    )


    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )


    # ========================================================
    # DATA LOADERS
    # ========================================================

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )


    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )


    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )


    # ========================================================
    # CLASS WEIGHTS
    # ========================================================

    class_counts = torch.bincount(
        torch.tensor(
            train_ds.targets
        ),
        minlength=num_classes
    ).float()


    class_weights = (
        class_counts.sum()
        /
        (
            num_classes
            *
            class_counts.clamp_min(1)
        )
    )


    class_weights = (
        class_weights
        /
        class_weights.mean()
    )


    print("\nClass Distribution:")


    for name, count, weight in zip(
        classes,
        class_counts,
        class_weights
    ):

        print(
            f"  {name}: "
            f"{int(count)} images "
            f"| Weight: {weight:.3f}"
        )


    # ========================================================
    # BUILD MODEL
    # ========================================================

    model = build_model(
        num_classes
    )

    model = model.to(
        device
    )


    # ========================================================
    # LOSS FUNCTION
    # ========================================================

    criterion = nn.CrossEntropyLoss(

        weight=class_weights.to(
            device
        ),

        label_smoothing=0.02
    )


    # ========================================================
    # STAGE 1
    # TRAIN CLASSIFIER HEAD
    # ========================================================

    print("\n")
    print("=" * 70)
    print("STAGE 1 - CLASSIFIER HEAD TRAINING")
    print("=" * 70)


    for parameter in model.features.parameters():

        parameter.requires_grad = False


    optimizer = torch.optim.AdamW(

        model.classifier.parameters(),

        lr=head_lr,

        weight_decay=0.0001
    )


    # ========================================================
    # BEST MODEL TRACKING
    # ========================================================

    best_f1 = -1.0

    best_epoch = 0

    best_state = None

    bad_epochs = 0


    # ========================================================
    # TRAINING LOOP
    # ========================================================

    for epoch in range(epochs):


        # ====================================================
        # STAGE 2
        # UNFREEZE BACKBONE
        # ====================================================

        if epoch == head_epochs:

            print("\n")
            print("=" * 70)
            print("STAGE 2 - FULL EFFICIENTNET FINE-TUNING")
            print("=" * 70)


            for parameter in model.features.parameters():

                parameter.requires_grad = True


            optimizer = torch.optim.AdamW(

                [

                    {
                        "params":
                        model.features.parameters(),

                        "lr":
                        backbone_lr
                    },

                    {
                        "params":
                        model.classifier.parameters(),

                        "lr":
                        head_lr
                    }

                ],

                weight_decay=0.0001
            )


        # ====================================================
        # TRAIN
        # ====================================================

        model.train()


        running_loss = 0.0

        correct = 0

        total = 0


        for images, labels in train_loader:


            images = images.to(
                device
            )

            labels = labels.to(
                device
            )


            optimizer.zero_grad(
                set_to_none=True
            )


            outputs = model(
                images
            )


            loss = criterion(
                outputs,
                labels
            )


            loss.backward()


            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )


            optimizer.step()


            running_loss += (
                loss.item()
                *
                images.size(0)
            )


            predictions = outputs.argmax(
                dim=1
            )


            correct += (
                predictions == labels
            ).sum().item()


            total += images.size(0)


        # ====================================================
        # TRAIN METRICS
        # ====================================================

        train_loss = (
            running_loss
            /
            max(total, 1)
        )


        train_accuracy = (
            correct
            /
            max(total, 1)
        )


        # ====================================================
        # VALIDATION
        # ====================================================

        val_report, val_f1, val_cm = evaluate(

            model,

            val_loader,

            device,

            classes
        )


        val_accuracy = (
            val_report["accuracy"]
        )


        # ====================================================
        # PRINT EPOCH RESULTS
        # ====================================================

        print(
            f"\nEpoch "
            f"{epoch + 1}/{epochs}"
        )


        print(
            f"Train Loss: "
            f"{train_loss:.4f}"
        )


        print(
            f"Train Accuracy: "
            f"{train_accuracy * 100:.2f}%"
        )


        print(
            f"Validation Accuracy: "
            f"{val_accuracy * 100:.2f}%"
        )


        print(
            f"Validation Macro-F1: "
            f"{val_f1 * 100:.2f}%"
        )


        # ====================================================
        # SAVE BEST MODEL
        # ====================================================

        if val_f1 > best_f1:

            best_f1 = val_f1

            best_epoch = (
                epoch + 1
            )

            best_state = copy.deepcopy(
                model.state_dict()
            )

            bad_epochs = 0


            torch.save(

                model.state_dict(),

                MODELS_DIR
                /
                "efficientnet_b0_sugarcane.pth"
            )


            print(
                "BEST MODEL CHECKPOINT SAVED"
            )


        else:

            bad_epochs += 1


        # ====================================================
        # EARLY STOPPING
        # ====================================================

        if bad_epochs >= patience:

            print(
                "\nEarly stopping activated."
            )

            break


    # ========================================================
    # CHECK BEST MODEL
    # ========================================================

    if best_state is None:

        raise RuntimeError(
            "\nTraining failed. "
            "No model checkpoint was generated."
        )


    # ========================================================
    # LOAD BEST MODEL
    # ========================================================

    model.load_state_dict(
        best_state
    )


    # ========================================================
    # FINAL TEST EVALUATION
    # ========================================================

    print("\n")
    print("=" * 70)
    print("FINAL TEST EVALUATION")
    print("=" * 70)


    test_report, test_f1, confusion = evaluate(

        model,

        test_loader,

        device,

        classes
    )


    test_accuracy = (
        test_report["accuracy"]
    )


    # ========================================================
    # SAVE METRICS
    # ========================================================

    metrics = {

        "model":
        "EfficientNet-B0",

        "num_classes":
        num_classes,

        "classes":
        classes,

        "training_images":
        len(train_ds),

        "validation_images":
        len(val_ds),

        "test_images":
        len(test_ds),

        "best_epoch":
        best_epoch,

        "best_validation_macro_f1":
        best_f1,

        "test_accuracy":
        test_accuracy,

        "test_macro_f1":
        test_f1,

        "classification_report":
        test_report,

        "confusion_matrix":
        confusion,

        "device":
        str(device)
    }


    with open(

        MODELS_DIR /
        "metrics.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            metrics,

            file,

            indent=4
        )


    # ========================================================
    # SAVE CLASS NAMES
    # ========================================================

    with open(

        MODELS_DIR /
        "class_names.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            classes,

            file,

            indent=4
        )


    # ========================================================
    # FINAL RESULTS
    # ========================================================

    print("\n")
    print("=" * 70)
    print("FINAL TEST RESULTS")
    print("=" * 70)


    print(
        f"\nTest Accuracy: "
        f"{test_accuracy * 100:.2f}%"
    )


    print(
        f"Test Macro-F1: "
        f"{test_f1 * 100:.2f}%"
    )


    print(
        f"Best Validation Macro-F1: "
        f"{best_f1 * 100:.2f}%"
    )


    print(
        f"Best Epoch: "
        f"{best_epoch}"
    )


    # ========================================================
    # PER-CLASS PERFORMANCE
    # ========================================================

    print("\n")
    print("=" * 70)
    print("PER-CLASS PERFORMANCE")
    print("=" * 70)


    for class_name in classes:


        if class_name in test_report:


            precision = test_report[
                class_name
            ]["precision"]


            recall = test_report[
                class_name
            ]["recall"]


            f1 = test_report[
                class_name
            ]["f1-score"]


            print(
                f"\n{class_name}"
            )


            print(
                f"  Precision: "
                f"{precision * 100:.2f}%"
            )


            print(
                f"  Recall: "
                f"{recall * 100:.2f}%"
            )


            print(
                f"  F1-Score: "
                f"{f1 * 100:.2f}%"
            )


    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    print("\n")
    print("=" * 70)
    print("CONFUSION MATRIX")
    print("=" * 70)


    print("\nClass order:")


    for index, class_name in enumerate(
        classes
    ):

        print(
            f"{index}: {class_name}"
        )


    print("\nMatrix:")


    for row in confusion:

        print(row)


    # ========================================================
    # COMPLETE
    # ========================================================

    print("\n")
    print("=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)


    print("\nModel saved to:")

    print(
        MODELS_DIR
        /
        "efficientnet_b0_sugarcane.pth"
    )


    print("\nMetrics saved to:")

    print(
        MODELS_DIR
        /
        "metrics.json"
    )


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    parser = argparse.ArgumentParser(

        description=
        "Train EfficientNet-B0 "
        "for 5-class Sugarcane Leaf Disease"
    )


    parser.add_argument(

        "--epochs",

        type=int,

        default=35
    )


    parser.add_argument(

        "--batch-size",

        type=int,

        default=32
    )


    parser.add_argument(

        "--head-epochs",

        type=int,

        default=4
    )


    parser.add_argument(

        "--head-lr",

        type=float,

        default=1e-4
    )


    parser.add_argument(

        "--backbone-lr",

        type=float,

        default=1e-5
    )


    parser.add_argument(

        "--patience",

        type=int,

        default=7
    )


    args = parser.parse_args()


    train(

        epochs=args.epochs,

        batch_size=args.batch_size,

        head_epochs=args.head_epochs,

        head_lr=args.head_lr,

        backbone_lr=args.backbone_lr,

        patience=args.patience
    )


# ============================================================
# RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()