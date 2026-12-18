import random
import shutil
from pathlib import Path

BASE = Path("data/input_validation")

TRAIN = BASE / "train" / "sugarcane"
VAL = BASE / "val" / "sugarcane"

VAL.mkdir(parents=True, exist_ok=True)

random.seed(42)

extensions = {".jpg", ".jpeg", ".png", ".bmp"}

for disease_folder in TRAIN.iterdir():

    if not disease_folder.is_dir():
        continue

    images = [
        f for f in disease_folder.iterdir()
        if f.is_file() and f.suffix.lower() in extensions
    ]

    random.shuffle(images)

    count = int(len(images) * 0.20)

    val_disease = VAL / disease_folder.name
    val_disease.mkdir(parents=True, exist_ok=True)

    for image in images[:count]:
        shutil.move(str(image), str(val_disease / image.name))

    print(f"{disease_folder.name}: moved {count} images")

print("Sugarcane validation split completed!")