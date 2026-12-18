
import json
import random
import ssl
import shutil
import urllib.request
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "input_validation"

TRAIN_DIR = DATA / "train" / "not_sugarcane"
VAL_DIR = DATA / "val" / "not_sugarcane"

DOWNLOAD_DIR = BASE / "coco_download"
ZIP_PATH = DOWNLOAD_DIR / "annotations.zip"
JSON_PATH = DOWNLOAD_DIR / "instances_train2017.json"

DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
TRAIN_DIR.mkdir(parents=True, exist_ok=True)
VAL_DIR.mkdir(parents=True, exist_ok=True)

ssl_context = ssl._create_unverified_context()

ANNOTATION_URL = (
    "https://images.cocodataset.org/annotations/"
    "annotations_trainval2017.zip"
)

print("Downloading COCO annotations (about 241 MB)...")

if not JSON_PATH.exists():
    with urllib.request.urlopen(
        ANNOTATION_URL,
        context=ssl_context,
        timeout=120
    ) as response:
        with open(ZIP_PATH, "wb") as output:
            shutil.copyfileobj(response, output)

    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        archive.extract(
            "annotations/instances_train2017.json",
            DOWNLOAD_DIR
        )

    extracted = DOWNLOAD_DIR / "annotations" / "instances_train2017.json"
    shutil.move(str(extracted), JSON_PATH)

print("Reading annotations...")

with open(JSON_PATH, "r", encoding="utf-8") as file:
    data = json.load(file)

person_ids = {
    annotation["image_id"]
    for annotation in data["annotations"]
    if annotation["category_id"] == 1
}

images = [
    image for image in data["images"]
    if image["id"] in person_ids
]

random.seed(42)
random.shuffle(images)

selected = images[:150]

print("Downloading 150 images...")

success = 0

for index, image in enumerate(selected):
    folder = TRAIN_DIR if index < 120 else VAL_DIR

    filename = f"person_{index + 1:03d}.jpg"
    destination = folder / filename

    url = (
        "https://images.cocodataset.org/train2017/"
        + image["file_name"]
    )

    try:
        with urllib.request.urlopen(
            url,
            context=ssl_context,
            timeout=30
        ) as response:
            with open(destination, "wb") as output:
                shutil.copyfileobj(response, output)

        success += 1
        print(f"Downloaded {success}/150")

    except Exception as error:
        if destination.exists():
            destination.unlink()

        print("Failed:", image["file_name"], error)

print("\nDownload completed.")
print("Successfully downloaded:", success)
print("Training folder:", TRAIN_DIR)
print("Validation folder:", VAL_DIR)
