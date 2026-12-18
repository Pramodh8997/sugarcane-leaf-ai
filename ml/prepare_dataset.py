from pathlib import Path
import random
import shutil

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data" / "dataset"
OUTPUT = ROOT / "data" / "processed"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SEED = 42

random.seed(SEED)

# Your NEW dataset has 5 classes
CLASS_MAPPING = {
    "Healthy": "Healthy",
    "Mosaic": "Mosaic",
    "RedRot": "Red Rot",
    "Rust": "Rust",
    "Yellow": "Yellow Leaf Disease",
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


def main():

    print("=" * 60)
    print("SUGARCANE LEAF DATASET PREPARATION")
    print("=" * 60)

    # Check source dataset
    if not SOURCE.exists():
        raise FileNotFoundError(
            f"\nDataset not found:\n{SOURCE}\n\n"
            "Expected structure:\n"
            "data/dataset/Healthy\n"
            "data/dataset/Mosaic\n"
            "data/dataset/RedRot\n"
            "data/dataset/Rust\n"
            "data/dataset/Yellow\n"
        )

    # Remove old processed dataset
    if OUTPUT.exists():
        print("\nRemoving OLD processed dataset...")
        shutil.rmtree(OUTPUT)

    # Create train/val/test folders
    for split in ["train", "val", "test"]:
        for class_name in CLASS_MAPPING.values():
            (OUTPUT / split / class_name).mkdir(
                parents=True,
                exist_ok=True
            )

    total_images = 0

    # Process each class
    for source_class, target_class in CLASS_MAPPING.items():

        source_folder = SOURCE / source_class

        if not source_folder.exists():
            print(
                f"\nWARNING: Folder not found: "
                f"{source_folder}"
            )
            continue

        # Find all images recursively
        images = [
            p for p in source_folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        # Remove duplicate files based on file hash
        unique_images = []
        hashes = set()

        import hashlib

        for image in images:

            try:
                file_hash = hashlib.md5(
                    image.read_bytes()
                ).hexdigest()
            except Exception:
                continue

            if file_hash not in hashes:
                hashes.add(file_hash)
                unique_images.append(image)

        images = unique_images

        # Shuffle
        random.shuffle(images)

        n = len(images)

        # Calculate split sizes
        train_end = int(n * TRAIN_RATIO)
        val_end = train_end + int(n * VAL_RATIO)

        train_images = images[:train_end]
        val_images = images[train_end:val_end]
        test_images = images[val_end:]

        print(f"\nClass: {source_class}")
        print(f"  Total unique images : {n}")
        print(f"  Train               : {len(train_images)}")
        print(f"  Validation          : {len(val_images)}")
        print(f"  Test                : {len(test_images)}")

        splits = {
            "train": train_images,
            "val": val_images,
            "test": test_images
        }

        for split, split_images in splits.items():

            destination = OUTPUT / split / target_class

            for index, image in enumerate(split_images):

                new_name = (
                    f"{source_class}_{index:07d}"
                    + image.suffix.lower()
                )

                shutil.copy2(
                    image,
                    destination / new_name
                )

        total_images += n

    print("\n" + "=" * 60)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 60)

    print(f"\nTotal unique images: {total_images}")

    print("\nClasses:")

    for class_name in CLASS_MAPPING.values():
        print(f"  - {class_name}")

    print("\nSplit:")
    print("  70% Train")
    print("  15% Validation")
    print("  15% Test")

    print("\nProcessed dataset:")
    print(OUTPUT)

    print("\nExpected structure:")
    print("data/processed/train/")
    print("data/processed/val/")
    print("data/processed/test/")


if __name__ == "__main__":
    main()