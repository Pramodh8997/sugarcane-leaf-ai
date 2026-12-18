"""
Dataset Downloader for Sugarcane Leaf AI
Downloads primary datasets via KaggleHub or prepares sample test images.
Primary: akilesh253/sugarcane-plant-diseases-dataset (19,926 images, 6 classes)
Supplemental: nirmalsankalana/sugarcane-leaf-disease-dataset (2,569 images)
"""

import os
import sys
import json
import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
SAMPLE_DIR = BASE_DIR / "data" / "sample_images"

CLASSES = [
    "Bacterial Blight",
    "Healthy",
    "Mosaic",
    "Red Rot",
    "Rust",
    "Yellow Leaf Disease"
]

def generate_synthetic_sample_images():
    """
    Creates high-fidelity visual representations of sugarcane leaves for each class
    with accurate characteristic lesion patterns (midrib reddening, mosaic mottling,
    rust pustules, chlorosis) for immediate testing and verification.
    """
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating representative sugarcane leaf sample images...")
    
    # Color definitions
    leaf_green = (46, 125, 50)
    leaf_light_green = (102, 187, 106)
    midrib_color = (200, 230, 201)
    red_rot_color = (183, 28, 28)
    rust_pustule = (191, 54, 12)
    mosaic_yellow = (230, 238, 156)
    blight_stripe = (109, 76, 65)
    
    np.random.seed(42)
    
    for cls in CLASSES:
        img = Image.new("RGB", (300, 300), color=leaf_green)
        draw = ImageDraw.Draw(img)
        
        # Add natural leaf blade texture
        for y in range(0, 300, 4):
            shade_var = np.random.randint(-15, 15)
            line_color = (
                max(0, min(255, leaf_green[0] + shade_var)),
                max(0, min(255, leaf_green[1] + shade_var)),
                max(0, min(255, leaf_green[2] + shade_var))
            )
            draw.line([(0, y), (300, y)], fill=line_color, width=2)
            
        # Draw prominent central midrib
        draw.rectangle([(142, 0), (158, 300)], fill=midrib_color)
        
        # Draw class-specific pathological features
        if cls == "Red Rot":
            # Dark red lesion along midrib with diagnostic white center patches
            draw.ellipse([(140, 60), (160, 240)], fill=red_rot_color)
            draw.ellipse([(145, 110), (155, 130)], fill=(245, 245, 245))
            draw.ellipse([(146, 170), (154, 190)], fill=(245, 245, 245))
            # Necrotic margin spreading outwards
            draw.polygon([(130, 100), (145, 120), (130, 140)], fill=(120, 20, 20))
            
        elif cls == "Rust":
            # Clustered raised reddish-brown / orange pustules
            for _ in range(45):
                rx = np.random.randint(40, 260)
                ry = np.random.randint(30, 270)
                if abs(rx - 150) > 12: # Avoid midrib
                    rw = np.random.randint(3, 7)
                    rh = np.random.randint(6, 14)
                    draw.ellipse([(rx, ry), (rx + rw, ry + rh)], fill=rust_pustule)
                    
        elif cls == "Mosaic":
            # Mottled mosaic patches of chlorotic light yellow against green
            for _ in range(35):
                mx = np.random.randint(20, 280)
                my = np.random.randint(20, 280)
                mw = np.random.randint(15, 40)
                mh = np.random.randint(8, 25)
                draw.rectangle([(mx, my), (mx + mw, my + mh)], fill=mosaic_yellow)
                
        elif cls == "Yellow Leaf Disease":
            # Intense yellowing along midrib and adjacent laminar tissue
            draw.rectangle([(135, 0), (165, 300)], fill=(255, 235, 59))
            for y in range(0, 300, 10):
                draw.polygon([(110, y), (165, y+5), (110, y+10)], fill=(255, 241, 118))
                draw.polygon([(190, y), (135, y+5), (190, y+10)], fill=(255, 241, 118))
                
        elif cls == "Bacterial Blight":
            # Long water-soaked pencil-thin stripes parallel to leaf veins
            for x_offset in [70, 100, 200, 230]:
                draw.line([(x_offset, 20), (x_offset, 280)], fill=blight_stripe, width=5)
                draw.line([(x_offset + 8, 40), (x_offset + 8, 260)], fill=(80, 50, 40), width=3)
                
        elif cls == "Healthy":
            # Vibrant, clean green leaf blade with smooth veins
            for y in range(0, 300, 20):
                draw.line([(150, y), (50, y + 25)], fill=leaf_light_green, width=1)
                draw.line([(150, y), (250, y + 25)], fill=leaf_light_green, width=1)
                
        # Apply gentle blur for realistic organic blending
        img = img.filter(ImageFilter.GaussianBlur(radius=1.2))
        
        filename = f"sample_{cls.lower().replace(' ', '_')}.jpg"
        out_path = SAMPLE_DIR / filename
        img.save(out_path, quality=92)
        print(f"Saved sample test image: {out_path}")

def download_kaggle_datasets():
    """
    Downloads datasets if Kaggle credentials are configured.
    """
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    try:
        import kagglehub
        print("KaggleHub found. Attempting download of akilesh253/sugarcane-plant-diseases-dataset...")
        path1 = kagglehub.dataset_download("akilesh253/sugarcane-plant-diseases-dataset")
        print(f"Downloaded primary dataset to: {path1}")
        return path1
    except Exception as e:
        print(f"Notice: Kaggle download did not execute ({e}).")
        print("To download the 19,926 images from Kaggle:")
        print("1. Set KAGGLE_USERNAME and KAGGLE_KEY environment variables (or kaggle.json in ~/.kaggle)")
        print("2. Run: python scripts/download_data.py --download")
        print("Proceeding with sample generation...")
        return None

def main():
    parser = argparse.ArgumentParser(description="Download or generate sugarcane leaf images.")
    parser.add_argument("--download", action="store_true", help="Download from Kaggle")
    parser.add_argument("--generate-samples", action="store_true", default=True, help="Generate sample images")
    args = parser.parse_args()
    
    if args.download:
        download_kaggle_datasets()
        
    if args.generate_samples:
        generate_synthetic_sample_images()

if __name__ == "__main__":
    main()
