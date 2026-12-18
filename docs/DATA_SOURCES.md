# Sugarcane AI & RAG Data Sources

This document details the computer vision datasets and agronomic knowledge sources configured for the Sugarcane Leaf AI diagnostic pipeline.

---

## 1. Computer Vision Datasets

### A. Primary Dataset: `akilesh253/sugarcane-plant-diseases-dataset`
- **Total Images**: 19,926 high-resolution field and laboratory sugarcane leaf images.
- **Classes (6 categories)**:
  1. `Bacterial Blight`
  2. `Healthy`
  3. `Mosaic`
  4. `Red Rot`
  5. `Rust`
  6. `Yellow Leaf Disease`
- **Scientific Reference**: Published in *Nature Scientific Reports* (DOI: `10.1038/s41598-026-45453-w`).
- **Acquisition Protocol**: Handheld camera and mobile field imaging under varied tropical illumination.

### B. Supplemental Dataset: `nirmalsankalana/sugarcane-leaf-disease-dataset`
- **Total Images**: 2,569 curated images.
- **Classes**: Healthy, Mosaic, Red Rot, Rust, Yellow Leaf Disease.
- **Scientific Reference**: Published in *Frontiers in Plant Science* (DOI: `10.3389/fpls.2025.1669825`).
- **Use Case**: Cross-domain validation, augmentation, and out-of-distribution robustness testing.

---

## 2. Agricultural RAG Knowledge Base Sources

### A. Authoritative TNAU Sugarcane Disease Compendium
- **Institution**: Tamil Nadu Agricultural University (TNAU) Agritech Portal.
- **Key Disease Monographs**:
  - **Red Rot (*Colletotrichum falcatum*)**: Internal cane pith discoloration, midrib lesions, sett treatment, hot water therapy, resistant varieties (Co 86032, Co 0212).
  - **Smut (*Sporisorium scitamineum*)**: Black whip-like flagellum, roguing, Triadimefon sett dipping.
  - **Rust (*Puccinia melanocephala*)**: Pustule morphometry, Mancozeb (2g/L) spray protocols.
  - **Yellow Leaf Disease (SCYLV)**: Aphid vector control (*Melanaphis sacchari*) with Imidacloprid (0.3ml/L), virus-free tissue-cultured seed-canes.
  - **Pokkah Boeng & Physiological Disorders**: Chlorosis, top rot, nitrogen/iron deficiencies.
- **URL**: `https://www.agritech.tnau.ac.in/crop_protection/sugarcane_diseases/sugarcane_d1.html`

### B. Kaggle Agricultural Q&A Challenge (Sugarcane Filtered)
- **Source**: Tamil Agricultural Pest and Disease Q&A Dataset.
- **Scope**: Farmer queries, real-world vernacular symptom descriptions, field intervention timings, irrigation interactions, and spray tank mixing cautions.
- **URL**: `https://www.kaggle.com/competitions/the-uncharted-data-challenge/writeups/tamilagricultural-pest-and-disease-q-and-a-dataset`
