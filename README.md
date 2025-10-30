# ASL Medical Sign Language Recognition and Translation

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.10+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Complete pipeline for American Sign Language (ASL) medical sign recognition and translation using I3D feature extraction, multi-template DTW classification, and T5 transformer translation. This repository contains the refactored and cleaned codebase for the thesis project.

---

## Key Results (Test Set)

| Component                   | Metric                     | Value   | Status          |
| :-------------------------- | :------------------------- | :------ | :-------------- |
| **Word Recognition** | Accuracy                   | 92.00%  | ✅ Excellent    |
| **Word Recognition** | Macro F1                   | 0.9193  | ✅ Excellent    |
| **Sentence Classification** | All Correct Acc            | 67.17%  | ✅ Strong       |
| **Sentence Classification** | Macro F1                   | 0.8533  | ✅ Strong       |
| **Sentence Classification** | Partial Understanding      | 100.00% | ✅ Robust       |
| **Sentence Classification** | Average Penalty            | 0.117   | ✅ Low          |
| **Translation** | BERTScore F1 (Penalized) | 0.8277  | ✅ Good         |
| **Translation** | METEOR (Penalized)       | 0.5314  | ✅ Acceptable |

---

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone [https://github.com/YOUR_USERNAME/ASL-Translation-Thesis.git](https://github.com/YOUR_USERNAME/ASL-Translation-Thesis.git)
cd ASL-Translation-Thesis

# Create a virtual environment (recommended)
python -m venv venv
# Activate (Windows)
.\venv\Scripts\activate
# Activate (macOS/Linux)
# source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download NLTK data (if first time)
python -m nltk.downloader punkt wordnet

### 2. Configuration
* Edit config.py to set correct absolute paths for your video data (VIDEO_DIRS, DATASET_JSON) and pre-trained models (I3D_WEIGHTS_PATH).
* Ensure your video files and dataset.json are accessible at the specified paths.
