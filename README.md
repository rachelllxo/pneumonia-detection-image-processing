# Pneumonia Detection AI from Chest X-Rays

An end-to-end explainable deep learning pipeline for detecting pneumonia from chest X-ray images using transfer learning, clinical threshold calibration, and Grad-CAM visual explanations.

**Test AUROC: 0.951 | Accuracy: up to 90.1% (threshold-tuned)**

---

## Overview

This project classifies chest X-rays as **NORMAL** or **PNEUMONIA** using a fine-tuned ResNet-50 backbone. Beyond prediction, it provides:

- **Threshold sensitivity analysis** for clinical screening calibration
- **Native Grad-CAM heatmaps** showing which lung regions drive the model's decision
- Fully reproducible pipeline in Google Colab (free GPU)

---
## Dataset
Chest X-Ray Images (Pneumonia) — Kaggle
~5,800 pediatric chest X-rays labeled NORMAL / PNEUMONIA.

## Requirements  
torch>=2.0
torchvision>=0.15
scikit-learn
opencv-python
matplotlib
numpy
Pillow
kagglehub
---

## Results

| Threshold | Normal Recall | Pneumonia Recall | Accuracy |
|-----------|---------------|------------------|----------|
| 0.3       | 46.2%         | 99.5%            | 79.5%    |
| 0.5       | 62.0%         | 98.7%            | 84.9%    |
| 0.7       | 75.6%         | 96.2%            | 88.5%    |
| 0.8       | 84.6%         | 93.3%            | 90.1%    |

**Best screening trade-off: Threshold 0.7–0.8** (high pneumonia sensitivity while recovering normal-class recall).

---

## Pipeline
Chest X-Ray Image
│
▼
ResNet-50 (ImageNet pre-trained, frozen backbone)
│
▼
Binary Classification Head (Normal vs Pneumonia)
│
├──► Probability Score + Threshold Calibration
│
└──► Native Grad-CAM Heatmap (spatial explanation)


---

## Quick Start (Google Colab)

1. Open `pneumonia_detection.ipynb` in [Google Colab](https://colab.research.google.com)
2. Set runtime to **GPU** (Runtime → Change runtime type → T4 GPU)
3. Run all cells

The notebook will:
- Download the Chest X-Ray Pneumonia dataset via `kagglehub`
- Fine-tune ResNet-50 (3 epochs, ~2 minutes on GPU)
- Evaluate AUROC and threshold sensitivity
- Generate Grad-CAM explanations

---

## Local Setup

'''bash
git clone https://github.com/<your-username>/pneumonia-detection-xai.git
cd pneumonia-detection-xai
pip install -r requirements.txt

import torch
from torchvision import models

model = models.resnet50(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("pneumonia_model.pth", map_location="cpu"))
model.eval()

## Sample Grad-CAM Output
The model focuses on lower pulmonary fields (consolidation regions) when predicting pneumonia, rather than irrelevant anatomy (ribs, background).
---
## License
MIT License
---
## Acknowledgments
Dataset: Paul Mooney — Chest X-Ray Pneumonia (Kaggle)
Backbone: ResNet-50 (He et al., 2016)
Grad-CAM: Selvaraju et al., 2017
