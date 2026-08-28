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
