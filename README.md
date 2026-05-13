# Explainable Vision Transformer Framework for Multi-Surface Structural Crack Severity Prediction in Smart Civil Infrastructure

## Overview

This repository contains the implementation, preprocessing workflow, experimental resources, and explainability analysis for structural crack severity prediction using deep learning and explainable AI.

The proposed framework integrates:
- Multi-surface crack dataset harmonization
- AI-assisted severity annotation
- Comparative deep learning benchmarking
- EfficientNet-B0 classification
- Grad-CAM explainability analysis

---

## Dataset Sources

This work utilizes publicly available datasets:
1. StructDamage Dataset
2. CCIC Dataset

Official dataset links are provided in:
dataset_links.txt

---

## Crack Severity Classes

- NonCrack
- Minor
- Moderate
- Severe

---

## Deep Learning Models Evaluated

- CNN
- ResNet50
- EfficientNet-B0
- Vision Transformer (ViT)

---

## Best Performance

| Model | Accuracy |
|---|---|
| CNN | 85.99% |
| ResNet50 | 93.29% |
| EfficientNet-B0 | 93.88% |
| Vision Transformer | 92.79% |

EfficientNet-B0 achieved the best overall performance.

---

## Explainability

Grad-CAM visualization was used to highlight crack-focused spatial attention regions and improve engineering interpretability.

---

## Repository Structure

- figures/ → Generated figures and plots
- scripts/ → Training and preprocessing scripts
- metadata/ → Dataset metadata
- sample_images/ → Representative crack samples

---

## Requirements

Install dependencies using:

pip install -r requirements.txt

---

## Reproducibility

The repository includes:
- preprocessing workflow,
- training scripts,
- metadata,
- explainability analysis,
- experimental resources.

Pretrained model weights are not included due to runtime limitations. 
The provided scripts allow reproduction of the experimental workflow.

---

## Citation

If you use this repository, please cite the corresponding research article.
