# 🔬 Deep Learning for Melanoma Detection

> **CSI 5155 – Machine Learning** | University of Ottawa | Fall 2025

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)

A deep learning system for **early detection of melanoma** through automated classification of dermoscopic skin lesion images using transfer learning with ResNet-50. Project made for the class CSI5155.

---

## Motivation

Skin cancer is one of the most prevalent cancers globally, with **melanoma** being the deadliest form. Early detection is critical:
- **99% survival rate** when caught early
- **27% survival rate** in late-stage diagnosis
- Traditional diagnosis is time-consuming and error-prone (~33% misdiagnosis rate)

**Goal:** Develop a CNN-based screening tool to assist dermatologists in identifying suspicious lesions.

---

## Dataset: HAM10000

- **10,015 dermoscopic images** across 7 diagnostic categories
- **7,470 unique lesions** from two clinical sites
- **Class imbalance:** 67% benign nevi, 11% melanoma, down to 1% rare lesions

![Class Distribution](figures/class_distribution.png)

---

## Approach

### Model Architecture
- **ResNet-50** pre-trained on ImageNet (transfer learning)
- Custom classification head with dropout regularization
- **24.6M parameters**

### Addressing Class Imbalance
- Weighted random sampling during training  
- Extensive data augmentation (rotation, flips, color jitter)  
- Stratified train/val/test split (80/10/10)  

### Training
- **Optimizer:** Adam (LR=1e-4, weight decay=1e-4)
- **Scheduler:** Cosine annealing
- **Early stopping:** Patience=10

![Training History](figures/training_history.png)

---

## Key Results

### 7-Class Classification

| Metric | Logistic Regression | ResNet-50 | Improvement |
|--------|--------------------:|----------:|------------:|
| **Accuracy** | 69.5% | **81.2%** | +11.7% |
| **F1-Score (Macro)** | 37.3% | **71.0%** | +33.8% |
| **ROC-AUC** | 0.873 | **0.956** | +0.083 |

![Confusion Matrix](figures/resnet50_confusion_matrix.png)

### Binary Malignant vs Benign

For clinical screening, we group lesions into malignant (mel, bcc, akiec) vs benign:

| Threshold | Sensitivity | Specificity | PPV | NPV |
|-----------|-------------|-------------|-----|-----|
| Default (0.50) | 73.3% | 90.3% | 65.5% | 93.1% |
| **Youden Optimal (0.067)** | **89.6%** | 79.6% | 52.5% | **96.8%** |

- **ROC-AUC:** 0.917
- Only **21 malignant lesions missed** at optimal threshold

![Binary Classification](figures/binary_roc_pr_curves.png)

---

## Model Interpretability

### Feature Space Visualization (t-SNE)
ResNet-50 learns discriminative features that separate lesion classes far better than raw pixels:

![t-SNE Comparison](figures/tsne_comparison.png)

### Grad-CAM Attention Maps
The model correctly focuses on lesion boundaries, not surrounding skin:

![Grad-CAM Visualization](figures/gradcam_visualization.png)

---

## Fairness Analysis

We evaluated performance across demographic groups:

### Sex-Based Performance
- **Female patients:** 85.9% accuracy
- **Male patients:** 77.6% accuracy
- Sensitivity higher for males (+8.4%)

### Age-Based Performance
| Age Group | Accuracy | Sensitivity |
|-----------|----------|-------------|
| <40 | 84.3% | **26.1%** ⚠️ |
| 40-60 | 85.8% | **83.0%** ✅ |
| >60 | 69.7% | 77.8% |

**Critical Finding:** The model shows severely degraded sensitivity (26.1%) for patients under 40, likely due to limited malignant samples in this age group during training.

![Fairness Analysis](figures/fairness_analysis.png)

---

## Model Calibration

- **Brier Score:** 0.109 (good calibration)
- **Expected Calibration Error:** 0.113
- Model is slightly overconfident at high confidence levels

![Calibration Plots](figures/calibration_plots.png)

---

## Limitations

- **Demographic bias:** Limited representation of darker skin tones
- **Class imbalance:** Insufficient samples for rare lesion types
- **Single modality:** Only dermoscopic images, no patient metadata

---

## Citation

```bibtex
@article{tschandl2018ham10000,
  title={The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions},
  author={Tschandl, Philipp and Rosendahl, Cliff and Kittler, Harald},
  journal={Scientific Data},
  volume={5},
  pages={180161},
  year={2018}
}
```

---

## License

This project is part of academic coursework at the University of Ottawa.
