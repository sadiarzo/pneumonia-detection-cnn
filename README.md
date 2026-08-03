# Pneumonia Detection from Chest X-Rays (CNN vs. ResNet18)

A deep learning project that classifies chest X-ray images as **NORMAL** or **PNEUMONIA**, built
to compare a custom Convolutional Neural Network against a transfer-learning approach using a
pretrained ResNet18. Implemented in PyTorch.

## Dataset
[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
from Kaggle — ~5,800 pediatric chest X-ray images. *(Dataset is not included in this repo; download
it from Kaggle.)*

## Approach
- **Two models compared:** a custom CNN trained from scratch vs. a pretrained **ResNet18** adapted
  for binary classification via transfer learning (frozen feature layers, replaced classifier head).
- **Preprocessing & training improvements:** image resizing/normalization, data augmentation, batch
  normalization, and class-imbalance handling.
- **Validation fix:** the dataset's original validation set held only 16 images, so a new **80/20
  split** was created from the training data for reliable validation.
- **Interpretability:** Grad-CAM visualizations highlight the lung regions driving each prediction.

## Results
| Model | Test Accuracy | ROC-AUC |
|-------|---------------|---------|
| Custom CNN (improved) | 76.76% | — |
| **ResNet18 (transfer learning)** | **85.9%** | **0.95** |

ResNet18 achieved a stronger precision/recall balance and superior class separation. See
[`report.pdf`](report.pdf) for the full write-up, confusion matrices, and ROC analysis.

## Running it
Open `pneumonia_detection.ipynb` in Jupyter or Google Colab, point the data path at the Kaggle
dataset, and run the cells. A GPU runtime is recommended for training.

## Tech
Python · PyTorch · torchvision · Grad-CAM · matplotlib / seaborn

## Acknowledgments
Completed as a 6-person team project for CS478 (Deep Learning) at CSUSM.
