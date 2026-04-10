# FaceMine: Facial Expression Recognition for Telehealth

**Deep learning pipeline for real-time 8-class facial emotion recognition from grayscale images, designed to enhance remote therapy sessions by providing clinicians with automated affect cues.**

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Overview

Remote therapy has become a critical component of mental healthcare delivery, yet clinicians report difficulty reading patient affect through video calls. FaceMine addresses this gap by building and comparing multiple convolutional neural network (CNN) architectures for classifying facial expressions into 8 emotion categories from 48×48 grayscale images.

This project was developed collaboratively as **Team FACEMINE** during graduate studies at the University of Virginia, as part of the Deep Learning curriculum.

### What This Project Demonstrates

- **Custom CNN architecture design**: Two original architectures (MyCNN, MyCNNv2) built from scratch with BatchNorm, dropout, and adaptive pooling
- **Transfer learning**: Adaptation of pre-trained ResNet18, VGG16, and DenseNet121 for grayscale emotion classification
- **Rigorous model comparison**: Evaluation using accuracy, F1-score, classification reports, and confusion matrices across all architectures
- **Reproducible ML pipeline**: Seed-controlled training, model serialization (.pth), and standardized evaluation framework
- **Healthcare AI application**: Designed with clinical deployment considerations for telehealth environments

---

## Emotion Classes

The model classifies facial expressions into 8 categories:

| Class | Emotion | Description |
|-------|---------|-------------|
| 0 | Angry | Brow lowering, lip pressing |
| 1 | Contempt | Unilateral lip corner raise |
| 2 | Disgust | Nose wrinkle, upper lip raise |
| 3 | Fear | Brow raise, mouth stretch |
| 4 | Happy | Lip corner pull, cheek raise |
| 5 | Neutral | Baseline, no expression |
| 6 | Sad | Brow furrow, lip corner depressor |
| 7 | Surprise | Brow raise, jaw drop |

---

## Model Architectures

### Custom Architectures

**MyCNN** — A compact 2-block CNN designed for fast inference:
```
Input (1×48×48)
  → Conv2d(1→32, 3×3) → BatchNorm → ReLU → MaxPool(2×2)     [32×24×24]
  → Conv2d(32→64, 3×3) → BatchNorm → ReLU → MaxPool(2×2)    [64×12×12]
  → Flatten → FC → Dropout → FC(8)
```

**MyCNNv2** — An enhanced version with deeper feature extraction and regularization, adding additional convolutional blocks and dropout layers for improved generalization.

### Transfer Learning Architectures

| Model | Base Architecture | Modification |
|-------|-------------------|--------------|
| **EmotionResNet18** | ResNet-18 (pretrained on ImageNet) | Modified first conv layer for 1-channel grayscale input; replaced final FC layer for 8-class output |
| **EmotionVGG16** | VGG-16 (pretrained on ImageNet) | Adapted input channels; replaced classifier head for 8 classes |
| **EmotionDenseNet121** | DenseNet-121 (pretrained on ImageNet) | Modified first conv layer for grayscale; replaced classifier for 8-class output |

---

## Pipeline

```
1. DATA LOADING & PREPROCESSING
   ├─ Load grayscale images (48×48 pixels)
   ├─ Apply transforms: Grayscale, Resize, ToTensor, Normalize
   ├─ Merge and split into train/test DataLoaders
   └─ Set random seeds (torch.manual_seed(42), np.random.seed(42))

2. MODEL ARCHITECTURE
   ├─ Define 5 CNN architectures (2 custom + 3 transfer learning)
   ├─ Initialize models on GPU/CPU device
   └─ Configure loss function (CrossEntropyLoss) and optimizer

3. TRAINING
   ├─ Train each model on training set
   ├─ Save trained weights to models/ directory (.pth files)
   └─ Load and verify saved models

4. EVALUATION
   ├─ Run inference on held-out test set
   ├─ Compute per-model: accuracy, F1-score (macro)
   ├─ Generate classification reports (precision, recall, F1 per class)
   ├─ Plot confusion matrices (seaborn heatmaps)
   └─ Compare all models side-by-side
```

---

## Project Structure

```
facemine-emotion-recognition/
│
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
│
├── notebooks/
│   └── FaceMine_Emotion_Recognition.ipynb    ← Main notebook (full pipeline)
│
├── models/                                    ← Trained model weights (.pth)
│   └── (generated during training — excluded from git)
│
├── data/                                      ← Image dataset
│   └── (not included — see Dataset section below)
│
└── output/
    └── figures/                               ← Confusion matrices, comparisons
```

---

## Dataset

This project uses facial expression image data in the following format:

- **Image size**: 48×48 pixels, grayscale (1 channel)
- **Classes**: 8 emotion categories (Angry, Contempt, Disgust, Fear, Happy, Neutral, Sad, Surprise)
- **Format**: Images organized in subdirectories by class label

Common facial expression datasets compatible with this pipeline include:

| Dataset | Source | Classes |
|---------|--------|---------|
| FER-2013 | [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013) | 7 emotions |
| FER+ | [Microsoft](https://github.com/microsoft/FERPlus) | 8 emotions (adds Contempt) |
| AffectNet | [AffectNet](http://mohammadmahoor.com/affectnet/) | 8 emotions |

> **Note**: Raw image data is not included in this repository due to size and licensing. Download the dataset and place images in `data/train/` and `data/test/` subdirectories organized by emotion label.

---

## How to Reproduce

### Prerequisites

- Python 3.9+
- CUDA-capable GPU (recommended) or CPU

### Setup

```bash
# Clone the repository
git clone https://github.com/Elisa-delaVega-Ricardo/facemine-emotion-recognition.git
cd facemine-emotion-recognition

# Install dependencies
pip install -r requirements.txt

# Place dataset in data/ directory (see Dataset section)

# Run the notebook
jupyter notebook notebooks/FaceMine_Emotion_Recognition.ipynb
```

### Training

The notebook handles the complete pipeline. Training produces `.pth` model weight files saved to the `models/` directory. Each model is trained independently and can be loaded for inference without retraining:

```python
model = MyCNN(num_classes=8)
model.load_state_dict(torch.load('models/MyCNN.pth'))
model.eval()
```

---

## Evaluation Methodology

All models are evaluated on the same held-out test set using:

| Metric | What It Measures |
|--------|-----------------|
| **Accuracy** | Overall percentage of correctly classified images |
| **F1-Score (macro)** | Harmonic mean of precision and recall, averaged equally across all 8 classes — accounts for class imbalance |
| **Precision** | Of images predicted as class X, what fraction actually were class X |
| **Recall** | Of images that were class X, what fraction did the model correctly identify |
| **Confusion Matrix** | Full 8×8 matrix showing prediction patterns and common misclassifications |

Classification reports and confusion matrices are generated using `scikit-learn` (`classification_report`, `confusion_matrix`) and visualized with `seaborn` heatmaps.

---

## Technical Details

### Preprocessing Pipeline

```python
transforms.Compose([
    transforms.Grayscale(),           # Ensure single channel
    transforms.Resize((48, 48)),      # Standardize dimensions
    transforms.ToTensor(),            # Convert to tensor [0, 1]
    transforms.Normalize(             # Normalize for training stability
        mean=[0.5], std=[0.5]
    )
])
```

### Reproducibility

All random processes are seeded for reproducibility:
```python
torch.manual_seed(42)
np.random.seed(42)
```

### Device Configuration

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

---

## Clinical Relevance

This project was designed with a telehealth application in mind. The key considerations for clinical deployment include:

- **Real-time inference**: Lightweight custom architectures (MyCNN) enable low-latency processing suitable for video call integration
- **Grayscale input**: Reduces computational requirements and is robust to lighting and color variations common in webcam feeds
- **8-class granularity**: Includes Contempt and Neutral classes that are clinically meaningful but often missing from simpler models
- **Transparency**: Classification reports provide per-class performance, enabling clinicians to understand model confidence and failure modes

---

## Tools & Libraries

| Library | Purpose |
|---------|---------|
| [PyTorch](https://pytorch.org/) | Neural network framework — model definition, training, inference |
| [torchvision](https://pytorch.org/vision/) | Pre-trained models (ResNet18, VGG16, DenseNet121), image transforms |
| [scikit-learn](https://scikit-learn.org/) | Evaluation metrics — accuracy, F1, classification reports, confusion matrices |
| [matplotlib](https://matplotlib.org/) | Plotting and figure generation |
| [seaborn](https://seaborn.pydata.org/) | Confusion matrix heatmap visualization |
| [Pillow](https://pillow.readthedocs.io/) | Image loading and preprocessing |
| [pandas](https://pandas.pydata.org/) | Data manipulation |
| [NumPy](https://numpy.org/) | Numerical computing |

---

## Team

**Team FACEMINE** — University of Virginia, M.S. Data Science

- **Elisa de la Vega Ricardo** — [LinkedIn](https://www.linkedin.com/in/elisa-delavega-ricardo) | [GitHub](https://github.com/Elisa-delaVega-Ricardo)

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
