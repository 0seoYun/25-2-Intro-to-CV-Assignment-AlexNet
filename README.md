# AlexNet Implementation for Histopathology Classification

**Course:** Introduction to Computer Vision

**Student Name:** Yun Youngseo (윤영서)

**Student ID:** 2022113174

---

## Table of Contents
- [Project Overview](#project-overview)
- [Reference Paper](#reference-paper)
- [Model Architecture Highlights](#model-architecture-highlights)
- [Hyperparameters](#hyperparameters)
- [Architecture Comparison: Paper vs. Code Implementation](#architecture-comparison-paper-vs-code-implementation)
- [Installation](#installation)
- [Dataset Setup](#dataset-setup)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Results](#results)
- [Key Features](#key-features)
- [References](#references)


## Project Overview

This project implements the AlexNet architecture from scratch using PyTorch to classify histopathology images. The implementation strictly follows the structural details proposed in the original paper by Krizhevsky et al. (2012), including specific layers like Local Response Normalization (LRN) that are historically significant.

The model is trained on a custom dataset to classify images into **4 distinct classes**:
- **Trophoblastic_tissue**
- **Hemorrhage**
- **Decidual_tissue**
- **Chorionic_villi**



## Reference Paper

- **Title:** ImageNet classification with deep convolutional neural networks
- **Authors:** Alex Krizhevsky, Ilya Sutskever, and Geoffrey E. Hinton
- **Conference:** Advances in Neural Information Processing Systems (NIPS), 2012


## Model Architecture Highlights

The model architecture mimics the original design (Figure 2 in the paper) with adjustments only for the input size and final output classes.

### A. Feature Extractor (Convolutional Layers)

**Input Processing:**
- Images are resized to **227 × 227 × 3**

**Conv Layer 1:**
- Kernel: 11 × 11, Stride: 4
- LRN (Local Response Normalization): Applied after ReLU to replicate the lateral inhibition mechanism described in the paper
- Max Pooling: 3 × 3, Stride: 2 (Overlapping pooling)

**Conv Layer 2:**
- Kernel: 5 × 5, Padding: 2
- Includes LRN and Max Pooling

**Conv Layers 3, 4, 5:**
- Stacked convolutional layers without pooling in between (Conv3 → Conv4) to capture complex features
- Conv5 is followed by Max Pooling

### B. Classifier (Fully Connected Layers)

**Flattening:**
- The output feature map of size **256 × 6 × 6** is flattened to a vector of size **9,216**

**Dropout (p=0.5):**
- Applied to the first two Fully Connected (FC) layers (FC6, FC7) during training to prevent overfitting

**Output Layer:**
- Modified from the original 1000 nodes (ImageNet) to **4 nodes** to match the histopathology dataset classes


## Hyperparameters

- **Optimizer:** Stochastic Gradient Descent (SGD)
- **Momentum:** 0.9
- **Weight Decay:** 0.0005
- **Batch Size:** 64
- **Learning Rate Strategy:** Initial LR of 0.01 with StepLR scheduler


## Architecture Comparison: Paper vs. Code Implementation

The following table details how each layer defined in the original AlexNet paper is mapped to the PyTorch implementation in this project.

| Layer | Paper Specification | PyTorch Code Implementation | Role / Notes |
|-------|--------------------|-----------------------------|--------------|
| Input | 224 × 3 (Cropped) | Input: (227, 227, 3) | Resized to match the spatial dimensions required for valid pooling |
| Conv1 | 96 kernels, 11 × 11, stride 4 | `nn.Conv2d(3, 96, ...)` | Extracts low-level features (edges, colors) |
| LRN 1 | Local Response Normalization | `nn.LocalResponseNorm(...)` | Paper Reproducibility: Simulates lateral inhibition |
| Pool 1 | Max Pool 3 × 3, stride 2 | `nn.MaxPool2d(...)` | Overlapping pooling to reduce spatial size |
| Conv2 | 256 kernels, 5 × 5, pad 2 | `nn.Conv2d(96, 256, ...)` | Extracts mid-level features |
| LRN 2 | Local Response Normalization | `nn.LocalResponseNorm(...)` | Applied after ReLU activation |
| Pool 2 | Max Pool 3 × 3, stride 2 | `nn.MaxPool2d(...)` | Reduces dimensionality |
| Conv3 | 384 kernels, 3 × 3, pad 1 | `nn.Conv2d(256, 384, ...)` | Deep feature extraction (No pooling here) |
| Conv4 | 384 kernels, 3 × 3, pad 1 | `nn.Conv2d(384, 384, ...)` | Connected directly to Conv3 |
| Conv5 | 256 kernels, 3 × 3, pad 1 | `nn.Conv2d(384, 256, ...)` | Final convolutional layer |
| Pool 3 | Max Pool 3 × 3, stride 2 | `nn.MaxPool2d(...)` | Prepares feature map for the classifier |
| Flatten | - | `torch.flatten(x, 1)` | Output shape: 256 × 6 × 6 → 9216 |
| FC6 | 4096 neurons | `nn.Linear` + Dropout | Dense layer with dropout for regularization |
| FC7 | 4096 neurons | `nn.Linear` + Dropout | Dense layer with dropout for regularization |
| FC8 | 1000 classes (ImageNet) | `nn.Linear(4096, 4)` | Modified: Adapted for 4-class histopathology classification |


## Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-capable GPU (recommended for training)

### Install Dependencies

```bash
# Clone the repository
git clone https://github.com/0seoYun/25-2-Intro-to-CV-Assignment-AlexNet.git
cd 25-2-Intro-to-CV-Assignment-AlexNet

# Install required packages
pip install -r requirements.txt
```


## Dataset Setup

1. Place your `POC_Dataset.zip` file in the project root directory
2. The script will automatically extract the dataset when you run the training

**Expected Dataset Structure:**
```
POC_Dataset/
├── Training/
│   ├── Trophoblastic_tissue/
│   ├── Hemorrhage/
│   ├── Decidual_tissue/
│   └── Chorionic_villi/
└── Testing/
    ├── Trophoblastic_tissue/
    ├── Hemorrhage/
    ├── Decidual_tissue/
    └── Chorionic_villi/
```

## Usage

### Training the Model

To train the AlexNet model on the histopathology dataset:

```bash
python alexnet_main.py
```

This will:
1. Automatically extract the dataset if not already done
2. Load and preprocess the images
3. Train the model for the specified number of epochs
4. Save the trained model as `alexnet_histopathology.pth`
5. Evaluate the model on the test set

### Command Line Output

During training, you will see:
- Current epoch progress
- Training loss
- Learning rate adjustments
- Final test accuracy

### Loading a Pretrained Model

```python
import torch
from alexnet_main import AlexNet

# Load the model
model = AlexNet(num_classes=4)
model.load_state_dict(torch.load('alexnet_histopathology.pth'))
model.eval()
```


## Project Structure

```
.
├── alexnet_main.py              # Main training script with AlexNet implementation
├── requirements.txt             # Python dependencies
├── README.md                    # Project documentation
├── POC_Dataset.zip              # Dataset (to be provided)
├── alexnet_histopathology.pth   # Trained model weights (generated after training)
└── data/                        # Extracted dataset (auto-generated)
    └── POC_Dataset/
        ├── Training/
        └── Testing/
```

---

## Results

### Preliminary Training Results (15 Epochs)

> **Note:** The following results are from a preliminary training run with only **15 epochs** to test the implementation. This is a limited training run and performance can be further improved with more epochs and hyperparameter tuning.

**Training Configuration:**
- Number of Epochs: 15
- Batch Size: 64
- Initial Learning Rate: 0.01
- Learning Rate Scheduler: StepLR (step_size=10, gamma=0.1)
- Optimizer: SGD (momentum=0.9, weight_decay=0.0005)

**Training Progress:**

| Epoch | Training Loss | Learning Rate |
|-------|---------------|---------------|
| 1     | 1.3647        | 0.01000       |
| 2     | 1.3560        | 0.01000       |
| 3     | 1.3554        | 0.01000       |
...
| 13    | 0.4821        | 0.00100       |
| 14    | 0.4604        | 0.00100       |
| 15    | 0.4534        | 0.00100       |

**Performance Metrics:**
- **Final Training Loss:** 0.4534
- **Training Time:** 0.65 minutes
- **Test Accuracy:** **76.37%**

**Observations:**
- The training loss decreased progressively from 1.3647 to 0.4534
- Learning rate reduction at epoch 10 (from 0.01 to 0.001) led to further loss decrease
- The model achieved 76.37% accuracy on the test set with only 15 epochs
- Fast training time (< 1 minute) demonstrates the efficiency of the implementation

**Future Improvements:**
- Training for more epochs (50-100) is expected to improve performance
- Fine-tuning learning rate schedule and hyperparameters
- Exploring additional data augmentation techniques
- Implementing class balancing if dataset is imbalanced

---

## Key Features

### 1. **Faithful Implementation of Original AlexNet**
- Includes Local Response Normalization (LRN) layers as specified in the original paper
- Uses overlapping max pooling (3×3 kernel, stride 2)
- Maintains the same layer structure and dimensions

### 2. **Data Augmentation**
- Random horizontal and vertical flips during training
- Image normalization to [-1, 1] range

### 3. **Training Optimizations**
- SGD optimizer with momentum (0.9) and weight decay (0.0005)
- StepLR scheduler to reduce learning rate during training
- Dropout (p=0.5) for regularization

### 4. **Automatic Dataset Handling**
- Automatic extraction of zipped dataset
- Error handling for missing or corrupted files

### 5. **GPU Acceleration**
- Automatic detection and usage of CUDA if available
- Efficient data loading with multiple workers

---

## Implementation Details

### Local Response Normalization (LRN)

The implementation uses PyTorch's `nn.LocalResponseNorm` with parameters:
- `size=5`: Number of neighboring channels
- `alpha=0.0001`: Scaling parameter
- `beta=0.75`: Exponent
- `k=2`: Bias constant

This follows the exact specification from the original paper to replicate the lateral inhibition mechanism.

### Image Preprocessing

**Training:**
```python
transforms.Compose([
    transforms.Resize((227, 227)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])
```

**Testing:**
```python
transforms.Compose([
    transforms.Resize((227, 227)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])
```

---

## References

1. Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. In Advances in Neural Information Processing Systems (NIPS) 2012.

2. Original AlexNet Paper: https://proceedings.neurips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf

