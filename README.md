# AI-Generated Image Detection

CECS 456 — Machine Learning Semester Project

## Introduction

This project investigates the use of convolutional neural
networks (CNNs) to distinguish real photographs from
AI-generated images. In addition to evaluating classification
performance on original images, the project examines how
JPEG compression and Gaussian blur affect the reliability
of the trained models.

## Team Members

| Team Member | Model | Training Approach |
|---|---|---|
| Jesus Vaquero | Custom CNN | Training from scratch |
| Emiliano Chavez | ResNet-18 | Fine-tuning ImageNet-pretrained weights |

## Dataset

The project uses the [CIFAKE: Real and AI-Generated Synthetic Images](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) dataset from Kaggle.

CIFAKE contains 120,000 RGB images with an original
resolution of 32 x 32 pixels. The images are equally
distributed between two classes: REAL and FAKE.

The original training directory contains 100,000 images,
while the original test directory contains 20,000 images.

A fixed random seed of 42 is used to reserve 15% of the
original training directory for validation.

| Dataset Split | Number of Images |
|---|---:|
| Training | 85,000 |
| Validation | 15,000 |
| Testing | 20,000 |
| Total | 120,000 |

The test dataset is kept separate from model training
and checkpoint selection.

### Dataset Directory

Download and extract CIFAKE into the following structure:

```text
data/CIFAKE/
├── train/
│   ├── REAL/
│   └── FAKE/
└── test/
    ├── REAL/
    └── FAKE/
```

The dataset is not included in this repository.

## Models

### Custom CNN

The Custom CNN is trained from scratch and contains
four convolutional layers followed by global average
pooling and a fully connected classification layer.

| Layer | Output Dimensions (C x H x W) |
|---|---|
| Input | 3 x 32 x 32 |
| Convolution Block 1 + Max Pooling | 32 x 16 x 16 |
| Convolution Block 2 + Max Pooling | 64 x 8 x 8 |
| Convolution Block 3 + Max Pooling | 128 x 4 x 4 |
| Convolution Block 4 | 256 x 4 x 4 |
| Adaptive Average Pooling | 256 x 1 x 1 |
| Flatten and Dropout | 256 |
| Fully Connected Layer | 2 |

Each convolutional layer uses a 3 x 3 kernel, stride 1,
padding 1, batch normalization, and ReLU activation.
The first three convolutional blocks use 2 x 2 max pooling.

The classifier uses dropout with a probability of 0.35
before producing two output logits.

Total trainable parameters: 389,890.

### ResNet-18

The second model uses an ImageNet-pretrained ResNet-18
architecture. Its final fully connected layer is replaced
with a two-output classification layer for the REAL and
FAKE classes.

## Preprocessing

Both models use the same deterministic dataset partition
and held-out test images.

| Setting | Custom CNN | ResNet-18 (Current Configuration) |
|---|---|---|
| Input Resolution | 32 x 32 | 128 x 128 |
| Random Horizontal Flip | Yes | Yes |
| Random Rotation | No | Yes |
| Normalization | ImageNet mean and standard deviation | ImageNet mean and standard deviation |
| Random Seed | 42 | 42 |

Random augmentation is applied only to training images.

The Custom CNN retains the original image resolution
to avoid unnecessary interpolation. Random rotation
is excluded from its training preprocessing to avoid
introducing additional interpolation and border artifacts.

## Installation

Clone the repository:

```bash
git clone https://github.com/JesusVro/cifake-image-detection.git
cd cifake-image-detection
```

Create a Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows, activate the environment using:

```text
.venv\Scripts\activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The training and evaluation scripts automatically select
CUDA, Apple MPS, or CPU depending on availability.

## Training

### Custom CNN Experimental Settings

| Hyperparameter | Value |
|---|---|
| Epochs | 10 |
| Batch Size | 64 |
| Learning Rate | 0.001 |
| Optimizer | AdamW |
| Weight Decay | 0.0001 |
| Loss Function | CrossEntropyLoss |
| Dropout | 0.35 |
| Random Seed | 42 |
| Checkpoint Selection | Highest Validation F1 |

The Custom CNN was trained using Python 3.13.2,
PyTorch 2.15.0, and Apple MPS acceleration.

### Train the Custom CNN

```bash
python -m src.train \
    --data data/CIFAKE \
    --model custom_cnn \
    --output results/custom_cnn \
    --epochs 10 \
    --batch-size 64 \
    --lr 0.001 \
    --seed 42 \
    --workers 0
```

### Train ResNet-18

The following command uses the currently supported
ResNet-18 training configuration. Its final experimental
settings will be documented alongside its results.

```bash
python -m src.train \
    --data data/CIFAKE \
    --model resnet18 \
    --output results/resnet18 \
    --epochs 10 \
    --batch-size 64 \
    --lr 0.001 \
    --seed 42 \
    --workers 0
```

ResNet-18 downloads pretrained weights on its first run.

Training saves the best model checkpoint as `best.pt`
and the training history as `history.json`.

## Evaluation

Each model is evaluated on the same 20,000 test images
under three conditions:

1. Clean images without additional modifications.
2. JPEG compression with quality set to 35.
3. Gaussian blur with a radius of 1.5 pixels.

Image modifications are applied at evaluation time
before model-specific resizing and normalization.

The evaluation metrics include accuracy, precision,
recall, F1 score, ROC-AUC, and confusion matrices.
FAKE is treated as the positive class.

### Evaluate the Custom CNN

```bash
python -m src.evaluate \
    --data data/CIFAKE \
    --checkpoint results/custom_cnn/best.pt \
    --output results/custom_cnn/evaluation \
    --batch-size 64 \
    --workers 0 \
    --jpeg-quality 35 \
    --blur-radius 1.5
```

### Evaluate ResNet-18

```bash
python -m src.evaluate \
    --data data/CIFAKE \
    --checkpoint results/resnet18/best.pt \
    --output results/resnet18/evaluation \
    --batch-size 64 \
    --workers 0 \
    --jpeg-quality 35 \
    --blur-radius 1.5
```

## Experimental Results

### Custom CNN

The highest validation F1 score was 0.9620,
achieved at epoch 10.

| Test Condition | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Clean | 96.125% | 0.9554 | 0.9677 | 0.9615 | 0.9936 |
| JPEG Compression | 89.955% | 0.9733 | 0.8216 | 0.8911 | 0.9802 |
| Gaussian Blur | 70.300% | 0.7421 | 0.6223 | 0.6769 | 0.7816 |

The Custom CNN achieved strong classification performance
on the original test images. JPEG compression reduced
recall, causing more AI-generated images to be classified
as real.

Gaussian blur produced the largest decline in performance.
This suggests that local textures and fine image details
may contribute to the model's classification decisions.

### Training Curves

![Training and Validation Loss](results/custom_cnn/figures/training_loss.png)

![Training and Validation F1](results/custom_cnn/figures/training_f1.png)

### Confusion Matrices

![Confusion Matrices](results/custom_cnn/figures/confusion_matrices.png)

### ROC Curves

![ROC Curves](results/custom_cnn/figures/roc_curves.png)

### Performance Comparison

![Performance Comparison](results/custom_cnn/figures/performance_comparison.png)

### Representative Predictions

![Representative Predictions](results/custom_cnn/figures/representative_predictions.png)

### Image Modification Examples

![Image Modification Examples](results/custom_cnn/figures/corruption_examples.png)

### ResNet-18 Results

Pending completion of the ResNet-18 experiments.

## Generate Visualizations

The visualization script uses the saved training history
and evaluation results to generate figures.

```bash
python -m src.visualize \
    --results results/custom_cnn \
    --model-name "Custom CNN"
```

For ResNet-18, after completing training and evaluation:

```bash
python -m src.visualize \
    --results results/resnet18 \
    --model-name "ResNet-18"
```

Figures are saved in the corresponding model's
`figures/` directory.

## Repository Structure

```text
cifake-image-detection/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   └── visualize.py
└── results/
    └── custom_cnn/
        ├── best.pt
        ├── history.json
        ├── evaluation/
        └── figures/
```

## Limitations

The models are evaluated using CIFAKE, which contains
low-resolution images from a limited set of sources.
Strong performance on this dataset does not establish
that the models can reliably detect images produced by
other generative models or images obtained from other
sources.

The image modification experiments use one JPEG quality
level and one Gaussian blur radius. Performance may
differ at other modification strengths.

The model-specific preprocessing configurations also
differ, so the comparison evaluates the complete model
configurations rather than isolating architecture alone.

## Individual Contributions

### Jesus Vaquero — Custom CNN

- Configured the local CIFAKE dataset and training environment.
- Tested and reviewed the Custom CNN architecture.
- Implemented model-specific image preprocessing.
- Added Apple MPS support for training and evaluation.
- Conducted preliminary and full Custom CNN training experiments.
- Evaluated the model on clean, JPEG-compressed, and blurred images.
- Generated evaluation metrics, learning curves, confusion
  matrices, ROC curves, and representative prediction examples.
- Documented the Custom CNN experimental settings and results.

### Emiliano Chavez — ResNet-18

Responsible for the ResNet-18 implementation, training,
evaluation, and corresponding experimental analysis.
Detailed contributions will be added upon completion.

## References

- [CIFAKE Dataset — Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)
- [PyTorch](https://pytorch.org/)
- [Torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
