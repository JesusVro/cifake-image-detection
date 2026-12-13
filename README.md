# AI-Generated Image Detection

CECS 456 project: classify CIFAKE images as real photographs or AI-generated images, then measure how common image distortions affect the predictions.

## Project plan

Each teammate owns and trains a different model. Suggested comparison:

| Owner | Model | Training approach |
|---|---|---|
| Jesus Vaquero | Custom CNN | Train from scratch |
| Emiliano Chavez | ResNet-18 | Fine-tune ImageNet-pretrained weights |

Both models use the same fixed train/validation/test split and preprocessing. The test set is evaluated as-is and after JPEG compression, Gaussian blur, and Gaussian noise. The report should include F1, ROC-AUC, confusion matrices, representative correct and incorrect predictions, and limitations on images outside CIFAKE.

## Dataset layout

Download CIFAKE from its Kaggle page and arrange its labeled images like this. The original test directory stays separate from training and validation.

```text
data/CIFAKE/
  train/
    REAL/
    FAKE/
  test/
    REAL/
    FAKE/
```

If your downloaded archive uses different folder or class names, reorganize the labeled images into this structure. Keep any duplicate or near-duplicate images and augmented copies in the same split. Do not use test images to choose hyperparameters.

## Setup

Python 3.10 or newer is recommended. Create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Train

Run both models with the same seed and settings, changing only the model name. ResNet-18 downloads pretrained weights on its first run.

```bash
python -m src.train --data data/CIFAKE --model custom_cnn --output runs/custom_cnn
python -m src.train --data data/CIFAKE --model resnet18 --output runs/resnet18
```

The training images are split deterministically into train and validation subsets. The separate `test/` directory is held out until evaluation. The best checkpoint is selected by validation F1.

## Evaluate

```bash
python -m src.evaluate --data data/CIFAKE --checkpoint runs/custom_cnn/best.pt --output runs/custom_cnn/evaluation
python -m src.evaluate --data data/CIFAKE --checkpoint runs/resnet18/best.pt --output runs/resnet18/evaluation
```

Evaluation writes metrics, confusion matrices, and a CSV of representative correct and incorrect predictions for clean, JPEG-compressed, blurred, and noisy test images. Distortions are applied to test images only at evaluation time. Report the actual settings and results produced by your runs.

## Reproducibility and contributions

Record the Python/PyTorch versions, device, seed, image size, batch size, optimizer, learning rate, epochs, and any changes from the commands above. Each teammate should document their model implementation, experiments, and individual code contribution in the report. Cite the CIFAKE dataset, pretrained ResNet-18 weights, and any external code or sources used.

## Report sections

Use the assignment's required sections: Introduction; Dataset and Related Work; Methodology; Experimental Setup; Measurement; Results Analysis, Intuitions, and Comparison; Conclusion. Add the GitHub repository URL and explain dataset limits, including the risk that results on CIFAKE may not transfer to images from other generators or sources.
