# AI-Generated Image Detection

CECS 456 - Machine Learning Semester Project

Jesus Vaquero and Emiliano Chavez

## Introduction

With the increasing use of AI-generated images, it has become more difficult to distinguish between real photographs and images created by generative models. The goal of our project is to train two convolutional neural networks that can classify an image as either real or AI-generated.

We also wanted to see how well these models would perform if the original images were modified. For this part of the project, we chose JPEG compression and Gaussian blur. Both modifications can change or remove some of the details in an image that the models may rely on when making a prediction.

| Team Member | Model |
|---|---|
| Jesus Vaquero | Custom CNN trained from scratch |
| Emiliano Chavez | ResNet-18 using transfer learning |

## Dataset

For our project, we are using the [CIFAKE: Real and AI-Generated Synthetic Images](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) dataset from Kaggle.

The dataset contains 120,000 RGB images of size 32 x 32. Half of the images are real photographs and the other half are AI-generated images. The dataset already comes with a training set of 100,000 images and a test set of 20,000 images.

We took 15% of the original training set to create our validation set. We used a random seed of 42 so that both models would be trained and validated using the same images. The original test set was kept separate and was not used to train the models or select the best weights.

| Dataset | Number of Images |
|---|---:|
| Training | 85,000 |
| Validation | 15,000 |
| Testing | 20,000 |
| Total | 120,000 |

After downloading the dataset from Kaggle, place the training and testing folders inside `data/CIFAKE/` as shown below.

```text
data/CIFAKE/
├── train/
│   ├── REAL/
│   └── FAKE/
└── test/
    ├── REAL/
    └── FAKE/
```

The dataset itself is not included in the repository.

## Models

### Custom CNN

For the first model, we use a CNN with four convolutional layers. The number of filters starts at 32 and increases to 64, 128, and 256 as the image passes through the network.

We use a kernel size of 3 x 3 with a stride of 1 and padding of 1 in each convolutional layer. This allows us to keep the spatial dimensions of the feature maps the same after convolution. Batch normalization and ReLU are applied after each convolution, and the first three convolutional layers are followed by max pooling to reduce the size of the feature maps.

| Layer | Output Size (C x H x W) |
|---|---|
| Input | 3 x 32 x 32 |
| Convolution 1 + Max Pooling | 32 x 16 x 16 |
| Convolution 2 + Max Pooling | 64 x 8 x 8 |
| Convolution 3 + Max Pooling | 128 x 4 x 4 |
| Convolution 4 | 256 x 4 x 4 |
| Adaptive Average Pooling | 256 x 1 x 1 |
| Flatten and Dropout | 256 |
| Fully Connected Layer | 2 |

After the last convolutional layer, we use adaptive average pooling to obtain one value from each of the 256 feature maps. Before passing these values into the fully connected layer, we apply dropout with a probability of 0.35 to help reduce overfitting. The final layer produces two outputs corresponding to the FAKE and REAL classes.

The model has a total of 389,890 trainable parameters. Unlike ResNet-18, the Custom CNN does not use any pretrained weights.

### ResNet-18

For the second model, we use ResNet-18 with weights that were pretrained on ImageNet. Instead of starting with randomly initialized weights, this model starts with features that were learned from a previous image classification task.

The last fully connected layer of ResNet-18 is replaced with a layer containing two outputs for our classification problem. For the final experiment, all layers were kept trainable so the pretrained features could be adjusted to the CIFAKE dataset.

After replacing the final layer, ResNet-18 has 11,177,538 trainable parameters compared to the 389,890 parameters in our Custom CNN.

## Data Preprocessing

The original preprocessing configuration resized all images to 128 x 128. For the Custom CNN, we decided to keep the original size of 32 x 32. Increasing the size of the images does not give us any additional information from the original images and requires more computation during training.

We use random horizontal flipping on the training images to provide some variation without changing their labels. Random rotation was removed from the Custom CNN preprocessing because rotating an image can introduce interpolation and border artifacts. Since our task involves identifying differences between real and AI-generated images, we wanted to avoid introducing these additional changes.

Both models use ImageNet normalization. The current preprocessing settings for each model are shown below.

| Preprocessing | Custom CNN | ResNet-18 |
|---|---|---|
| Image Size | 32 x 32 | 128 x 128 |
| Random Horizontal Flip | Yes | Yes |
| Random Rotation | No | Yes |
| Normalization | ImageNet | ImageNet |
| Random Seed | 42 | 42 |

Random augmentation is only applied to the training set. The validation and test sets do not use random flipping or rotation.

## Installation

Clone the repository and enter the project directory.

```bash
git clone https://github.com/JesusVro/cifake-image-detection.git
cd cifake-image-detection
```

Create a Python virtual environment and install the required libraries.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For Windows, use the following command to activate the environment instead.

```text
.venv\Scripts\activate
```

The project supports CUDA for NVIDIA GPUs and MPS for Apple GPUs. If neither is available, the code will run on the CPU.

## Training

### Custom CNN

Before training the model on the entire dataset, we ran a smaller experiment using 5,000 training images and 1,000 validation images for 3 epochs. The model reached a validation F1 score of 0.8784. Based on this result, we decided to keep the architecture and use the full training and validation sets for the next experiment.

The Custom CNN was trained on a Mac using Apple MPS, Python 3.13.2, and PyTorch 2.15.0.

| Training Settings | Value |
|---|---|
| Epochs | 10 |
| Batch Size | 64 |
| Learning Rate | 0.001 |
| Optimizer | AdamW |
| Weight Decay | 0.0001 |
| Loss Function | CrossEntropyLoss |
| Dropout | 0.35 |
| Random Seed | 42 |

To train the Custom CNN, run the following command from the project directory.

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

### ResNet-18

An initial ResNet-18 experiment was conducted using a Jupyter notebook with a 90/10 training and validation split. Only the last residual block and the fully connected layer were trained during this experiment.

The [ResNet-18 notebook](notebooks/CIFAKE_ResNet18_FineTuning.ipynb) contains this earlier experiment.

For the final experiment, ResNet-18 was trained using the same training and validation split as the Custom CNN. Both models were trained for 10 epochs with a batch size of 64, a learning rate of 0.001, and the AdamW optimizer. All layers of ResNet-18 were fine-tuned during this run.

The following command was used for the final training configuration. The pretrained weights are downloaded automatically when running the model for the first time.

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

During training, we save the weights from the epoch with the highest validation F1 score in `best.pt`. The training and validation loss and F1 scores from each epoch are stored in `history.json`.

## Evaluation

To evaluate the models, we use the original test set of 20,000 images. We first evaluate the images without any additional modifications to see how well each model performs under normal conditions.

We then apply JPEG compression with a quality of 35 to the same test images. For the third experiment, we apply Gaussian blur with a radius of 1.5 to the original test images. The modifications are applied before resizing and normalization. Neither modification is used during training.

We measure accuracy, precision, recall, F1 score, and ROC-AUC, along with a confusion matrix for each experiment. For precision, recall, F1, and ROC-AUC, the FAKE class is considered the positive class.

### Custom CNN Evaluation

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

### ResNet-18 Evaluation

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

The evaluation script saves the measurements for each experiment in JSON files. It also saves the actual label, predicted label, and predicted probability for each test image in a CSV file.

## Results and Analysis

### Custom CNN

#### Training Results

After training the Custom CNN for 10 epochs, the training loss decreased from 0.2324 to 0.0983. There were a few epochs where the validation loss increased, particularly during epochs 3 and 6. However, it continued to decrease overall and reached its lowest value of 0.0999 at epoch 10.

![Training and Validation Loss](results/custom_cnn/figures/training_loss.png)

The training F1 score at the last epoch was 0.9623, while the validation F1 score was 0.9620. Since both scores were close to each other and the validation loss was still decreasing overall, we did not observe strong signs of overfitting by the end of training.

![Training and Validation F1](results/custom_cnn/figures/training_f1.png)

We selected the weights from epoch 10 because it had the highest validation F1 score.

#### Test Results

| Test Images | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Clean | 96.125% | 0.9554 | 0.9677 | 0.9615 | 0.9936 |
| JPEG Compression | 89.955% | 0.9733 | 0.8216 | 0.8911 | 0.9802 |
| Gaussian Blur | 70.300% | 0.7421 | 0.6223 | 0.6769 | 0.7816 |

The model performed well on the original test images with an accuracy of 96.125%. The test F1 score was also very close to the validation F1 score obtained during training.

The performance started to decrease when JPEG compression was applied to the images. One interesting result was that precision increased while recall decreased. Looking at the confusion matrices, we can see that the number of AI-generated images classified as real increased from 323 to 1,784 after compression.

![Confusion Matrices](results/custom_cnn/figures/confusion_matrices.png)

Gaussian blur had a much larger effect on the model than JPEG compression. The accuracy decreased to 70.30%, and 3,777 of the AI-generated images were classified as real. One possible reason for this is that the model uses textures and smaller details in an image to distinguish between the two classes. Applying blur removes some of these details, which may make it more difficult for the model to classify an image correctly.

![ROC Curves](results/custom_cnn/figures/roc_curves.png)

The ROC-AUC for the compressed images remained relatively high at 0.9802 despite the decrease in F1 score. For blurred images, both measurements decreased considerably.

![Performance Comparison](results/custom_cnn/figures/performance_comparison.png)

#### Prediction Examples

Below are some examples of images that the Custom CNN classified correctly and incorrectly. The predicted probability of an image belonging to the FAKE class is displayed above each image.

![Representative Predictions](results/custom_cnn/figures/representative_predictions.png)

We also included examples of the same images before and after applying JPEG compression and Gaussian blur. This allows us to see how the predictions change when the original image is modified.

![Image Modification Examples](results/custom_cnn/figures/corruption_examples.png)

### ResNet-18

#### Training Results

During the 10 epochs of training, the training loss decreased from 0.1815 to 0.0541. The validation loss fluctuated during some of the later epochs but remained much lower than it was at the beginning of training.

![ResNet-18 Training and Validation Loss](results/resnet18/figures/training_loss.png)

The highest validation F1 score was 0.9752 at epoch 10. The weights from this epoch were saved and used for the final evaluation.

![ResNet-18 Training and Validation F1](results/resnet18/figures/training_f1.png)

#### Test Results

| Test Images | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Clean | 97.480% | 0.9805 | 0.9689 | 0.9747 | 0.9973 |
| JPEG Compression | 88.720% | 0.9899 | 0.7824 | 0.8740 | 0.9853 |
| Gaussian Blur | 67.110% | 0.7232 | 0.5544 | 0.6276 | 0.7488 |

ResNet-18 achieved an accuracy of 97.48% on the original test images. After applying JPEG compression, the accuracy dropped to 88.72%. A large portion of its mistakes came from AI-generated images being classified as real.

Gaussian blur had an even larger effect on the model. Out of the 10,000 AI-generated test images, 4,456 were incorrectly classified as real after applying blur.

![ResNet-18 Confusion Matrices](results/resnet18/figures/confusion_matrices.png)

The ROC-AUC remained high for JPEG-compressed images but decreased to 0.7488 for blurred images. This shows that blur affected the model's ability to distinguish between the two classes more than JPEG compression did.

![ResNet-18 ROC Curves](results/resnet18/figures/roc_curves.png)

![ResNet-18 Performance Comparison](results/resnet18/figures/performance_comparison.png)

#### Prediction Examples

The following figures show examples of correct and incorrect predictions along with the changes in predictions after applying JPEG compression and Gaussian blur.

![ResNet-18 Representative Predictions](results/resnet18/figures/representative_predictions.png)

![ResNet-18 Image Modification Examples](results/resnet18/figures/corruption_examples.png)

### Model Comparison

| Test Images | Model | Accuracy | F1 Score | ROC-AUC |
|---|---|---:|---:|---:|
| Clean | Custom CNN | 96.125% | 0.9615 | 0.9936 |
| Clean | ResNet-18 | 97.480% | 0.9747 | 0.9973 |
| JPEG Compression | Custom CNN | 89.955% | 0.8911 | 0.9802 |
| JPEG Compression | ResNet-18 | 88.720% | 0.8740 | 0.9853 |
| Gaussian Blur | Custom CNN | 70.300% | 0.6769 | 0.7816 |
| Gaussian Blur | ResNet-18 | 67.110% | 0.6276 | 0.7488 |

ResNet-18 performed better than the Custom CNN on the original test images. This was expected since ResNet-18 started with weights that were already trained on ImageNet instead of learning all its features from scratch.

What we found interesting was that the Custom CNN had higher accuracy and F1 scores after both image modifications. ResNet-18 still had a slightly higher ROC-AUC for JPEG-compressed images, but the Custom CNN performed better across all three of these measurements when Gaussian blur was applied.

Both models struggled the most with blurred images. One possible reason is that blurring removes some of the textures and smaller details that the models use to distinguish real images from AI-generated ones.

| Model | Trainable Parameters | Saved Checkpoint Size |
|---|---:|---:|
| Custom CNN | 389,890 | 1.5 MiB |
| ResNet-18 | 11,177,538 | 42.7 MiB |

Another difference between the models is their size. The Custom CNN has about 96.5% fewer parameters than ResNet-18. Despite this difference, it was able to achieve similar performance on clean images and retain more of its accuracy and F1 score after the images were modified.

The two models use different image resolutions and training augmentations, so we cannot conclude that the differences in performance are entirely due to their architectures.

## Generating the Figures

The figures shown above were generated using the training history and evaluation results. To generate the Custom CNN figures, run:

```bash
python -m src.visualize \
    --results results/custom_cnn \
    --model-name "Custom CNN"
```

For ResNet-18, run:

```bash
python -m src.visualize \
    --results results/resnet18 \
    --model-name "ResNet-18"
```

The figures are saved in the corresponding model's `figures/` directory. The script also saves the selected prediction examples so that the same examples can be reproduced.

## Repository Structure

```text
cifake-image-detection/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── CIFAKE_ResNet18_FineTuning.ipynb
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   └── visualize.py
└── results/
    ├── custom_cnn/
    │   ├── best.pt
    │   ├── history.json
    │   ├── evaluation/
    │   └── figures/
    └── resnet18/
        ├── best.pt
        ├── history.json
        ├── evaluation/
        └── figures/
```

The final trained weights for both models are included in the repository. This allows both models to be evaluated without having to repeat the training process.

## Limitations

Although the Custom CNN performed well on the original CIFAKE images, this does not necessarily mean that it will perform as well on images outside the dataset. The model was trained using images of size 32 x 32 from a limited set of sources. Images created by other generative models may contain different patterns from the ones the CNN learned during training.

Another limitation is that we only tested one JPEG quality and one Gaussian blur radius. It would be interesting to see how gradually increasing the amount of compression or blur affects the performance of the models.

The two models also use different input resolutions and training augmentations. Therefore, differences in their performance cannot be attributed entirely to their architectures.

## Individual Contributions

**Jesus Vaquero:** Worked on the Custom CNN portion of the project. This included testing the network from the initial implementation, modifying the preprocessing to use the original image resolution, and adding support for Apple MPS. Conducted the preliminary training experiment and trained the model using the full dataset. Also worked on evaluating the model under the three test conditions, generating the figures, and analyzing the results.

**Emiliano Chavez:** Worked on the ResNet-18 portion of the project. This included experimenting with transfer learning in a Jupyter notebook and fine-tuning the final ResNet-18 model using the shared training code. Also worked on evaluating the model under the three test conditions, generating the ResNet-18 figures, and comparing its results with the Custom CNN.

## References

- [CIFAKE: Real and AI-Generated Synthetic Images - Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)
- [PyTorch Documentation](https://pytorch.org/)
- [Torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
