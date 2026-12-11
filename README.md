# Pneumonia Detection from Chest X-Rays

Binary image classification (NORMAL vs PNEUMONIA) with a small convolutional network built from scratch in Keras: three convolution blocks, max pooling, dropout, softmax output.

## Dataset

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) on Kaggle.

5,856 images: 5,216 for training (1,341 normal, 3,875 pneumonia), 16 for validation, 624 for testing (234 normal, 390 pneumonia).

## Results

On the 624 test images: **75.8% accuracy**.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| NORMAL | 0.87 | 0.41 | 0.56 | 234 |
| PNEUMONIA | 0.73 | 0.96 | 0.83 | 390 |

The model catches 96% of the pneumonia cases but misses 59% of the healthy patients and calls them pneumonia. It was trained from scratch, without pretrained weights and without augmentation, and the validation set holds only 16 images, so the validation curve is not a reliable signal.

## How to run

Open `pneumonia-project1.ipynb` in a Kaggle notebook with the `chest-xray-pneumonia` dataset attached, then Run All. The data paths in the notebook are Kaggle paths. About 25 minutes on GPU.

## What I would do next

- Merge the 16 validation images into the training set and hold out 15% of the training data as validation.
- Add `rescale=1./255` and augmentation (rotation, zoom, horizontal flip) to the training generator.
- Use transfer learning (MobileNetV2 or VGG16) instead of training a network from scratch.
- Save the trained model and add a load-and-predict snippet, so the repo ships a usable artifact.
