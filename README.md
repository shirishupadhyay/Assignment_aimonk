# Aimonk Multilabel Classification Assignment

## Problem Statement
Multilabel image classification problem where each image can have multiple attributes among 4 possible attributes. Some labels contain NA values which indicate missing information.

## Approach

### Model
- Used ResNet18 pretrained on ImageNet.
- Final fully connected layer modified for 4 output attributes.
- Sigmoid activation used for multilabel classification.

### Handling Missing Labels (NA)
- Implemented a mask vector.
- Ignored NA labels in loss calculation using masked BCEWithLogitsLoss.

### Handling Class Imbalance
- Computed positive weights per attribute.
- Used weighted BCEWithLogitsLoss.

### Data Preprocessing
- Resize to 224x224
- Random horizontal flip
- Normalization

### Training Details
- Optimizer: Adam
- Learning rate: 1e-4
- Epochs: 10
- Batch size: 16

### Output
- Trained model file (.pth)
- Loss curve plot
- Inference script

## Possible Improvements
- Add validation split
- Tune thresholds per attribute
- Use Focal Loss for better imbalance handling
- Add stronger data augmentation
- Apply Grad-CAM for explainability
