# CNN for Image Classification (Fashion-MNIST)

**Name:** Rajan Yadav| **Roll No:** 300 | Viva College, BSc IT

A Convolutional Neural Network built from scratch with TensorFlow/Keras to classify
Fashion-MNIST images (10 clothing categories, 28x28 grayscale).

## Dataset
Fashion-MNIST (public, loaded via `keras.datasets`): 60,000 training and 10,000 test images.
10% of training data is used for validation.

## Model Architecture
| Layer | Details |
|---|---|
| Augmentation | RandomFlip (horizontal), RandomRotation (0.05), RandomZoom (0.1) |
| Conv Block 1 | Conv2D(32, 3x3) + BatchNorm + ReLU + MaxPool(2x2) |
| Conv Block 2 | Conv2D(64, 3x3) + BatchNorm + ReLU + MaxPool(2x2) |
| Conv Block 3 | Conv2D(128, 3x3) + BatchNorm + ReLU + MaxPool(2x2) |
| Head | Flatten, Dropout(0.4), Dense(128, ReLU), Dropout(0.3), Dense(10, Softmax) |

## Requirements covered
- At least 3 convolutional layers, each followed by activation and pooling: yes
- Fully connected output layer: yes
- Data augmentation (rotation, flipping, zooming): yes
- Training for at least 10 epochs with early stopping on validation loss: yes (early stopping starts monitoring after epoch 10, patience 4, best weights restored)
- Regularization: Dropout and Batch Normalization
- Classification report (precision, recall, F1) and confusion matrix: yes

## How to run
```
pip install -r requirements.txt
python cnn_image_classification.py
```

## Outputs
- `training_curves.png` - loss and accuracy per epoch
- `confusion_matrix.png` - confusion matrix on the test set
- `cnn_fashion_mnist.keras` - saved trained model
- Classification report is printed in the console.

## Results
Test accuracy: **XX.XX%** (fill after running)
