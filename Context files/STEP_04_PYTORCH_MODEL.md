# Step 04: Train a Custom PyTorch Shape Classifier

## Goal

Train a small convolutional neural network from scratch using the project dataset.

## Model plan

Use a simple CNN with convolution, ReLU, pooling, dropout, and fully connected layers. The final layer must have one output per shape class.

Do not begin with a pretrained model. The purpose of this stage is to understand the complete training loop.

## Tasks

1. Define the model in a separate file.
2. Select CPU or GPU automatically.
3. Define cross-entropy loss and an optimizer such as Adam.
4. Write explicit training and validation loops.
5. Save the best checkpoint based on validation loss or accuracy.
6. Save the class-name mapping with the checkpoint.
7. Plot training and validation loss and accuracy.

## Required result

Given one image, the model should return class probabilities, the predicted class, and confidence.

## Learning focus

Tensors, forward passes, backpropagation, loss, optimizers, epochs, checkpoints, and overfitting.
