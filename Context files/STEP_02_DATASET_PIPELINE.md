# Step 02: Build the Dataset Pipeline

## Goal

Convert raw images into reproducible training, validation, and test datasets.

## Tasks

1. Load images with Pillow or torchvision.
2. Convert them to a consistent color format.
3. Resize them to a fixed size such as 128x128.
4. Normalize pixel values.
5. Split by image identity into train, validation, and test sets.
6. Prevent augmented copies of one image from appearing in multiple splits.
7. Add training-only augmentations such as rotation, brightness variation, crop, and translation.
8. Display a grid of examples with labels to verify the pipeline.

## Suggested split

- 70% training
- 15% validation
- 15% test

## Required result

Create a PyTorch `Dataset` and `DataLoader`, then inspect a batch and confirm its tensor shape, labels, and value range.

## Learning focus

Data leakage, normalization, augmentation, batching, and reproducibility through random seeds.
