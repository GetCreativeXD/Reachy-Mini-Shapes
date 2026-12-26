# Step 03: Build an OpenCV Baseline

## Goal

Create a non-neural shape detector so there is a clear baseline for comparison with the PyTorch model.

## Pipeline

1. Read an image.
2. Convert it to grayscale.
3. Blur it to reduce noise.
4. Threshold or detect edges.
5. Find contours.
6. Approximate contours as polygons.
7. Count corners and measure circularity.
8. Draw the predicted label and contour on the output image.

## Required result

The detector should recognize simple shapes on clean backgrounds and report where the shape was found. Document the cases where it fails, such as shadows, overlapping objects, and complex backgrounds.

## Learning focus

Pixels, edges, contours, segmentation, bounding boxes, and why traditional computer vision is sensitive to lighting and background.
