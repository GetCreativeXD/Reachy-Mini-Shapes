# Step 01: Collect Shape Images

## Goal

Create an initial image collection without using the robot.

## Approach

Use a mixture of:

- Open-license images found online
- Programmatically generated shapes using Pillow or OpenCV
- Later, photographs taken with a normal webcam or phone

Generated images are strongly recommended for the first version because labels are automatically known and the backgrounds can be controlled.

## Tasks

1. Define the initial classes: circle, triangle, square, and rectangle.
2. Write a generator that creates labeled images with random size, position, rotation, color, lighting, and background.
3. Keep downloaded images only when their license permits reuse.
4. Record the source and license of downloaded images in a metadata file.
5. Store original images in `data/raw/` and never overwrite them during preprocessing.

## Target size

Begin with 300–500 images per class. Use more variation rather than many nearly identical images.

## Required result

Every image must have a reliable label, and the collection must include examples that are different from the images used for training.
