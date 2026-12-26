# Step 09: Integrate Reachy Mini

## Goal

Replace the computer-only image source with Reachy Mini while preserving the trained model and application logic.

## Key design rule

Do not rewrite the classifier. Implement a new camera adapter that returns the same NumPy image format used by the file and webcam adapters.

## Tasks

1. Install and test the official Reachy Mini Python SDK.
2. Confirm the robot daemon and network or USB connection work.
3. Capture and display one camera frame.
4. Implement `ReachyMiniImageSource`.
5. Run the existing prediction application on robot frames.
6. Add a confidence threshold and a “not sure” response.
7. Add speech playback through the chosen audio system.
8. Add optional head or antenna reactions after vision is stable.
9. Test at low frame rates first to avoid unnecessary CPU usage.

The Reachy Mini SDK exposes camera frames through `mini.media.get_frame()` and supports local or network connections. Its media system also supports a mode that releases the camera for direct OpenCV access when needed.

## Required result

The same application must work with a file, webcam, and Reachy Mini camera by changing configuration rather than changing the model.

## Learning focus

Hardware abstraction, networked devices, real-time loops, latency, resource management, and robotics integration.
