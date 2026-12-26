# Step 07: Build the Unified Application

## Goal

Combine image loading, prediction, embedding, vector search, and response generation into one testable application.

## Design

Create separate interfaces for:

- `ImageSource`: file, webcam, and eventually Reachy Mini camera
- `ShapeClassifier`: PyTorch prediction
- `EmbeddingStore`: vector database operations
- `ResponseBuilder`: structured answer text
- `RobotOutput`: console, text-to-speech, and eventually robot movement

The classifier should not know whether an image came from a file or the robot.

## Required result

The application should accept an image path and return a structured result such as:

```json
{
  "shape": "triangle",
  "confidence": 0.94,
  "similar_examples": [],
  "message": "I see a triangle."
}
```

## Learning focus

Modular design, interfaces, configuration, error handling, and testing components independently.
