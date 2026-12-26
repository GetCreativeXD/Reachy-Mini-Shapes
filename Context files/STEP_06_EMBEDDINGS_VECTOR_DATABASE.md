# Step 06: Embeddings and Vector Database

## Goal

Store visual representations of examples and retrieve similar images.

## Embedding method

Use the activations from the layer immediately before the classifier's final layer as the first embedding. Normalize vectors before similarity search.

Later, compare this with a Hugging Face vision model such as CLIP or ViT. The custom PyTorch embedding should remain part of the learning process.

## Tasks

1. Add an `embedding()` method to the model.
2. Generate one embedding for every indexed image.
3. Store embeddings, labels, image paths, and metadata.
4. Build a local FAISS index or Chroma collection.
5. Given a new image, retrieve the top five nearest examples.
6. Display the retrieved images and similarity scores.
7. Compare classifier predictions with nearest-neighbor results.

## Required result

The system should answer both:

- “What class does the classifier predict?”
- “Which stored examples look most similar?”

The vector database must provide evidence and examples, not override a high-confidence classifier without a documented rule.

## Learning focus

Embeddings, cosine similarity, nearest-neighbor search, metadata, indexing, and retrieval.
