# Brief for Claude

We are building a computer-vision and conversational robotics project for a Reachy Mini robot. The robot is not running yet, so the entire system must first work on a normal computer using generated or legally reusable online shape images. Later, we will replace the image-source module with Reachy Mini camera frames without rewriting the AI pipeline.

The user wants to learn machine learning and generative AI, so explain the code and keep the implementation understandable. The user specifically wants to train and use a custom PyTorch model rather than immediately relying on a pretrained classifier.

The first classes are circle, triangle, square, and rectangle. Build the project in stages: dataset creation, preprocessing, an OpenCV baseline, a custom CNN trained in PyTorch, evaluation, embeddings, FAISS or Chroma vector search, a modular prediction application, speech, and finally Reachy Mini integration.

Important architecture rule: the PyTorch model performs classification. The vector database stores embeddings and retrieves visually similar examples or explanations. It should not blindly replace the classifier. Use clean Python modules, type hints where useful, comments that explain learning concepts, reproducible seeds, checkpoints, metrics, and tests.

Use a source abstraction so the model can receive images from a file, webcam, or robot camera through the same interface. Use deterministic responses before introducing an LLM or LangChain. If LangChain is added later, it should call restricted tools such as vision inference, vector search, speech, and safe robot actions; it must not generate unrestricted motor commands.

When writing code, implement one project step at a time, explain what each file does, provide exact commands to run it, and verify the result before moving forward. Do not assume Reachy Mini hardware is available during the first stages.
