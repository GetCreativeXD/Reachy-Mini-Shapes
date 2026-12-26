# Step 08: Add Speech

## Goal

Allow the user to ask about the current image and hear the answer.

## Development order

1. Start with typed commands.
2. Add text-to-speech for fixed, deterministic responses.
3. Add speech-to-text using Whisper or faster-whisper.
4. Parse a small set of commands.
5. Only later add an LLM or LangChain for flexible language.

## Initial commands

- What shape do you see?
- Describe the object.
- Find a triangle.
- Search for similar examples.

## Safety and reliability

Use explicit Python functions for robot actions. Do not allow a language model to generate unrestricted motor commands. A future tool layer can expose limited functions such as `describe_current_image()` and `move_head(direction)`.

## Required result

The computer-only application should listen for a question, run vision inference, and speak a deterministic answer.
