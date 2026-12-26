"""Settings, and the one place where the real parts are chosen and joined."""

from dataclasses import dataclass
import logging
from pathlib import Path

from shape_ai.model.predictor import DEFAULT_THRESHOLD, ShapePredictor
from shape_ai.search.embeddings import model_fingerprint
from shape_ai.search.store import EmbeddingStore

from .finder import StoreExampleFinder
from .pipeline import ShapeApp
from .responses import FixedResponses

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AppConfig:
    checkpoint: Path
    vector_store: Path
    threshold: float = DEFAULT_THRESHOLD  # below this confidence: "I'm not sure."
    example_count: int = 5  # 0 switches the similar examples off

    def __post_init__(self) -> None:
        # Checked here, so a typing mistake is reported before the slow loading starts.
        if not 0 <= self.threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        if self.example_count < 0:
            raise ValueError("the number of examples cannot be negative")


def build_app(config: AppConfig) -> ShapeApp:
    """Load the model and the vector store once, ready for many pictures.

    Without a model there is no answer, so that error is raised. The examples are only an
    extra, so without a usable store the app gives a warning and works without them.
    """
    predictor = ShapePredictor(config.checkpoint, config.threshold)
    finder = None
    if config.example_count > 0:
        try:
            store = EmbeddingStore.load(
                config.vector_store, model_fingerprint(predictor.model)
            )
            finder = StoreExampleFinder(predictor.model, store, config.example_count)
        except (FileNotFoundError, ValueError) as error:
            logger.warning("Continuing without similar examples: %s", error)
    return ShapeApp(predictor, FixedResponses(), finder)
