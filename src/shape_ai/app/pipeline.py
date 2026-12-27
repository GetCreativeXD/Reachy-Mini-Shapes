"""The application itself: it passes a picture from one part to the next.

It knows the parts only by their interfaces, so a test can hand it simple fakes, and
the robot camera or speech can be added later without changing this file.
"""

from collections.abc import Sequence
import logging

import numpy as np

from shape_ai.sources import ImageSource, UnreadableImageError

from .interfaces import ExampleFinder, ResponseBuilder, RobotOutput, ShapeClassifier
from .result import ShapeResult

logger = logging.getLogger(__name__)


class ShapeApp:
    def __init__(
        self,
        classifier: ShapeClassifier,
        responses: ResponseBuilder,
        finder: ExampleFinder | None = None,  # None: answer without similar examples
    ) -> None:
        self.classifier = classifier
        self.responses = responses
        self.finder = finder

    def recognize(self, image: np.ndarray, picture: str = "picture") -> ShapeResult:
        """Answer for one RGB image. `picture` is only a name to show with the answer."""
        prediction = self.classifier.predict(image)
        # The answer is complete before the search starts, so the similar examples
        # cannot change the shape, the confidence or the sentence.
        message = self.responses.build(prediction)
        # If the answer came from a closer look, search with that part of the picture.
        seen = image if prediction.view is None else prediction.view
        matches = self.finder.find(seen) if self.finder else []
        return ShapeResult(
            picture=picture,
            shape=prediction.label,
            best_guess=prediction.best_guess,
            confidence=prediction.confidence,
            similar_examples=tuple(matches),
            message=message,
        )

    def run(
        self,
        source: ImageSource,
        outputs: Sequence[RobotOutput],
        limit: int | None = None,
    ) -> int:
        """Answer for each picture from the source. Returns how many were unreadable.

        limit  stop after this many pictures. A camera never runs out, so give one there.

        A damaged picture is reported and skipped. Other source errors, such as an
        unplugged camera, stop the run, because trying again would not help.
        """
        seen = unreadable = 0
        while limit is None or seen < limit:
            seen += 1
            try:
                image = source.read()
            except UnreadableImageError as error:
                logger.warning("%s", error)
                unreadable += 1
                continue
            if image is None:  # the source has no more pictures
                break
            result = self.recognize(image, source.name)
            for output in outputs:
                output.show(result)
        return unreadable
