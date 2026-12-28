"""The parts the application is made of, described only by what they must be able to do.

A Protocol is a list of methods. Any class that has them fits, without having to mention
the Protocol. That is why ShapePredictor from step 04 fits ShapeClassifier unchanged.
(ImageSource, the fifth part, is in shape_ai.sources.)
"""

from typing import Protocol

import numpy as np

from shape_ai.model.predictor import Prediction
from shape_ai.search.store import Match

from .result import ShapeResult


class ShapeClassifier(Protocol):
    """Decides which shape it is. Real one: model.predictor.ShapePredictor."""

    def predict(self, image: np.ndarray) -> Prediction: ...


class ExampleFinder(Protocol):
    """Finds stored pictures that look similar. Real one: finder.StoreExampleFinder."""

    def find(self, image: np.ndarray) -> list[Match]: ...


class ResponseBuilder(Protocol):
    """Chooses the sentence. Real one: responses.FixedResponses.

    It gets the prediction and not the similar examples, so they cannot slip into the
    answer.
    """

    def build(self, prediction: Prediction) -> str: ...


class RobotOutput(Protocol):
    """Gives the result to people. Real ones: outputs.ConsoleOutput and JsonOutput.

    Step 09 can add one that moves the robot. Spoken answers depend on the question, so they
    are made in shape_ai.speech.
    """

    def show(self, result: ShapeResult) -> None: ...
