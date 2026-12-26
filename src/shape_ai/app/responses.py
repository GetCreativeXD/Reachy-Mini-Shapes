"""Fixed sentences: the same prediction always gives the same reply."""

from shape_ai.model.predictor import Prediction


class FixedResponses:
    def build(self, prediction: Prediction) -> str:
        # label is None when "unknown" won, or when the confidence is below the threshold.
        if prediction.label is None:
            return "I'm not sure."
        return f"I see a {prediction.label}."
