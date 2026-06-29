import numpy as np


class DummyPredictor:
    def __init__(self, class_names):
        self.class_names = class_names

    def predict(self, image_array):
        prediction = np.zeros(
            (1, len(self.class_names)),
            dtype=np.float32
        )

        prediction[0][0] = 0.85

        return prediction