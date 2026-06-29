import os

from tflite_runtime.interpreter import Interpreter


class TFLitePredictor:
    def __init__(self, model_path):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found: {model_path}"
            )

        self.interpreter = Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

    def predict(self, image_array):
        input_dtype = self.input_details[0]["dtype"]

        image_array = image_array.astype(input_dtype)

        self.interpreter.set_tensor(
            self.input_details[0]["index"],
            image_array
        )

        self.interpreter.invoke()

        prediction = self.interpreter.get_tensor(
            self.output_details[0]["index"]
        )

        return prediction