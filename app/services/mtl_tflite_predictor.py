import numpy as np

try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    import tensorflow.lite as tflite


class MTLTFLitePredictor:
    def __init__(self, model_path: str):
        self.interpreter = tflite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

    def predict(self, image_array):
        input_index = self.input_details[0]["index"]
        input_dtype = self.input_details[0]["dtype"]

        if input_dtype == np.float32:
            image_array = image_array.astype(np.float32)
        else:
            image_array = image_array.astype(input_dtype)

        self.interpreter.set_tensor(input_index, image_array)
        self.interpreter.invoke()

        outputs = []

        for output_detail in self.output_details:
            output_data = self.interpreter.get_tensor(output_detail["index"])
            outputs.append(output_data)

        condition_output = None
        fruit_output = None

        for output in outputs:
            output_count = output.shape[-1]

            if output_count == 2:
                condition_output = output

            if output_count == 9:
                fruit_output = output

        if condition_output is None or fruit_output is None:
            raise ValueError(
                "MTL model output tidak sesuai. Model harus punya output condition=2 dan fruit=9."
            )

        return {
            "condition_output": condition_output,
            "fruit_output": fruit_output
        }