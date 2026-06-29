from app.config import settings
from app.services.dummy_predictor import DummyPredictor
from app.services.tflite_predictor import TFLitePredictor


# Membaca daftar class dari file .env
CLASS_NAMES = [
    class_name.strip()
    for class_name in settings.CLASS_NAMES.split(",")
]


# Memilih predictor berdasarkan konfigurasi .env
if settings.USE_DUMMY_MODEL:
    predictor = DummyPredictor(CLASS_NAMES)
else:
    predictor = TFLitePredictor(settings.MODEL_PATH)


def predict_with_model(image_array):
    # Menjalankan prediksi melalui predictor aktif
    return predictor.predict(image_array)