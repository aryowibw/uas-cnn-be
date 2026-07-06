from app.config import settings
from app.services.dummy_predictor import DummyPredictor
from app.services.tflite_predictor import TFLitePredictor
from app.services.mtl_tflite_predictor import MTLTFLitePredictor


# Membaca daftar class dari file .env
CLASS_NAMES = [
    class_name.strip()
    for class_name in settings.CLASS_NAMES.split(",")
]


# ==========================
# NEW MTL LABELS
# ==========================
CONDITION_NAMES = [
    condition_name.strip()
    for condition_name in settings.CONDITION_NAMES.split(",")
]


FRUIT_NAMES = [
    fruit_name.strip()
    for fruit_name in settings.FRUIT_NAMES.split(",")
]


# Memilih predictor berdasarkan konfigurasi .env
if settings.USE_DUMMY_MODEL:
    predictor = DummyPredictor(CLASS_NAMES)
elif settings.USE_MTL_MODEL:
    predictor = MTLTFLitePredictor(settings.MODEL_PATH)
else:
    predictor = TFLitePredictor(settings.MODEL_PATH)


def predict_with_model(image_array):
    # Menjalankan prediksi melalui predictor aktif
    return predictor.predict(image_array)


def is_mtl_model():
    # Mengecek apakah model aktif adalah MTL
    return settings.USE_MTL_MODEL