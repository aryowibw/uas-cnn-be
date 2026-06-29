import tensorflow as tf

from app.config import settings


# Membaca daftar class dari file .env
CLASS_NAMES = [
    class_name.strip()
    for class_name in settings.CLASS_NAMES.split(",")
]


# Load model CNN satu kali saat aplikasi pertama kali dijalankan
model = tf.keras.models.load_model(settings.MODEL_PATH)