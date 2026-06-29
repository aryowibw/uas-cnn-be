from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Nama aplikasi FastAPI
    APP_NAME: str = "Fruit Rotten Detection API"

    # Versi aplikasi
    APP_VERSION: str = "1.0.0"

    # Lokasi file model hasil training
    MODEL_PATH: str = "models/fruit_model.keras"

    # Ukuran gambar sebelum masuk ke model CNN
    IMAGE_WIDTH: int = 224
    IMAGE_HEIGHT: int = 224

    # Mengatur apakah pixel gambar dinormalisasi ke rentang 0 sampai 1
    NORMALIZE_PIXEL: bool = True

    # Daftar class hasil prediksi
    CLASS_NAMES: str = "fresh,rotten"

    # Batas minimal confidence
    CONFIDENCE_THRESHOLD: float = 0.8

    # Format gambar yang diizinkan
    ALLOWED_IMAGE_TYPES: str = "image/jpeg,image/png,image/jpg"

    # Dummy_Model
    USE_DUMMY_MODEL: bool = False

    class Config:
        # Membaca konfigurasi dari file .env
        env_file = ".env"


settings = Settings()