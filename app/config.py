from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Nama aplikasi FastAPI
    APP_NAME: str = "Fruit Rotten Detection API"

    # Versi aplikasi
    APP_VERSION: str = "1.0.0"

    # Lokasi file model hasil training
    MODEL_PATH: str = "models/fruit_mtl_model.tflite"

    # Ukuran gambar sebelum masuk ke model CNN
    IMAGE_WIDTH: int = 160
    IMAGE_HEIGHT: int = 160

    # Mengatur apakah pixel gambar dinormalisasi ke rentang 0 sampai 1
    NORMALIZE_PIXEL: bool = False

    # Daftar class hasil prediksi lama
    CLASS_NAMES: str = "fresh,rotten"

    # Batas minimal confidence
    CONFIDENCE_THRESHOLD: float = 0.8

    # Format gambar yang diizinkan
    ALLOWED_IMAGE_TYPES: str = "image/jpeg,image/png,image/jpg"

    # Dummy_Model
    USE_DUMMY_MODEL: bool = False

    # ==========================
    # NEW CONFIG: MTL TFLITE
    # ==========================
    USE_MTL_MODEL: bool = True

    # Daftar kondisi hasil output pertama MTL
    CONDITION_NAMES: str = "fresh,rotten"

    # Daftar jenis buah hasil output kedua MTL
    FRUIT_NAMES: str = "apple,banana,grape,guava,jujube,mango,orange,pomegranate,strawberry"

    class Config:
        # Membaca konfigurasi dari file .env
        env_file = ".env"


settings = Settings()