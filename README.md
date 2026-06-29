# Backend - Fruit Rotten Detection API

Backend ini menggunakan FastAPI untuk menerima gambar buah dan mengirimkan hasil prediksi menggunakan model CNN yang telah dikonversi ke TensorFlow Lite (TFLite). Selama proses pengembangan, backend dapat dijalankan menggunakan Dummy Model sehingga tidak memerlukan model asli.

---

# Teknologi

* Python 3.11
* FastAPI
* TensorFlow Lite Runtime
* NumPy
* Pillow
* Docker
* Docker Compose

---

# Struktur Folder

```text
backend/
│
├── app/
│   ├── services/
│   │   ├── __init__.py
│   │   ├── dummy_predictor.py
│   │   └── tflite_predictor.py
│   │
│   ├── __init__.py
│   ├── config.py
│   ├── image_utils.py
│   ├── main.py
│   └── model_loader.py
│
├── models/
│   └── fruit_model.tflite
│
├── .env
├── .dockerignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

# Konfigurasi `.env`

```env
APP_NAME=Fruit Rotten Detection API
APP_VERSION=1.0.0

MODEL_PATH=models/fruit_model.tflite

IMAGE_WIDTH=224
IMAGE_HEIGHT=224
NORMALIZE_PIXEL=true

CLASS_NAMES=fresh,rotten
CONFIDENCE_THRESHOLD=0.8

ALLOWED_IMAGE_TYPES=image/jpeg,image/png,image/jpg

USE_DUMMY_MODEL=true
```

---

# Menjalankan Backend

Masuk ke folder backend.

```bash
cd backend
```

Build Docker Image.

```bash
docker compose build
```

Menjalankan container.

```bash
docker compose up -d
```

Melihat log backend.

```bash
docker compose logs -f
```

Menghentikan backend.

```bash
docker compose down
```

---

# Dokumentasi API

Swagger UI

```text
http://localhost:2026/docs
```

Root API

```text
http://localhost:2026/
```

Health Check

```text
http://localhost:2026/health
```

---

# Endpoint

## GET /

Digunakan untuk memastikan backend berhasil dijalankan.

Contoh response

```json
{
    "message": "Fruit Rotten Detection API is running",
    "version": "1.0.0"
}
```

---

## GET /health

Digunakan untuk mengecek status backend.

Contoh response

```json
{
    "status": "ok"
}
```

---

## POST /predict

Digunakan untuk melakukan prediksi gambar buah.

Request

* Multipart Form Data
* Key: `file`

Format gambar yang didukung

* JPG
* JPEG
* PNG

Contoh response

```json
{
    "label": "fresh",
    "confidence": 0.85,
    "is_confident": true
}
```

---

# Dummy Model

Backend dapat dijalankan tanpa model CNN.

Pada file `.env`

```env
USE_DUMMY_MODEL=true
```

Backend akan menggunakan:

```text
DummyPredictor
```

Prediksi yang dihasilkan hanya untuk keperluan pengembangan frontend dan pengujian API.

---

# Menggunakan Model CNN Asli

## 1. Training Model

Lakukan proses training menggunakan TensorFlow/Keras.

Contoh hasil training

```text
fruit_model.keras
```

---

## 2. Konversi ke TensorFlow Lite

Contoh kode pada Google Colab.

```python
import tensorflow as tf

model = tf.keras.models.load_model("fruit_model.keras")

converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open("fruit_model.tflite", "wb") as f:
    f.write(tflite_model)
```

---

## 3. Salin Model

Letakkan file hasil konversi pada folder berikut.

```text
backend/models/
```

Hasil akhirnya.

```text
backend/
└── models/
    └── fruit_model.tflite
```

---

## 4. Ubah Konfigurasi

Pada file `.env`

```env
USE_DUMMY_MODEL=false
MODEL_PATH=models/fruit_model.tflite
```

---

## 5. Rebuild Docker

```bash
docker compose down
docker compose build --no-cache
docker compose up -d
```

Backend sekarang akan menggunakan model CNN hasil training.

---

# Arsitektur Backend

```text
Frontend
     │
     ▼
FastAPI
     │
     ▼
Model Loader
     │
     ├───────────────┐
     │               │
     ▼               ▼
DummyPredictor   TFLitePredictor
     │               │
     └───────┬───────┘
             ▼
      Prediction Result
```

`Model Loader` akan memilih predictor berdasarkan konfigurasi pada file `.env`.

---

# Catatan

* Gunakan `USE_DUMMY_MODEL=true` selama pengembangan frontend.
* Gunakan `USE_DUMMY_MODEL=false` ketika model CNN sudah selesai dilatih.
* Model yang digunakan backend adalah file `.tflite`, bukan `.keras`.
* Folder `models/` hanya digunakan untuk menyimpan model hasil training.
