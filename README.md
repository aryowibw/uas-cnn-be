# Backend - Fruit Rotten Detection API

Backend ini menggunakan FastAPI untuk menerima gambar buah dan mengirimkan hasil prediksi dari model CNN TensorFlow/Keras.

## Teknologi

- Python 3.11
- FastAPI
- TensorFlow/Keras
- Pillow
- Docker
- Docker Compose

## Struktur Folder

```text
backend/
│
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── image_utils.py
│   ├── main.py
│   └── model_loader.py
│
├── models/
│   └── fruit_model.keras
│
├── .env
├── .dockerignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md