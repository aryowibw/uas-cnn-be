import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.image_utils import preprocess_image
from app.model_loader import (
    CLASS_NAMES,
    CONDITION_NAMES,
    FRUIT_NAMES,
    is_mtl_model,
    predict_with_model
)


# Membuat instance aplikasi FastAPI
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION
)


# Mengaktifkan CORS agar frontend bisa mengakses backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    # Endpoint untuk memastikan API berjalan
    return {
        "message": f"{settings.APP_NAME} is running",
        "version": settings.APP_VERSION
    }


@app.get("/health")
def health_check():
    # Endpoint untuk cek status backend
    return {
        "status": "ok"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Membaca daftar tipe gambar yang diizinkan dari .env
    allowed_image_types = [
        image_type.strip()
        for image_type in settings.ALLOWED_IMAGE_TYPES.split(",")
    ]

    # Validasi format file gambar
    if file.content_type not in allowed_image_types:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG, and PNG files are allowed"
        )

    # Membaca isi file gambar dalam bentuk bytes
    file_bytes = await file.read()

    # Melakukan preprocessing gambar sebelum masuk ke model
    image_array = preprocess_image(file_bytes)

    # Melakukan prediksi menggunakan model aktif
    prediction = predict_with_model(image_array)

    # ==========================
    # NEW MTL RESPONSE HANDLER
    # ==========================
    if is_mtl_model():
        condition_prediction = prediction["condition_output"]
        fruit_prediction = prediction["fruit_output"]

        condition_index = int(np.argmax(condition_prediction[0]))
        fruit_index = int(np.argmax(fruit_prediction[0]))

        condition_confidence = float(np.max(condition_prediction[0]))
        fruit_confidence = float(np.max(fruit_prediction[0]))

        if condition_index >= len(CONDITION_NAMES):
            raise HTTPException(
                status_code=500,
                detail={
                    "message": "Condition output does not match CONDITION_NAMES",
                    "predicted_index": condition_index,
                    "model_output_count": len(condition_prediction[0]),
                    "condition_names_count": len(CONDITION_NAMES),
                },
            )

        if fruit_index >= len(FRUIT_NAMES):
            raise HTTPException(
                status_code=500,
                detail={
                    "message": "Fruit output does not match FRUIT_NAMES",
                    "predicted_index": fruit_index,
                    "model_output_count": len(fruit_prediction[0]),
                    "fruit_names_count": len(FRUIT_NAMES),
                },
            )

        condition = CONDITION_NAMES[condition_index]
        fruit = FRUIT_NAMES[fruit_index]

        class_name = f"{condition}_{fruit}"

        condition_label_map = {
            "fresh": "Segar",
            "rotten": "Busuk"
        }

        fruit_label_map = {
            "apple": "Apel",
            "banana": "Pisang",
            "grape": "Anggur",
            "guava": "Jambu",
            "jujube": "Bidara",
            "mango": "Mangga",
            "orange": "Jeruk",
            "pomegranate": "Delima",
            "strawberry": "Stroberi"
        }

        condition_label = condition_label_map.get(condition, condition)
        fruit_label = fruit_label_map.get(fruit, fruit)

        confidence = min(condition_confidence, fruit_confidence)
        is_confident = confidence >= settings.CONFIDENCE_THRESHOLD

        print("Condition prediction shape :", condition_prediction.shape)
        print("Fruit prediction shape     :", fruit_prediction.shape)
        print("Condition index            :", condition_index)
        print("Fruit index                :", fruit_index)
        print("Condition                  :", condition)
        print("Fruit                      :", fruit)
        print("Class name                 :", class_name)

        return {
            "label": class_name,
            "confidence": round(confidence, 4),
            "is_confident": is_confident,
            "condition": condition,
            "condition_label": condition_label,
            "condition_confidence": round(condition_confidence, 4),
            "fruit": fruit,
            "fruit_label": fruit_label,
            "fruit_confidence": round(fruit_confidence, 4),
            "class_name": class_name
        }

    # ==========================
    # EXISTING SINGLE OUTPUT HANDLER
    # ==========================

    # Mengambil index class dengan nilai probabilitas tertinggi
    predicted_index = int(np.argmax(prediction[0]))

    # Mengambil nilai confidence tertinggi
    confidence = float(np.max(prediction[0]))

    # ==========================
    # DEBUG INFORMATION
    # ==========================
    print("Prediction shape :", prediction.shape)
    print("Predicted index  :", predicted_index)
    print("Model outputs    :", len(prediction[0]))
    print("Class names      :", len(CLASS_NAMES))

    # Validasi agar tidak terjadi IndexError
    if predicted_index >= len(CLASS_NAMES):
        raise HTTPException(
            status_code=500,
            detail={
                "message": "Model output does not match class_names.json",
                "predicted_index": predicted_index,
                "model_output_count": len(prediction[0]),
                "class_names_count": len(CLASS_NAMES),
            },
        )

    # Mengambil label berdasarkan index prediksi
    label = CLASS_NAMES[predicted_index]

    # Menentukan apakah confidence sudah melewati threshold
    is_confident = confidence >= settings.CONFIDENCE_THRESHOLD

    # Mengembalikan hasil prediksi ke frontend
    return {
        "label": label,
        "confidence": round(confidence, 4),
        "is_confident": is_confident
    }