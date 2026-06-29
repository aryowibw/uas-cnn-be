from io import BytesIO

import numpy as np
from PIL import Image

from app.config import settings


def preprocess_image(file_bytes: bytes):
    # Membaca file gambar dari bytes yang dikirim oleh user
    image = Image.open(BytesIO(file_bytes))

    # Mengubah gambar menjadi RGB agar format channel konsisten
    image = image.convert("RGB")

    # Mengubah ukuran gambar sesuai input model CNN
    image = image.resize(
        (
            settings.IMAGE_WIDTH,
            settings.IMAGE_HEIGHT
        )
    )

    # Mengubah gambar menjadi array angka
    image_array = np.array(image)

    # Normalisasi pixel dari 0-255 menjadi 0-1 jika diaktifkan
    if settings.NORMALIZE_PIXEL:
        image_array = image_array / 255.0

    # Menambahkan dimensi batch agar sesuai format input model
    image_array = np.expand_dims(image_array, axis=0)

    return image_array