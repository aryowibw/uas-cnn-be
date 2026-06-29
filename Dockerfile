FROM python:3.11-slim

WORKDIR /app

# Install dependency sistem yang dibutuhkan TensorFlow dan Pillow
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Copy daftar dependency Python
COPY requirements.txt .

# Install dependency Python
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# Copy seluruh source code backend
COPY . .

# Membuka port FastAPI
EXPOSE 8000

# Menjalankan FastAPI dengan Uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]