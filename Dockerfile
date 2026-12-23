# ==============================================================================
# TỆP TIN: Dockerfile
# MỤC ĐÍCH: Đóng gói môi trường thực thi ứng dụng Enterprise Agentic Assistant
# ==============================================================================

FROM python:3.11-slim

# Thiết lập biến môi trường chạy Python tối ưu
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# Cài đặt các công cụ cơ bản
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Cài đặt các thư viện phụ thuộc Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Sao chép mã nguồn ứng dụng và thư mục dữ liệu
COPY app/ ./app/
COPY tailieu/ ./tailieu/
COPY evaluation/ ./evaluation/

# Tạo sẵn thư mục lưu trữ Vector DB
RUN mkdir -p /app/chromaBD

# Mở cổng dịch vụ API và Web UI
EXPOSE 8000

# Lệnh khởi chạy uvicorn server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

