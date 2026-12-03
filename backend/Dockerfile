FROM python:3.11-slim

WORKDIR /app

# System dependencies
# docker.io: brats 패키지가 호스트 Docker CLI를 실행하므로 필수
# libgomp1: torch/MONAI OpenMP 의존성
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    docker.io \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# 1) torch CPU-only 먼저 설치 (CUDA 빌드 ~2.5GB 대신 CPU 빌드 ~220MB 사용)
RUN pip install --no-cache-dir \
    torch==2.3.0 torchvision==0.18.0 \
    --index-url https://download.pytorch.org/whl/cpu

# 2) 나머지 의존성 설치 (torch/monai 버전 충돌 방지를 위해 torch 먼저 설치 후 진행)
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
