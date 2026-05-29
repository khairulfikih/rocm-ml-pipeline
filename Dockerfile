# ROCm Docker image for ML training
FROM rocm/pytorch:latest

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# ROCm GPU access
ENV HIP_VISIBLE_DEVICES=0
ENV HSA_OVERRIDE_GFX_VERSION=10.3.0

CMD ["python", "train.py", "--config", "configs/default.yaml"]
