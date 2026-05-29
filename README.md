# ROCm ML Pipeline

A machine learning pipeline optimized for AMD GPUs using ROCm (Radeon Open Compute Platform).

## Features

- PyTorch training with ROCm backend support
- Multi-GPU distributed training
- Mixed precision training (FP16/BF16)
- Model serving with ONNX Runtime
- Docker containerization for ROCm environments

## Requirements

- AMD GPU (MI200, MI300, or RDNA series)
- ROCm 6.0+
- Python 3.10+
- PyTorch 2.0+ (ROCm build)

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run training
python train.py --config configs/default.yaml

# Run inference
python inference.py --model checkpoints/best.pt --input sample.jpg
```

## Docker (ROCm)

```bash
docker build -t rocm-ml-pipeline .
docker run --device=/dev/kfd --device=/dev/dri --group-add video rocm-ml-pipeline
```

## Project Structure

```
rocm-ml-pipeline/
├── train.py          # Training script
├── inference.py      # Inference script
├── models/           # Model architectures
├── data/             # Data utilities
├── configs/          # Configuration files
├── checkpoints/      # Model checkpoints
├── Dockerfile        # ROCm container
└── requirements.txt  # Dependencies
```

## License

MIT
