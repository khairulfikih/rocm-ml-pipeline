#!/usr/bin/env python3
"""
ROCm-optimized inference script for image classification.
"""

import argparse
import torch
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import json
import time


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def load_model(checkpoint_path: str, num_classes: int = 10, device: str = "cuda"):
    """Load trained model from checkpoint."""
    model = models.resnet50(pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model


def preprocess_image(image_path: str):
    """Preprocess image for inference."""
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0)


@torch.no_grad()
def predict(model, image_tensor, device, top_k=5):
    """Run inference and return top-k predictions."""
    image_tensor = image_tensor.to(device)

    start = time.time()
    outputs = model(image_tensor)
    latency = (time.time() - start) * 1000

    probs = F.softmax(outputs, dim=1)
    top_probs, top_idx = probs.topk(top_k)

    results = []
    for prob, idx in zip(top_probs[0], top_idx[0]):
        results.append({
            "class": CIFAR10_CLASSES[idx.item()],
            "confidence": prob.item(),
        })

    return results, latency


def main():
    parser = argparse.ArgumentParser(description="ROCm ML Inference")
    parser.add_argument("--model", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--input", type=str, required=True, help="Input image path")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"Using device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model = load_model(args.model, device=device)
    image_tensor = preprocess_image(args.input)

    results, latency = predict(model, image_tensor, device, args.top_k)

    print(f"\nInference latency: {latency:.2f}ms")
    print("\nTop predictions:")
    for i, r in enumerate(results, 1):
        print(f"  {i}. {r['class']:>15s} ({r['confidence']*100:.2f}%)")


if __name__ == "__main__":
    main()
