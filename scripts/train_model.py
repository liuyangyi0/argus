"""Train an Anomalib anomaly detection model on baseline images.

Uses the anomalib 2.x API and routes exports through
``argus.anomaly._trainer_export.export_model`` so OpenVINO/ONNX exports always
lock static input shapes and pass ``assert_openvino_static()``.

Usage:
    python scripts/train_model.py \
        --data data/baselines/cam_01 \
        --output data/models/cam_01 \
        --model patchcore \
        --image-size 256

Supported models:
    patchcore    - Best accuracy, moderate speed (recommended)
    efficient_ad - Fastest inference, good for edge deployment (70 epochs)
    fastflow     - Normalizing-flow real-time detector (70 epochs)
    padim        - Lightweight detector for edge devices
    dinomaly2    - DINOv2 reconstruction detector
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from argus.anomaly._trainer_export import export_model
from argus.anomaly.trainer import ModelTrainer


def _max_epochs_for_model(model_type: str) -> int:
    """Return proper training epoch budget matching ``ModelTrainer._train_anomalib``."""
    return 70 if model_type in ("efficient_ad", "fastflow") else 1


def train_and_export(
    data_dir: Path,
    output_dir: Path,
    *,
    model_type: str = "patchcore",
    image_size: int = 256,
    export_format: str | None = None,
    quantization: str = "fp16",
) -> dict[str, object]:
    """Train an Anomalib 2.x model and optionally export with static shapes."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    images = sorted(
        list(data_dir.glob("*.png"))
        + list(data_dir.glob("*.jpg"))
        + list(data_dir.glob("*.jpeg"))
    )
    if len(images) < 10:
        raise ValueError(f"Need at least 10 baseline images, found {len(images)}")

    output_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from anomalib.data import Folder
    from anomalib.engine import Engine
    from torchvision.transforms.v2 import Compose, Resize, ToDtype, ToImage

    resize_transform = Compose([
        ToImage(),
        Resize((image_size, image_size)),
        ToDtype(torch.float32, scale=True),
    ])

    datamodule = Folder(
        name="baseline",
        root=str(data_dir.parent),
        normal_dir=data_dir.name,
        train_batch_size=32,
        eval_batch_size=32,
        num_workers=0,  # Windows compatibility
        augmentations=resize_transform,
    )

    model = ModelTrainer._instantiate_model(model_type)
    max_epochs = _max_epochs_for_model(model_type)

    engine = Engine(
        default_root_dir=str(output_dir),
        max_epochs=max_epochs,
    )
    engine.fit(model=model, datamodule=datamodule)

    export_result = None
    if export_format:
        export_result = export_model(
            engine=engine,
            model=model,
            export_format=export_format,
            export_path=str(output_dir),
            image_size=image_size,
            quantization=quantization,
        )

    return {
        "model_type": model_type,
        "image_size": image_size,
        "max_epochs": max_epochs,
        "image_count": len(images),
        "output_dir": str(output_dir),
        "export": export_result,
    }


def main():
    parser = argparse.ArgumentParser(description="Train Anomalib anomaly detection model")
    parser.add_argument("--data", "-d", required=True, help="Directory of normal baseline images")
    parser.add_argument("--output", "-o", required=True, help="Output directory for trained model")
    parser.add_argument(
        "--model", "-m",
        choices=["patchcore", "efficient_ad", "fastflow", "padim", "dinomaly2"],
        default="patchcore",
        help="Model type (default: patchcore)",
    )
    parser.add_argument("--image-size", type=int, default=256, help="Input image size (default: 256)")
    parser.add_argument(
        "--export",
        choices=["openvino", "onnx", "torch"],
        help="Export format after training",
    )
    parser.add_argument(
        "--quantization",
        choices=["fp16", "fp32", "int8"],
        default="fp16",
        help="Quantization mode when exporting to OpenVINO (default: fp16)",
    )
    args = parser.parse_args()

    data_dir = Path(args.data)
    output_dir = Path(args.output)

    if not data_dir.is_dir():
        print(f"Error: Data directory not found: {data_dir}", file=sys.stderr)
        sys.exit(1)

    images = list(data_dir.glob("*.png")) + list(data_dir.glob("*.jpg")) + list(data_dir.glob("*.jpeg"))
    if len(images) < 10:
        print(f"Error: Need at least 10 baseline images, found {len(images)}", file=sys.stderr)
        sys.exit(1)

    print(f"Training {args.model} model")
    print(f"  Data:       {data_dir} ({len(images)} images)")
    print(f"  Output:     {output_dir}")
    print(f"  Image size: {args.image_size}x{args.image_size}")
    print(f"  Max epochs: {_max_epochs_for_model(args.model)}")

    try:
        summary = train_and_export(
            data_dir,
            output_dir,
            model_type=args.model,
            image_size=args.image_size,
            export_format=args.export,
            quantization=args.quantization,
        )
    except ImportError as exc:
        print(f"Error: {exc}. Run: pip install anomalib", file=sys.stderr)
        sys.exit(1)

    print("\nTraining complete.")
    if summary["export"]:
        exp = summary["export"]
        print(
            f"Model exported to: {exp['artifact_path']} "
            f"(format={exp['actual_format']}, quantization={exp['actual_quantization']})"
        )

    print(f"\nModel saved to: {output_dir}")
    print("\nNext steps:")
    print("  1. Copy model to your deployment target")
    print("  2. Update configs/default.yaml with the model path")
    print("  3. Restart argus: python -m argus --config configs/default.yaml")


if __name__ == "__main__":
    main()
