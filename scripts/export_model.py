"""Export a trained Anomalib model to OpenVINO, ONNX, or Torch format.

Routes through ``argus.anomaly._trainer_export.export_model`` so OpenVINO/ONNX
exports always lock static input shapes (``input_size=(H, W)`` +
``onnx_kwargs={'dynamo': False, 'dynamic_axes': {}}``) and run
``assert_openvino_static()``.

Usage:
    python scripts/export_model.py \
        --checkpoint data/models/cam_01/weights.ckpt \
        --output data/exports/cam_01 \
        --format openvino \
        --model-type patchcore
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from argus.anomaly._trainer_export import export_model
from argus.anomaly.trainer import ModelTrainer


class _CheckpointExportEngine:
    """Adapter that binds ``ckpt_path`` when ``export_model`` calls ``engine.export``."""

    def __init__(self, engine, ckpt_path: Path) -> None:
        self._engine = engine
        self._ckpt_path = str(ckpt_path)

    def export(self, **kwargs):
        kwargs.setdefault("ckpt_path", self._ckpt_path)
        return self._engine.export(**kwargs)


def export_checkpoint(
    checkpoint_path: Path,
    output_dir: Path,
    *,
    export_format: str = "openvino",
    image_size: int = 256,
    model_type: str = "patchcore",
    quantization: str = "fp16",
) -> dict[str, str]:
    """Export a Lightning ``.ckpt`` using anomalib 2.x Engine + static shape guard."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    from anomalib.engine import Engine

    model = ModelTrainer._instantiate_model(model_type)
    engine = Engine(default_root_dir=str(output_dir), max_epochs=1)
    wrapped_engine = _CheckpointExportEngine(engine, checkpoint_path)

    return export_model(
        engine=wrapped_engine,
        model=model,
        export_format=export_format,
        export_path=str(output_dir),
        image_size=image_size,
        quantization=quantization,
    )


def main():
    parser = argparse.ArgumentParser(description="Export Anomalib model for deployment")
    parser.add_argument("--checkpoint", "-c", required=True, help="Path to model checkpoint (.ckpt)")
    parser.add_argument("--output", "-o", required=True, help="Output directory")
    parser.add_argument(
        "--format", "-f",
        choices=["openvino", "onnx", "torch"],
        default="openvino",
        help="Export format (default: openvino)",
    )
    parser.add_argument(
        "--model-type", "-m",
        choices=["patchcore", "efficient_ad", "fastflow", "padim", "dinomaly2"],
        default="patchcore",
        help="Model architecture matching the checkpoint (default: patchcore)",
    )
    parser.add_argument(
        "--quantization", "-q",
        choices=["fp16", "fp32", "int8"],
        default="fp16",
        help="Quantization mode (default: fp16)",
    )
    parser.add_argument("--image-size", type=int, default=256, help="Input image size (default: 256)")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    output_dir = Path(args.output)

    if not ckpt_path.exists():
        print(f"Error: Checkpoint not found: {ckpt_path}", file=sys.stderr)
        sys.exit(1)

    print("Exporting model")
    print(f"  Checkpoint: {ckpt_path}")
    print(f"  Model type: {args.model_type}")
    print(f"  Format:     {args.format}")
    print(f"  Output:     {output_dir}")
    print(f"  Image size: {args.image_size}x{args.image_size}")

    try:
        result = export_checkpoint(
            ckpt_path,
            output_dir,
            export_format=args.format,
            image_size=args.image_size,
            model_type=args.model_type,
            quantization=args.quantization,
        )
    except ImportError as exc:
        print(f"Error: {exc}. Run: pip install anomalib", file=sys.stderr)
        sys.exit(1)

    print(
        f"\nExport complete: {result['artifact_path']} "
        f"(format={result['actual_format']}, quantization={result['actual_quantization']})"
    )


if __name__ == "__main__":
    main()
