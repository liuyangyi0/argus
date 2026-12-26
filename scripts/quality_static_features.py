"""Offline full-frame CUDA descriptors for the fixed-view quality experiment.

Uses only the ImageNet stem and two residual stages. No office or cabinet
PatchCore bank, output calibration, annotations, or future frames are used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def extract(video: Path, weights: Path, output: Path, *, count, source, batch=12):
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file
    from torchvision.models import wide_resnet50_2

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the full-frame encoder")
    if digest(video) != source or count < 1 or batch < 1:
        raise ValueError("video or replay parameters do not match")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    weight_sha = digest(weights)
    net = wide_resnet50_2(weights=None)
    net.load_state_dict(load_file(str(weights)), strict=True)
    trunk = torch.nn.Sequential(*list(net.children())[:6]).eval().to(
        device="cuda", dtype=torch.float16, memory_format=torch.channels_last
    )
    del net
    mean = torch.tensor([.485, .456, .406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device="cuda").view(1, 3, 1, 1)
    capture = cv2.VideoCapture(str(video))
    if (not capture.isOpened() or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != count
            or abs(capture.get(cv2.CAP_PROP_FPS) - 30) > .001):
        raise ValueError("unexpected stream")
    output.mkdir()
    print("GPU", torch.cuda.get_device_name(), weight_sha, flush=True)
    pending = []
    reference = None
    i = calls = 0
    with torch.inference_mode(), (output / "cnn.u8").open("xb") as file:
        while i < count:
            ok, bgr = capture.read()
            if not ok or bgr.shape != (1080, 1920, 3) or capture.get(cv2.CAP_PROP_POS_FRAMES) != i + 1:
                raise RuntimeError(f"bad frame {i}")
            small = cv2.resize(bgr, (640, 360), interpolation=cv2.INTER_AREA)
            pending.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            i += 1
            if len(pending) < batch and i < count:
                continue
            x = torch.from_numpy(np.stack(pending)).to("cuda").permute(0, 3, 1, 2)
            features = trunk(((x / 255.0 - mean) / std).half())
            if not features.is_cuda or features.shape != (len(pending), 512, 45, 80):
                raise RuntimeError("unexpected feature output")
            # Cosine distance to the first frame at corresponding locations.
            v = F.normalize(features.float(), dim=1)
            if reference is None:
                reference = v[:1].clone()
            dist = 1 - (v * reference).sum(1)
            if not torch.isfinite(dist).all():
                raise ValueError("invalid GPU output")
            file.write((dist.clamp(0, 1) * 255).round().byte().cpu().numpy().tobytes())
            calls += 1
            pending.clear()
            if i % 1200 == 0:
                print("frames", i, "GPU batches", calls, flush=True)
        if capture.read()[0]:
            raise RuntimeError("unexpected tail")
        capture.release()
    f = output / "cnn.u8"
    if f.stat().st_size != count * 45 * 80:
        raise RuntimeError("feature length")
    record = dict(frames=i, eof=True, sampled=False, source=source, weight_sha=weight_sha,
                  gpu=torch.cuda.get_device_name(), cuda_batches=calls, cuda_frames=i,
                  encoder="wide_resnet50_2.layer2", grid=[45, 80], reference=0,
                  sha256=digest(f), batch=batch, torch=torch.__version__)
    (output / "complete.json").write_text(json.dumps(record, indent=2), encoding="utf8")
    print("DONE", record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("video", "weights", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    extract(**vars(args))
