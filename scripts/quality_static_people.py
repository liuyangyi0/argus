"""Run an independent CUDA person-overlap check only on the proposed notice frames."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2

WEIGHTS = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inspect(request, output, video, weights):
    import torch
    from ultralytics import YOLO

    meta = json.loads(request.read_bytes())
    if output.exists():
        raise FileExistsError(output)
    if not torch.cuda.is_available() or digest(video) != meta["video_sha256"]:
        raise ValueError("CUDA and the original source are required")
    if digest(weights) != WEIGHTS:
        raise ValueError("unexpected detector weights")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model = YOLO(str(weights))
    model.to("cuda:0")
    if model.names[0] != "person":
        raise ValueError("unexpected class order")
    camera = cv2.VideoCapture(str(video))
    frames = {}
    try:
        for i in sorted(set(meta["frames"])):
            if not camera.set(cv2.CAP_PROP_POS_FRAMES, i):
                raise ValueError("bad seek")
            ok, img = camera.read()
            if not ok or img.shape != (1080, 1920, 3) or camera.get(cv2.CAP_PROP_POS_FRAMES) != i + 1:
                raise ValueError("bad frame")
            result, = model.predict(img, imgsz=960, device=0, conf=.25, classes=[0], verbose=False)
            if not result.boxes.data.is_cuda or not next(model.model.parameters()).is_cuda:
                raise ValueError("unexpected inference backend")
            frames[i] = result.boxes.data.detach().cpu().tolist()
            print(i, len(frames[i]), flush=True)
    finally:
        camera.release()
    record = dict(video_sha256=meta["video_sha256"], weights=WEIGHTS, request=digest(request),
                  imgsz=960, confidence=.25, gpu=torch.cuda.get_device_name(), frames=frames)
    with output.open("x", encoding="utf8") as f:
        json.dump(record, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("request", "output", "video", "weights"):
        parser.add_argument(name, type=Path)
    inspect(**vars(parser.parse_args()))
