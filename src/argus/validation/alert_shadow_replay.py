"""Paired incident-grader replay. Does not load a model or authorize scene profiles.

Consumes JSONL traces of measured detector evidence. The original video supplies
the actual pixels for the alert snapshot. Use only in a separate offline process:
the video clock temporarily replaces the process-wide clock.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from argus.alerts.grader import DetectionType
from argus.alerts.event_evidence import serialize as serialize
from argus.anomaly.detector import AnomalyResult
from argus.capture.camera import FrameData
from argus.core.diagnostics import FrameDiagnostics
from argus.prefilter.fast_motion import FastMotionCandidate, FastMotionResult
from argus.validation.pipeline_video_eval import VirtualVideoClock, create_pipeline


def _fast(pipeline, data, row, clock):
    candidates = [FastMotionCandidate(**c) for c in row["candidates"]]
    result = FastMotionResult(
        has_detection=True,
        candidates=candidates,
        review_candidates=row.get("review"),
        max_confidence=max(c.confidence for c in candidates),
    )
    diag = FrameDiagnostics(
        frame_number=data.frame_number, timestamp=clock.time(), camera_id=data.camera_id
    )
    pipeline._handle_fast_motion_detection(
        frame_data=data,
        frame=data.frame,
        start=clock.monotonic(),
        diag=diag,
        fast_result=result,
    )
    return pipeline._last_emitted_alerts


def _static(pipeline, data, row, shadow):
    items = []
    for p in row["items"]:
        if not p["observed"]:
            continue
        items.append(
            {
                **p,
                "independent_visual_alert_eligible": True,
                "independent_visual_score": float(p["confidence"]),
            }
        )
    if [p["bbox"] for p in items] != row["observed"]:
        raise ValueError("static observations do not match the recorded boxes")
    shadow.set_observation(row["observed"], row["keep"], row["extra"])
    pipeline._evaluate_zones(
        data,
        AnomalyResult(0.0, None, False, 1.0),
        data.frame,
        detection_type=DetectionType.PERSISTENT_CHANGE,
        detected_objects=items,
        decay_detection_types={DetectionType.PERSISTENT_CHANGE.value},
    )
    return pipeline._last_zone_alerts


def run(
    trace: Path,
    output: Path,
    config: Path,
    camera_id: str,
    geometry: Path | None,
    recover_fast: bool = False,
    *,
    suppress_glints: bool = False,
    suppress_stationary: bool = False,
    multilight: bool = False,
    short_residue: bool = False,
):
    if (multilight or short_residue) and not suppress_stationary:
        raise ValueError("multi-light and short residue checks require stationary review")
    if suppress_stationary and not suppress_glints:
        raise ValueError("stationary review requires glint review")
    if suppress_glints and not recover_fast:
        raise ValueError("glint review requires fast recovery")
    if recover_fast and geometry is not None:
        raise ValueError("fast recovery requires a projectile trace without static geometry")
    with trace.with_suffix(".json").open(encoding="utf8") as f:
        meta = json.load(f)
    if meta.get("camera_id", camera_id) != camera_id:
        raise ValueError("camera ID differs from the recorded trace")
    config_digest = hashlib.sha256(config.read_bytes()).hexdigest()
    if meta.get("config_sha256", config_digest) != config_digest:
        raise ValueError("configuration differs from the recorded trace")
    path = Path(meta["video"])
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"]:
            raise ValueError("video hash mismatch")
    fast = geometry is None
    transforms = {}
    if not fast:
        with geometry.open(encoding="utf8") as f:
            for line in f:
                r = json.loads(line)
                transforms[r["i"]] = r["H"]
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    if cap.get(cv2.CAP_PROP_FPS) != 30 or cap.get(cv2.CAP_PROP_FRAME_COUNT) != meta["frames"]:
        cap.release()
        raise ValueError("expected complete 30 Hz video matching the trace")
    clock = VirtualVideoClock()
    options = dict(
        config_path=config,
        camera_id=camera_id,
        video_path=path,
        model_path=None,
        model_version_id="offline-incident-grading-no-appearance",
    )
    counts = Counter()
    positions = []
    outputs = [output.with_name(output.name + f"-{version}.jsonl") for version in ("old", "new")]
    output.parent.mkdir(parents=True, exist_ok=True)
    expected = 0
    nxt = 0
    reference = None

    def read_frame(i):
        nonlocal nxt
        if i - nxt > 120:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, i):
                raise ValueError("video seek failed")
        else:
            for _ in range(i - nxt):
                if not cap.grab():
                    raise ValueError("truncated video")
        ok, frame = cap.read()
        if not ok or cap.get(cv2.CAP_PROP_POS_FRAMES) != i + 1:
            raise ValueError("incorrect video frame")
        nxt = i + 1
        if not fast and transforms[i] is not None:
            frame = cv2.warpPerspective(
                frame,
                np.asarray(transforms[i]),
                (1920, 1080),
                borderMode=cv2.BORDER_REPLICATE,
            )
        return FrameData(
            camera_id=camera_id,
            timestamp=i / 30,
            frame_number=i,
            frame=frame,
            resolution=(frame.shape[1], frame.shape[0]),
        )

    kind = DetectionType.PROJECTILE if fast else DetectionType.PERSISTENT_CHANGE
    with ExitStack() as resources:
        resources.callback(cap.release)
        main = create_pipeline(**options)
        resources.callback(main.shutdown)
        peer = create_pipeline(**options)
        resources.callback(peer.shutdown)
        branch = main.attach_glass_alert_shadow(
            peer,
            recover_fast=recover_fast,
            suppress_glints=suppress_glints,
            suppress_stationary=suppress_stationary,
            multilight=multilight,
            short_residue=short_residue,
        )
        with (
            trace.open(encoding="utf8") as f,
            outputs[0].open("w", encoding="utf8") as old,
            outputs[1].open("w", encoding="utf8") as new,
            patch("time.monotonic", clock.monotonic),
            patch("time.time", clock.time),
        ):
            for line in f:
                row = json.loads(line)
                i = row["i"]
                if fast == ("observed" in row):
                    raise ValueError("trace type does not match the geometry option")
                if i != expected:
                    raise ValueError(f"trace discontinuity {i} != {expected}")
                expected += 1 if fast else 6
                clock.set(i / 30)
                if not fast and (i < 3600 or not row["usable"]):
                    counts["excluded"] += 1
                    continue
                counts["eligible"] += 1
                data = None
                if suppress_glints:
                    # Photometry needs continuous context, including weak and empty frames.
                    data = read_frame(i)
                    branch.begin(data)
                    if i == 0 and suppress_stationary:
                        reference = data.frame
                extra_paths = []
                if fast and recover_fast:
                    branch.observe_fast(
                        i,
                        i / 30,
                        None if row.get("skip") else row.get("review", []),
                        data.frame if data is not None else None,
                        reference=reference,
                        global_motion=row.get("skip") == "global_motion",
                    )
                    extra_paths = branch.fast_paths
                    counts["path_candidates"] += len(extra_paths)
                if not fast and row["state"] == "global_change":
                    counts["global_change"] += 1
                    continue
                if fast and row.get("skip") in ("dark", "jump", "recovery"):
                    counts["exposure_skips"] += 1
                    continue
                if not (
                    row.get("candidates") or extra_paths
                    if fast
                    else row["observed"] or row["extra"]
                ):
                    for p in [main, peer]:
                        p._decay_all_unobserved_alert_incidents(
                            camera_id, decay_detection_types={kind.value}
                        )
                    continue
                if data is None:
                    data = read_frame(i)
                    branch.begin(data)
                main._last_emitted_alerts = []
                # When both exist, grade the primary first. Only the shadow
                # can add an independent weak path alongside a filtered spot.
                if extra_paths and not row.get("candidates"):
                    branch.fast_paths = extra_paths
                    main._decay_all_unobserved_alert_incidents(
                        camera_id, decay_detection_types={kind.value}
                    )
                    branch.finish(data, True)
                    before = []
                else:
                    before = (
                        _fast(main, data, row, clock) if fast else _static(main, data, row, branch)
                    )
                if branch.failures or branch.state not in (
                    "projectile_bypass",
                    "glint_filtered",
                    "graded",
                    "projectile_recovery",
                ):
                    raise RuntimeError(f"shadow failed at {i}: {branch.state}")
                counts["graded_frames"] += 1
                for item in branch.glint_rejections:
                    counts["filtered_" + item["reason"]] += 1
                if counts["graded_frames"] % 1000 == 0:
                    print(output.name, i, counts, flush=True)
                compare = []
                for name, events, dest in [("old", before, old), ("new", branch.alerts, new)]:
                    alerts = [serialize(a) for a in events]
                    if any(a.frame_number != i for a in events):
                        raise ValueError("stale alert")
                    counts[f"{name}_alerts"] += len(alerts)
                    if alerts:
                        counts[f"{name}_frames"] += 1
                        print(json.dumps({"i": i, "alerts": alerts}, allow_nan=False), file=dest)
                    compare.append(
                        [(a["type"], a["boxes"], a["score"], a["severity"]) for a in alerts]
                    )
                if compare[0] != compare[1]:
                    positions.append(i)
        if expected < meta["frames"] or expected >= meta["frames"] + (1 if fast else 6):
            raise ValueError("incomplete trace")
    summary = dict(
        mode="isolated_channel_zone_grading",
        channel=kind.value,
        camera_id=camera_id,
        recover_fast=recover_fast,
        suppress_glints=suppress_glints,
        suppress_stationary=suppress_stationary,
        multilight=multilight,
        short_residue=short_residue,
        reference_frame=0 if suppress_stationary else None,
        config=str(config),
        video_sha256=meta["sha256"],
        config_sha256=config_digest,
        trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
        changed_frames=positions,
        shadow_failures=branch.failures,
        counts=dict(counts),
    )
    output.with_name(output.name + "-summary.json").write_text(json.dumps(summary, indent=2))
    print(output.name, counts, len(positions))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trace", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--geometry", type=Path)
    cli.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    cli.add_argument("--camera-id", default="c")
    cli.add_argument("--recover-fast", action="store_true")
    cli.add_argument("--suppress-glints", action="store_true")
    cli.add_argument("--suppress-stationary", action="store_true")
    cli.add_argument("--multilight", action="store_true")
    cli.add_argument("--short-residue", action="store_true")
    args = cli.parse_args()
    run(**vars(args))
