"""Replay the frozen 30-minute negative video in one offline worker.

Run this command in a dedicated process. The virtual video clock is scoped
to pipeline processing. Startup segmentation uses a separate calibration
reader so the scored stream never seeks, resets or imports lighting history.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from argus.capture.camera import FrameData
from argus.core.pipeline import PipelineMode
from argus.prefilter.dms_material import DMSMaterialSegmenter
from argus.validation.pipeline_video_eval import VirtualVideoClock, create_pipeline

if __package__:
    from .check_material_pass_regression import CONTROLS
    from .replay_fast_pass_regression import _startup_map, _verified_clip, _with_support
else:
    from check_material_pass_regression import CONTROLS
    from replay_fast_pass_regression import _startup_map, _verified_clip, _with_support

FPS = 30
FRAMES = 54_000
SIZE = (1920, 1080)
CONFIG = Path("configs/default.yaml")


def _capture(video: Path):
    return cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])


def _calibrate(video: Path, weights: Path, output: Path):
    cap = _capture(video)
    try:
        if cap.get(cv2.CAP_PROP_FPS) != FPS or cap.get(cv2.CAP_PROP_FRAME_COUNT) != FRAMES:
            raise ValueError("unexpected frame rate or length for the normal recording")
        model = DMSMaterialSegmenter(weights)
        panes = _startup_map(cap, FPS, material_model=model, refine_material=True)
        if panes.reference_size != SIZE:
            raise ValueError("unexpected glass calibration resolution")
        metadata = dict(weights=model.sha256, regions=panes.model_dump(mode="json"))
        (output / "model.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        if not cv2.imwrite(str(output / "startup-glass.png"), panes.mask.astype(np.uint8) * 255):
            raise OSError("cannot save startup mask")
        if not cv2.imwrite(str(output / "coarse.png"), panes.coarse_mask.astype(np.uint8) * 255):
            raise OSError("cannot save coarse material mask")
        return panes
    finally:
        cap.release()


def _warm_detector() -> str:
    # Keep the YOLO initialization and warmup outside the virtual clock.
    from argus.person.detector import get_shared_yolo

    model = get_shared_yolo("yolo11n.pt")
    model.predict(source=np.zeros((SIZE[1], SIZE[0], 3), np.uint8), verbose=False, classes=[0])
    return f"local SSIM / YOLO {model.device.type.upper()}"


def _diagnostic(main, shadow, index: int) -> dict:
    recent = main.get_diagnostics_buffer().get_recent(1)
    diag = recent[0].to_dict() if recent else {}
    if diag.get("frame_number") != index or shadow.failures:
        raise RuntimeError(f"invalid diagnostics at frame {index}, shadow {shadow.state}")
    fast = next((s for s in diag.get("stages", []) if s["stage_name"] == "fast_motion"), {})
    guard = next((s for s in diag.get("stages", []) if s["stage_name"] == "scene_guard"), {})
    geometry = guard.get("metadata") or {}
    return dict(
        i=index,
        homography=geometry.get("homography"),
        normalized=bool(geometry.get("geometry_normalization_applied")),
        part="continuous",
        scene=main.get_scene_guard_status().get("state"),
        outcome=main._last_frame_outcome_kind.value,
        reason=fast.get("skip_reason"),
        fast=fast.get("metadata"),
        alignment=diag.get("alignment_shift_px"),
        shadow=shadow.state,
        regions=shadow.region_decisions,
        glints=shadow.glint_rejections,
        static_extra=len(shadow.proposals),
        motion_extra=len(shadow.fast_paths),
        recovery_paths=[
            p for p in shadow.fast_paths if p.get("shadow_origin") == "temporal_three_points"
        ],
    )


def _stream(cap, main, shadow, clock, output: Path, start: float, *, event_evidence=False,
            primary_masks=None, primary_background=False) -> None:
    with ExitStack() as files:
        old, new, diagnostics = [
            files.enter_context((output / f"negfast-{lane}.jsonl").open("x", encoding="utf-8"))
            for lane in ("old", "new", "diagnostics")
        ]
        if event_evidence:
            main.enable_event_evidence()
            evidence = files.enter_context((output / "negfast-events.jsonl").open("x", encoding="utf8"))
        for index in range(FRAMES):
            ok, frame = cap.read()
            if (
                not ok
                or frame is None
                or frame.shape != (SIZE[1], SIZE[0], 3)
                or cap.get(cv2.CAP_PROP_POS_FRAMES) != index + 1
            ):
                raise ValueError(f"invalid source frame {index}")
            clock.set(index / FPS)
            if index == 0:
                main.set_scene_reference(
                    frame.copy(),
                    source="offline_evaluation",
                    profile_id=None,
                    metadata=dict(
                        offline_evaluation=True,
                        mode="source_video_frame",
                        frame_index=0,
                        model_version_id=None,
                    ),
                )
                if primary_masks is not None:
                    main.enable_primary_glint_review(
                        primary_masks.mask, primary_masks.coarse_mask,
                        background=primary_background,
                    )
                if main.mode != PipelineMode.ACTIVE:
                    main.set_mode(PipelineMode.ACTIVE)
            main.process_frame(FrameData(frame, "c", index / FPS, index, SIZE))
            record = _diagnostic(main, shadow, index)
            if event_evidence:
                paired = main.event_evidence(index)
                if paired["shadow"] is None:
                    raise RuntimeError(f"incomplete event comparison at {index}")
                print(json.dumps(paired, allow_nan=False), file=evidence)
            print(json.dumps(record, allow_nan=False), file=diagnostics)
            for handle, alerts in ((old, main._last_emitted_alerts), (new, shadow.alerts)):
                print(json.dumps(_with_support(alerts, index, SIZE), allow_nan=False), file=handle)
            count = index + 1
            if count in (30, 90, FRAMES) or count % 300 == 0:
                for handle in (old, new, diagnostics):
                    handle.flush()
                message = f"negfast continuous {count} {time.perf_counter() - start:.1f}s"
                print(message, flush=True)
                (output / "negfast.progress").write_text(message, encoding="utf-8")
        if cap.grab():
            raise ValueError("unexpected extra source frames")


def replay(video: Path, output: Path, material_weights: Path, *, allow_alignable=False,
           event_evidence=False, primary_recovery=False, primary_glints=False,
           primary_background=False) -> dict:
    if primary_background and not primary_glints:
        raise ValueError("background review requires primary glass review")
    if primary_glints and not primary_recovery:
        raise ValueError("primary glint review requires primary trajectory recovery")
    fixture = json.loads(CONTROLS.read_bytes())
    _verified_clip(video, fixture)
    config_hash = hashlib.sha256(CONFIG.read_bytes()).hexdigest()
    output.mkdir(parents=True, exist_ok=False)
    with ExitStack() as resources:
        resources.callback(cv2.setNumThreads, cv2.getNumThreads())
        resources.callback(cv2.ocl.setUseOpenCL, cv2.ocl.useOpenCL())
        cv2.setNumThreads(3)
        cv2.ocl.setUseOpenCL(False)
        model = _warm_detector()
        panes = _calibrate(video, material_weights, output)
        cap = _capture(video)
        resources.callback(cap.release)
        options = dict(config_path=CONFIG, camera_id="c", model_path=None, video_path=video)
        main = create_pipeline(**options)
        resources.callback(main.shutdown)
        peer = create_pipeline(**options)
        resources.callback(peer.shutdown)
        if allow_alignable:
            # Both are private, dispatch-free instances. Keep all other pose,
            # homography and scene-change checks intact.
            for pipeline in (main, peer):
                pipeline.camera_config.scene_guard.allow_alignable = True
        clock = VirtualVideoClock()
        start = time.perf_counter()
        with patch("time.monotonic", clock.monotonic), patch("time.time", clock.time):
            if not main.initialize():
                raise RuntimeError("diagnostic pipeline initialization failed")
            main._record_scene_homography = True
            main._fast_motion.enable_scale_normalization()
            if primary_recovery:
                main.enable_fast_recovery()
                event_evidence = True
            shadow = main.attach_glass_alert_shadow(
                peer,
                recover_fast=True,
                suppress_glints=True,
                suppress_stationary=True,
                multilight=True,
                short_residue=True,
                normalize_motion=True,
                recover_partial=True,
                temporal_recovery=True,
                glass_regions=panes,
            )
            _stream(cap, main, shadow, clock, output, start, event_evidence=event_evidence,
                    primary_masks=panes if primary_glints else None,
                    primary_background=primary_background)
            stats = main.stats.snapshot()
            if stats["captured"] != FRAMES:
                raise RuntimeError("incomplete pipeline capture")
            metadata = dict(
                frames=FRAMES,
                fps=FPS,
                processed_size=list(SIZE),
                source=fixture["source"],
                ranges=[["continuous", 0, FRAMES - 1]],
                stats=stats,
                failures=shadow.failures,
                model=model,
                lighting_samples=[],
                config_sha256=config_hash,
                offline_overrides={"scene_guard.allow_alignable": True} if allow_alignable else {},
                release=False,
                temporal_recovery=True,
            )
            if event_evidence:
                metadata["event_evidence"] = True
            if primary_recovery:
                metadata["primary_recovery"] = True
            if primary_glints:
                metadata["primary_glints"] = True
                metadata["native_scoring"] = "corroborated"
            if primary_background:
                metadata["primary_background"] = True
    _verified_clip(video, fixture)
    if hashlib.sha256(CONFIG.read_bytes()).hexdigest() != config_hash:
        raise ValueError("config changed during replay")
    # The completion file is only published after successful shutdown and verification.
    pending = output / "negfast.json.tmp"
    pending.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(output / "negfast.json")
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory for the stream logs"
    )
    parser.add_argument("--material-weights", type=Path, required=True)
    parser.add_argument("--event-evidence", action="store_true")
    parser.add_argument("--primary-recovery", action="store_true")
    parser.add_argument("--primary-glints", action="store_true")
    parser.add_argument("--primary-background", action="store_true")
    parser.add_argument(
        "--allow-alignable",
        action="store_true",
        help="Offline diagnostic only. Permit the guard's verified homography correction.",
    )
    args = parser.parse_args(argv)
    replay(args.video, args.output, args.material_weights, allow_alignable=args.allow_alignable,
           event_evidence=args.event_evidence, primary_recovery=args.primary_recovery,
           primary_glints=args.primary_glints, primary_background=args.primary_background)
    return 0


if __name__ == "__main__":
    with patch.dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"):
        raise SystemExit(main())
