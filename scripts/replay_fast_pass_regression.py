"""Re-run the frozen 34 bursts and enforce the original 23 on-time location hits.

Run in a dedicated process. The offline clock replaces both process clocks. This
uses the development clip and its first frame, not a release scene or a GPU gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import cv2

from argus.alerts.event_evidence import serialize, with_support
from argus.capture.camera import FrameData
from argus.core.pipeline import PipelineMode
from argus.prefilter.glass_regions import GlassRegions
from argus.prefilter.lighting_history import LightingHistory
from argus.prefilter.pane_detection import consensus, find_glass_candidates
from argus.validation.lighting_replay import prime_video_lighting
from argus.validation.pipeline_video_eval import VirtualVideoClock, create_pipeline

if __package__:
    from .check_fast_pass_regression import FIXTURE, check_replay
else:
    from check_fast_pass_regression import FIXTURE, check_replay


def _verified_clip(video, fixture):
    with video.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != fixture["source"]:
            raise ValueError("wrong regression video SHA-256")


def _events(alarms, index):
    if any(alarm.frame_number != index for alarm in alarms):
        raise ValueError(f"stale alert at frame {index}")
    return {"i": index, "alerts": [serialize(a) for a in alarms]}


def _with_support(alerts, index, size):
    return with_support(alerts, index, size, serializer=serialize)


class ResizedCapture:
    """Resize the actual image, including reference and history, before any detector runs."""

    def __init__(self, capture, height):
        if height <= 0 or height % 9:
            raise ValueError("height must give an exact 16:9 frame")
        self.capture = capture
        self.size = (height * 16 // 9, height)

    def get(self, key):
        return self.capture.get(key)

    def set(self, key, value):
        return self.capture.set(key, value)

    def read(self):
        ok, frame = self.capture.read()
        if ok and frame.shape[1::-1] != self.size:
            mode = cv2.INTER_AREA if frame.shape[0] > self.size[1] else cv2.INTER_LINEAR
            frame = cv2.resize(frame, self.size, interpolation=mode)
        return ok, frame


def _startup_map(cap, fps, *, material_model=None, refine_material=False):
    samples = []
    for index in (0, round(fps / 2), round(fps)):
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
            raise ValueError("cannot seek glass calibration sample")
        ok, frame = cap.read()
        if not ok or cap.get(cv2.CAP_PROP_POS_FRAMES) != index + 1:
            raise ValueError("missing glass calibration sample")
        if material_model is None:
            samples.append(find_glass_candidates(frame))
        else:
            samples.append(material_model.glass(frame))
    if material_model is not None:
        from argus.prefilter.dms_material import majority_glass, refine_glass
        from argus.prefilter.material_mask import MaterialGlassMask

        coarse = majority_glass(samples)
        mask = refine_glass(coarse, frame) if refine_material else coarse
        return MaterialGlassMask("validation_camera_01", mask, coarse_mask=coarse)
    regions = consensus("validation_camera_01", cap.size, samples)
    if regions is None:
        raise ValueError("no stable panes for this glass-specific replay")
    return regions


def replay(
    video: Path,
    output: Path,
    config: Path,
    *,
    stationary=True,
    multilight=False,
    short_residue=False,
    height=1080,
    normalize_motion=False,
    recover_partial=False,
    temporal_recovery=False,
    active_warmup=False,
    allow_alignable=False,
    glass_regions=None,
    auto_glass=False,
    material_weights: Path | None = None,
    refine_material=False,
    event_evidence=False,
    primary_recovery=False,
    primary_glints=False,
    primary_background=False,
    prime_primary_background=False,
):
    if prime_primary_background and not (multilight and primary_background):
        raise ValueError("primary pre-roll requires multilight and primary background review")
    if primary_background and not primary_glints:
        raise ValueError("background review requires primary glass review")
    if primary_glints:
        if not primary_recovery or not refine_material:
            raise ValueError("primary glint review requires recovery and refined material masks")
        event_evidence = True
    if refine_material and material_weights is None:
        raise ValueError("boundary refinement requires a material model")
    if sum((auto_glass, glass_regions is not None, material_weights is not None)) > 1:
        raise ValueError("choose one glass source: reviewed, geometric or material model")
    fixture = json.loads(FIXTURE.read_bytes())
    _verified_clip(video, fixture)
    fps = fixture["fps"]
    ranges = fixture["ranges"]
    options = dict(config_path=config, camera_id="c", model_path=None, video_path=video)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    clock = VirtualVideoClock()
    output.mkdir(parents=True, exist_ok=False)
    with ExitStack() as resources:
        cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        resources.callback(cap.release)
        cap = ResizedCapture(cap, height)
        ok, ref = cap.read()
        if (
            not ok
            or cap.get(cv2.CAP_PROP_FPS) != fps
            or cap.get(cv2.CAP_PROP_FRAME_COUNT) != fixture["frames"]
        ):
            raise ValueError("cannot decode the complete regression clip at its recorded FPS")
        material_info = None
        if material_weights is not None:
            from argus.prefilter.dms_material import DMSMaterialSegmenter, GLASS_CLASS

            model = DMSMaterialSegmenter(material_weights)
            glass_regions = _startup_map(
                cap, fps, material_model=model, refine_material=refine_material
            )
            material_info = dict(
                model="DMS46_v1",
                weights_sha256=model.sha256,
                label=GLASS_CLASS,
                frames=[0, round(fps / 2), round(fps)],
                mask="startup-glass.png",
                refined=refine_material,
            )
            del model
            if not cv2.imwrite(
                str(output / material_info["mask"]), glass_regions.mask.astype("uint8") * 255
            ):
                raise OSError("cannot save startup glass mask")
            if refine_material and not cv2.imwrite(
                str(output / "coarse.png"), glass_regions.coarse_mask.astype("uint8") * 255
            ):
                raise OSError("cannot save coarse glass mask")
        elif auto_glass:
            glass_regions = _startup_map(cap, fps)
        main = create_pipeline(**options)
        resources.callback(main.shutdown)
        peer = create_pipeline(**options)
        resources.callback(peer.shutdown)
        if allow_alignable:
            for pipeline in (main, peer):
                pipeline.camera_config.scene_guard.allow_alignable = True
        resources.enter_context(patch("time.monotonic", clock.monotonic))
        resources.enter_context(patch("time.time", clock.time))
        if not main.initialize():
            raise RuntimeError("diagnostic pipeline initialization failed")
        if normalize_motion:
            main._fast_motion.enable_scale_normalization()
        if primary_recovery:
            main.enable_fast_recovery()
        shadow = main.attach_glass_alert_shadow(
            peer,
            recover_fast=True,
            suppress_glints=True,
            suppress_stationary=stationary,
            multilight=multilight,
            short_residue=short_residue,
            normalize_motion=normalize_motion,
            recover_partial=recover_partial,
            temporal_recovery=temporal_recovery,
            glass_regions=glass_regions,
        )
        main.set_scene_reference(
            ref,
            source="offline_evaluation",
            profile_id=None,
            metadata=dict(
                offline_evaluation=True,
                mode="source_video_frame",
                frame_index=0,
                model_version_id=None,
            ),
        )

        if primary_glints:
            main.enable_primary_glint_review(
                glass_regions.mask, glass_regions.coarse_mask, background=primary_background,
            )

        def stream(lane):
            return resources.enter_context(
                (output / f"fast-{lane}.jsonl").open("x", encoding="utf8")
            )

        old, new, diagnostics = map(stream, ("old", "new", "diagnostics"))
        evidence = stream("events") if event_evidence else None
        if evidence is not None:
            main.enable_event_evidence()
        count = 0
        lighting_samples = {}
        primary_samples = {}
        for name, start, stop in ranges:
            seed = None
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
                raise ValueError(f"video seek failed at {start}")
            clock.set(start / fps)
            # Opt-in control: let the normal exposure guard run on the real
            # warmup frames instead of switching modes on the first burst.
            if active_warmup and name == "warmup" and main.mode != PipelineMode.ACTIVE:
                main.set_mode(PipelineMode.ACTIVE)
            if name != "warmup":
                if main.mode != PipelineMode.ACTIVE:
                    main.set_mode(PipelineMode.ACTIVE)
                main._fast_motion.reset()
                # Each burst starts after a seek. A stationary appearance
                # track must not age over skipped seconds of unseen video.
                main._physics_tracker.reset()
                if main._persistent_change is not None:
                    main._persistent_change.reset_tracks()
                if multilight:
                    if prime_primary_background:
                        seed = LightingHistory()
                    lighting_samples[name] = prime_video_lighting(
                        cap, main, shadow, start, fps, primary=seed,
                    )
            for i in range(start, stop + 1):
                ok, frame = cap.read()
                if not ok or cap.get(cv2.CAP_PROP_POS_FRAMES) != i + 1:
                    raise ValueError(f"missing source frame {i}")
                clock.set(i / fps)
                main.process_frame(
                    FrameData(frame, "c", i / fps, i, (frame.shape[1], frame.shape[0]))
                )
                diag = main.get_diagnostics_buffer().get_recent(1)[0].to_dict()
                if diag.get("frame_number") != i or shadow.failures:
                    raise RuntimeError(f"invalid diagnostics at {i}, shadow {shadow.state}")
                fast = next((s for s in diag["stages"] if s["stage_name"] == "fast_motion"), {})
                if seed is not None:
                    # A seek resets the detector. Its first frame has no observations
                    # and clears temporal state. Seed only past photometry afterwards.
                    gate = main._primary_glints
                    if (
                        gate is None or gate.background is None
                        or gate.reference is not main._scene_guard_reference_frame
                        or gate.last is not None or fast.get("metadata", {}).get("candidates") != 0
                        or len(seed.times) < 3 or max(seed.times) >= i / fps
                    ):
                        raise RuntimeError(f"invalid primary lighting pre-roll at {i}")
                    gate.background.lighting = seed
                    primary_samples[name] = [round(t * fps) for t in seed.times]
                    seed = None
                record = dict(
                    i=i,
                    part=name,
                    scene=main.get_scene_guard_status().get("state"),
                    outcome=main._last_frame_outcome_kind.value,
                    reason=fast.get("skip_reason"),
                    fast=fast.get("metadata"),
                    alignment=diag.get("alignment_shift_px"),
                    shadow=shadow.state,
                    glints=shadow.glint_rejections,
                    static_extra=len(shadow.proposals),
                    motion_extra=len(shadow.fast_paths),
                    recovery_paths=[
                        p
                        for p in shadow.fast_paths
                        if p.get("shadow_origin") == "temporal_three_points"
                    ],
                    region_decisions=shadow.region_decisions,
                )
                if prime_primary_background and name != "warmup":
                    record["primary_background_samples"] = len(
                        main._primary_glints.background.lighting.times
                    )
                print(json.dumps(record, allow_nan=False), file=diagnostics)
                if evidence is not None:
                    paired = main.event_evidence(i)
                    if paired["shadow"] is None:
                        raise RuntimeError(f"incomplete event comparison at {i}")
                    print(json.dumps(paired, allow_nan=False), file=evidence)
                if name != "warmup":
                    print(
                        json.dumps(_events(main._last_emitted_alerts, i), allow_nan=False), file=old
                    )
                    print(
                        json.dumps(_with_support(shadow.alerts, i, cap.size), allow_nan=False),
                        file=new,
                    )
                count += 1
            for handle in (old, new, diagnostics):
                handle.flush()
            print("burst", name, "frames", count, flush=True)
        meta = dict(
            frames=count,
            source=fixture["source"],
            ranges=ranges,
            config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
            stats=main.stats.snapshot(),
            failures=shadow.failures,
            release=False,
            stationary=stationary,
            processed_size=cap.size,
            reset_physics_on_seek=True,
            event_evidence=event_evidence,
            primary_recovery=getattr(main, "_fast_recovery", None) is not None,
            primary_glints=primary_glints,
            primary_background=primary_background,
            primary_lighting_samples=primary_samples,
            normalize_motion=normalize_motion,
            recover_partial=recover_partial,
            temporal_recovery=temporal_recovery,
            active_warmup=active_warmup,
            offline_overrides={"scene_guard.allow_alignable": True} if allow_alignable else {},
            glass_regions=glass_regions.model_dump(mode="json") if glass_regions else None,
            auto_glass=auto_glass,
            material_segmentation=material_info,
            multilight=multilight,
            short_residue=short_residue,
            lighting_samples=lighting_samples,
            model=main.get_detector_status().mode,
        )
    _verified_clip(video, fixture)
    (output / "fast.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    result = check_replay(output)
    if primary_glints:
        primary_result = check_replay(output, primary=True)
        result["primary"] = primary_result
        result["passed"] = result["passed"] and primary_result["passed"]
    (output / "regression.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("video", type=Path)
    cli.add_argument("output", type=Path, help="New directory for the paired logs and gate result")
    cli.add_argument(
        "--merge-projectiles",
        action="store_true",
        help="Also group shadow reports in incidents/ and enforce all 34 on-time location hits",
    )
    cli.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    cli.add_argument("--multilight", action="store_true")
    cli.add_argument("--primary-recovery", action="store_true",
                     help="Grade weak three-point candidates on the primary lane")
    cli.add_argument("--event-evidence", action="store_true",
                     help="Write paired multi-frame decisions to fast-events.jsonl")
    cli.add_argument("--primary-glints", action="store_true",
                     help="Review native single-point glints before primary delivery")
    cli.add_argument("--primary-background", action="store_true",
                     help="Check registered lighting history and slow native pairs")
    cli.add_argument("--prime-primary-background", action="store_true",
                     help="Pre-roll the primary lighting history before each scored burst")
    cli.add_argument(
        "--allow-alignable",
        action="store_true",
        help="Offline diagnostic only. Permit the guard's verified homography correction.",
    )
    cli.add_argument(
        "--active-warmup", action="store_true", help="Enter active mode before the 90 warmup frames"
    )
    cli.add_argument(
        "--temporal-recovery", action="store_true", help="Review short-term foreground tracks"
    )
    cli.add_argument("--short-residue", action="store_true")
    cli.add_argument("--height", type=int, choices=(540, 720, 1080, 1440, 2160), default=1080)
    cli.add_argument("--normalize-motion", action="store_true")
    cli.add_argument(
        "--recover-partial",
        action="store_true",
        help="Try stricter-direction fallback for partial observations",
    )
    surfaces = cli.add_mutually_exclusive_group()
    cli.add_argument(
        "--refine-material", action="store_true", help="Refine DMS boundaries with local GrabCut"
    )
    surfaces.add_argument(
        "--material-weights",
        type=Path,
        help="Use a local Apple DMS46_v1.pt model instead of cabinet geometry",
    )
    surfaces.add_argument(
        "--glass-regions", type=Path, help="Glass polygons for validation_camera_01"
    )
    surfaces.add_argument(
        "--auto-glass",
        action="store_true",
        help="Use the first second of the clip to propose panes",
    )
    cli.add_argument(
        "--baseline", action="store_true", help="Only use the earlier repeated-glint filter"
    )
    args = cli.parse_args()
    if args.baseline and (args.multilight or args.short_residue):
        cli.error("--baseline cannot be combined with additional filters")
    result = replay(
        args.video,
        args.output,
        args.config,
        stationary=not args.baseline,
        multilight=args.multilight,
        short_residue=args.short_residue,
        height=args.height,
        normalize_motion=args.normalize_motion,
        recover_partial=args.recover_partial,
        temporal_recovery=args.temporal_recovery,
        active_warmup=args.active_warmup,
        allow_alignable=args.allow_alignable,
        auto_glass=args.auto_glass,
        material_weights=args.material_weights,
        refine_material=args.refine_material,
        event_evidence=args.event_evidence or args.primary_recovery,
        primary_recovery=args.primary_recovery,
        primary_glints=args.primary_glints,
        primary_background=args.primary_background,
        prime_primary_background=args.prime_primary_background,
        glass_regions=GlassRegions.load(args.glass_regions, camera_id="validation_camera_01")
        if args.glass_regions
        else None,
    )
    print(
        "On time",
        len(result["retained"]),
        "/",
        result["required"],
        "lost",
        result["lost"],
        "late",
        result["late"],
    )
    if "primary" in result:
        primary = result["primary"]
        print("Primary on time", len(primary["retained"]), "/", primary["required"],
              "lost", primary["lost"], "late", primary["late"])
    if args.merge_projectiles:
        if __package__:
            from .group_projectile_alerts import group_replay
        else:
            from group_projectile_alerts import group_replay

        comparison = group_replay(args.output, args.output / "incidents")
        gate = comparison["after_gate"]
        print(
            "Grouped on time",
            len(gate["retained"]),
            "/",
            gate["required"],
            "lost",
            gate["lost"],
            "late",
            gate["late"],
            "first IDs preserved",
            comparison["preserved_first_ids"],
        )
        return 0 if comparison["passed"] and result["passed"] else 1
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
