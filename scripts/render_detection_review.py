"""Create local frame-exact review copies of the three Phase 1 recordings."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from argus.validation.replay_report import write_review
from argus.validation.replay_static import add_static
from argus.validation.replay_video import Overlay, sha256, verify_video

_CLIPS = {
    "fast": ("projectile", "快速目标"),
    "static": ("static_foreign", "静态异物"),
    "normal": ("negative", "正常场景"),
}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _check_reference_windows(archive, name, labels, fps):
    """Disallow silently dropping a difficult window from the diagnostic labels."""
    if name == "fast":
        reference = _read(archive / "fast-reference.json")
    else:
        reference = _read(archive / "small-objects/static.v3.summary.json")["events"]
    for n, (row, window) in enumerate(zip(reference, labels, strict=True), 1):
        start = round(window["start_sec"] * fps)
        end = round(window["end_sec"] * fps)
        if name == "fast":
            valid = row["passes"] and all(
                start <= p["start_frame"] <= p["end_frame"] <= end for p in row["passes"]
            )
        else:
            valid = row["start"] == start and row["end"] == end
        if not valid or row["id"] != n:
            raise ValueError(f"{name} reference does not match annotated window {n}")


def _metadata(archive, name, clip, digest, frames, fps):
    data = {}
    branches = ["fast", "static"] if name == "normal" else [name]
    for branch in branches:
        key = ("neg" if name == "normal" else "") + branch
        folder = archive if branch == "fast" else archive / "alignment"
        meta = _read(folder / f"{key}.done.json")
        if branch == "static":
            meta = meta["baseline"]
        stride = 1 if branch == "fast" else 6
        expected = {
            "clip_id": clip["id"],
            "video": clip["video"],
            "frames": frames,
            "nominal_fps": fps,
            "stride": stride,
            "samples": (frames + stride - 1) // stride,
            "source_sha256_prechecked": digest,
        }
        for field, value in expected.items():
            if meta[field] != value:
                raise ValueError(f"{key} archive and source differ for {field}")
        data[branch] = meta
    return data


def render(args, name):
    manifest = yaml.safe_load(args.manifest.read_text(encoding="utf8"))
    kind, title = _CLIPS[name]
    (clip,) = [c for c in manifest["clips"] if c["kind"] == kind]
    source = args.manifest.parent / clip["video"]
    fps = float(clip["expected_video"]["fps"])
    frames = clip["expected_video"]["frames"]
    alerts = args.video_eval_dir is not None
    dest = args.output_dir / f"{name}.mp4"
    if dest.resolve() == source.resolve():
        raise ValueError("The source must not be overwritten")
    if not args.assemble:
        verify_video(source, frames, fps)
    digest = sha256(source)
    overlay = Overlay(frames, fps, title, alerts=alerts)
    result = dict(
        id=name,
        title=title,
        video=dest.name,
        fps=fps,
        frames=frames,
        duration=frames / fps,
        clip_id=clip["id"],
        source_sha256=digest,
        mode="alert" if alerts else "candidate",
        improved=args.improved,
        metrics=[],
        cases=[],
        counts={},
    )
    draw = dict(add_box=overlay.box, add_caption=overlay.caption)
    if alerts:
        from argus.validation.replay_alerts import load_replay_alerts, summarize_alerts

        path = args.video_eval_dir / (clip["id"] + ".json")
        evidence = load_replay_alerts(
            path,
            source_sha256=digest,
            total_frames=frames,
            fps=fps,
            width=1920,
            height=1080,
            camera_id=clip.get("camera_id", manifest.get("default_camera_id")),
        )
        result.update(summarize_alerts(evidence, fps=fps, **draw))
        result["video_eval_sha256"] = sha256(path)
        for key in ("camera_id", "model_version_id", "model_identity"):
            result[key] = evidence[key]
    else:
        result["archive"] = _metadata(args.archive, name, clip, digest, frames, fps)
        if name != "normal":
            annotation = args.manifest.parent / clip["annotations"]
            _check_reference_windows(args.archive, name, _read(annotation)["positive_ranges"], fps)
            result["annotation_sha256"] = sha256(annotation)
        for branch in result["archive"]:
            if branch == "fast":
                from argus.validation.replay_fast import add_fast

                data = add_fast(
                    args.archive,
                    normal=name == "normal",
                    frames=frames,
                    fps=fps,
                    improved=args.improved,
                    **draw,
                )
            else:
                # Diagnostic ROI in the fixed reference of this particular recording.
                # Never used to mask detections or change the matching threshold.
                roi = None
                if clip["id"] == "neg_scene_001_30min_20260613_095718":
                    roi = (1618, 556, 1694, 654)
                    result["glass_roi_xyxy"] = list(roi)
                data = add_static(
                    args.archive,
                    normal=name == "normal",
                    frames=frames,
                    fps=fps,
                    width=1920,
                    height=1080,
                    glass_roi=roi,
                    improved=args.improved,
                    **draw,
                )
            result["metrics"].extend(data["metrics"])
            result["cases"].extend(data["cases"])
            result["counts"][branch] = data["counts"]
            if "unlabeled_cases" in data:
                result["unlabeled_cases"] = data["unlabeled_cases"]
        if name == "normal":
            result["cases"].sort(key=lambda c: not c["id"].startswith("N-S"))
        if name == "static":
            result["cases"].sort(key=lambda c: c["status"] == "hit")
    result["overlay_sha256"] = hashlib.sha256("".join(overlay.lines).encode("utf8")).hexdigest()
    sidecar = dest.with_suffix(".review.json")
    if args.assemble:
        previous = _read(sidecar)
        # Derived summaries may change without changing the video. Always regenerate them.
        for key in (
            "mode",
            "source_sha256",
            "clip_id",
            "frames",
            "fps",
            "overlay_sha256",
            "video_eval_sha256",
        ):
            if previous.get(key) != result.get(key):
                raise ValueError(f"{name} differs at {key}, re-render the clip")
        result["video_sha256"] = sha256(dest)
        if previous["video_sha256"] != result["video_sha256"]:
            raise ValueError(f"{name} video changed since rendering")
    else:
        print(name, result["counts"], "encoding", flush=True)
        overlay.encode(source, dest, digest, qsv=args.qsv)
        result["video_sha256"] = sha256(dest)
    tmp = sidecar.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    tmp.replace(sidecar)
    print("Verified", dest, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/regression/manifest.yaml"))
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--archive", type=Path)
    data.add_argument("--video-eval-dir", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--clip", choices=[*_CLIPS, "all"], default="all")
    parser.add_argument("--assemble", action="store_true")
    parser.add_argument(
        "--improved", action="store_true", help="Use the additional offline evidence"
    )
    parser.add_argument("--skip-highlights", action="store_true")
    parser.add_argument("--qsv", action="store_true", help="Use Intel Quick Sync for encoding only")
    args = parser.parse_args()
    if args.improved and not args.archive:
        parser.error("--improved requires --archive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.assemble and args.clip != "all":
        parser.error("--assemble requires all three clips")
    for path in args.output_dir.glob("*.review.json"):
        previous = _read(path)
        if previous.get("improved", False) != args.improved:
            parser.error("Use separate folders for the original and improved candidate runs")
        if previous["mode"] != ("candidate" if args.archive else "alert"):
            parser.error("Use separate output folders for final alerts and candidates")
    clips = [render(args, name) for name in (_CLIPS if args.clip == "all" else [args.clip])]
    if args.clip == "all":
        write_review(args.output_dir, clips, make_highlights=not args.skip_highlights)
        print("Review", args.output_dir / "index.html", flush=True)


if __name__ == "__main__":
    main()
