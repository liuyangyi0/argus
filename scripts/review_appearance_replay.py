"""Compare the same graded shadow stream with and without appearance review.

Run after replay_normal_stream or replay_fast_pass_regression. Writes a new
trace, every decision and the two projectile-grouped results. Input files
remain untouched. This is an offline comparison, not an alert dispatcher.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import yaml

from argus.validation.appearance_review import review
from argus.validation.material_review import MaterialReview
from argus.validation.static_history import StaticHistory

if __package__:
    from .check_all_pass_regression import check_all_replay
    from .check_fast_pass_regression import FIXTURE, _require
    from .group_projectile_alerts import _continuous, group_replay
    from .replay_fast_pass_regression import _verified_clip
else:
    from check_all_pass_regression import check_all_replay
    from check_fast_pass_regression import FIXTURE, _require
    from group_projectile_alerts import _continuous, group_replay
    from replay_fast_pass_regression import _verified_clip


def _registered(frame, reference, diag, max_shift):
    """Reconstruct the unmasked, registered comparison image from the source."""
    if diag["outcome"] == "blocked":
        return None
    shape = frame.shape[:2]
    if diag["scene"] == "alignable":
        _require(diag.get("normalized") is True, "missing scene normalization")
        matrix = np.asarray(diag.get("homography"), dtype=np.float64)
        _require(
            matrix.shape == (3, 3)
            and np.isfinite(matrix).all()
            and np.linalg.matrix_rank(matrix) == 3,
            "invalid scene homography",
        )
        frame = cv2.warpPerspective(frame, matrix, shape[::-1], borderMode=cv2.BORDER_REPLICATE)
        valid = cv2.warpPerspective(
            np.full(shape, 255, np.uint8), matrix, shape[::-1], flags=cv2.INTER_NEAREST
        )
        frame[valid == 0] = reference[valid == 0]
    else:
        _require(diag["scene"] == "stable" and not diag.get("normalized"), "unknown scene")
    dx, dy = diag["alignment"]
    _require(math.isfinite(dx) and math.isfinite(dy), "invalid shift")
    if max(abs(dx), abs(dy)) <= max_shift and (dx or dy):
        frame = cv2.warpAffine(
            frame,
            np.float64([[1, 0, -dx], [0, 1, -dy]]),
            shape[::-1],
            borderMode=cv2.BORDER_REPLICATE,
        )
    return frame


def _load_mask(path, regions):
    img = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    _require(
        img is not None and list(img.shape[::-1]) == regions["reference_size"],
        "mask geometry mismatch",
    )
    mask = img > 0
    _require(
        hashlib.sha256(mask.tobytes()).hexdigest() == regions["mask_sha256"],
        "material mask mismatch",
    )
    return mask


def _pairs(diags, records, meta, normal):
    if normal:
        yield from _continuous(meta, diags, records)
    else:
        active = (d for d in diags if d["part"] != "warmup")
        for d, row in zip(active, records, strict=True):
            _require(d["i"] == row["i"], "positive replay sequence mismatch")
            yield d, row


def _compare(
    video,
    source,
    dest,
    config,
    mask,
    normal,
    *,
    static_history=False,
    material_routing=False,
    coarse_mask=None,
):
    _require(not (static_history and material_routing), "select one comparison baseline")
    prefix = "negfast" if normal else "fast"
    meta_path = source / f"{prefix}.json"
    meta = json.loads(meta_path.read_bytes())
    _require(
        not meta.get("merge_projectiles") and not meta.get("appearance_review"),
        "use an unfiltered, ungrouped replay",
    )
    _require(
        meta["model"] in ("ssim_fallback", "local SSIM / YOLO CPU"),
        "this experiment needs SSIM fallback evidence",
    )
    _verified_clip(video, meta)
    _require(
        hashlib.sha256(config.read_bytes()).hexdigest() == meta["config_sha256"], "config mismatch"
    )
    cfg = next(c for c in yaml.safe_load(config.read_bytes())["cameras"] if c["camera_id"] == "c")
    threshold = float(cfg["anomaly"]["threshold"])
    _require(0 < threshold <= 1, "invalid SSIM threshold")
    regions = (
        json.loads((source / "model.json").read_bytes())["regions"]
        if normal
        else meta["glass_regions"]
    )
    glass = _load_mask(mask if mask else source / "startup-glass.png", regions)
    if material_routing:
        coarse_path = coarse_mask or source / "coarse.png"
        coarse = _load_mask(coarse_path, dict(regions, mask_sha256=regions["coarse_mask_sha256"]))
    if not normal:
        _require(check_all_replay(source)["passed"], "initial 34-pass regression failed")
    frames = 54000 if normal else json.loads(FIXTURE.read_bytes())["frames"]
    dest.mkdir(parents=True, exist_ok=False)
    filtered = dest / "filtered"
    filtered.mkdir()
    baseline = dest / "baseline" if static_history or material_routing else source
    if static_history or material_routing:
        baseline.mkdir()
    diagnostics = source / f"{prefix}-diagnostics.jsonl"
    events = source / f"{prefix}-new.jsonl"
    count = 0
    reasons = Counter()
    with ExitStack() as stack:
        cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        stack.callback(cap.release)
        _require(
            cap.get(cv2.CAP_PROP_FRAME_COUNT) == frames and cap.get(cv2.CAP_PROP_FPS) == 30,
            "video geometry mismatch",
        )
        ok, reference = cap.read()
        _require(ok and reference.shape[:2] == glass.shape, "missing reference or wrong scale")
        stream = stack.enter_context(diagnostics.open(encoding="utf8"))
        src = stack.enter_context(events.open(encoding="utf8"))
        dst = stack.enter_context((filtered / events.name).open("x", encoding="utf8"))
        audit = stack.enter_context((dest / "decisions.jsonl").open("x", encoding="utf8"))
        history = StaticHistory(reference, glass) if static_history or material_routing else None
        router = (
            MaterialReview(reference, glass, coarse, ssim_threshold=threshold)
            if material_routing
            else None
        )
        if history is not None:
            base_out = stack.enter_context((baseline / events.name).open("x", encoding="utf8"))
        prev = -1
        for diag, row in _pairs(map(json.loads, stream), map(json.loads, src), meta, normal):
            i = row["i"]
            if i == 0:
                frame = reference
            else:
                if not normal and prev + 1 != i:
                    _require(cap.set(cv2.CAP_PROP_POS_FRAMES, i), "missing burst")
                ok, frame = cap.read()
            _require(
                ok and cap.get(cv2.CAP_PROP_POS_FRAMES) == i + 1 and frame.shape == reference.shape,
                f"missing frame {i}",
            )
            aligned = None
            if history is not None:
                if i != prev + 1:
                    history.reset()
                    if router is not None:
                        router.reset()
                if history.needs_sample(i / 30) or row["alerts"]:
                    aligned = _registered(frame, reference, diag, cfg["alignment"]["max_shift_px"])
                elif diag["outcome"] != "blocked":
                    # No sample or alert. The history only advances its clock.
                    aligned = frame
            kept = []
            for alert in row["alerts"]:
                _require(alert["camera_id"] == cfg["camera_id"], "wrong camera")
                if aligned is None:
                    aligned = _registered(frame, reference, diag, cfg["alignment"]["max_shift_px"])
                outcome = review(alert, aligned, reference, glass, ssim_threshold=threshold)
                if outcome["keep"]:
                    kept.append(alert)
                else:
                    _require(
                        alert["type"] in ("anomaly", "persistent_change"),
                        "independent channel changed",
                    )
                if history is None:
                    reasons[outcome["reason"]] += 1
                    print(
                        json.dumps(dict(i=i, alert=alert, **outcome), allow_nan=False), file=audit
                    )
            if history is not None:
                if router is None:
                    print(json.dumps(dict(i=i, alerts=kept), allow_nan=False), file=base_out)
                decisions = history.step(i, i / 30, aligned, kept)
                final = []
                for alert, outcome in zip(kept, decisions, strict=True):
                    if outcome["keep"]:
                        final.append(alert)
                    else:
                        _require(
                            alert["type"] == "persistent_change"
                            and alert["objects"][0]["class_name"] == "static_foreign",
                            "non-static or independent safety alert changed",
                        )
                    if router is None:
                        reasons[outcome["reason"]] += 1
                        print(
                            json.dumps(dict(i=i, alert=alert, **outcome), allow_nan=False),
                            file=audit,
                        )
                kept = final
            if router is not None:
                # Independent baseline from the same unfiltered observations.
                print(json.dumps(dict(i=i, alerts=kept), allow_nan=False), file=base_out)
                routed = router.step(
                    i,
                    i / 30,
                    aligned,
                    row["alerts"],
                    fast_candidates=(diag.get("fast") or {}).get("review_candidates"),
                    glints=diag.get("glints"),
                )
                pairs = list(zip(row["alerts"], routed, strict=True))
                _require([a for a, d in pairs if d["baseline_keep"]] == kept, "baseline drift")
                kept = []
                for alert, outcome in pairs:
                    _require(
                        outcome["routes"]
                        and (
                            outcome["keep"] == outcome["baseline_keep"]
                            or (alert["type"] == "projectile" and not outcome["keep"])
                        ),
                        "non-projectile decision changed or missing route",
                    )
                    if outcome["keep"]:
                        kept.append(alert)
                    reasons[outcome["reason"]] += 1
                    print(
                        json.dumps(dict(i=i, alert=alert, **outcome), allow_nan=False), file=audit
                    )
            print(json.dumps(dict(i=i, alerts=kept), allow_nan=False), file=dst)
            prev = i
            count += 1
            if count % 3000 == 0:
                print("processed", count, "frames", flush=True)
        if normal:
            _require(count == frames and not cap.grab(), "incomplete normal stream")
    _verified_clip(video, meta)
    meta["appearance_review"] = dict(threshold=threshold, source_log=str(events.resolve()))
    for folder in [baseline, filtered] if static_history or material_routing else [filtered]:
        shutil.copyfile(diagnostics, folder / diagnostics.name)
        shutil.copyfile(
            mask if mask else source / "startup-glass.png", folder / "startup-glass.png"
        )
        meta["static_history"] = material_routing or (static_history and folder == filtered)
        if material_routing:
            meta["material_routing"] = folder == filtered
            shutil.copyfile(coarse_path, folder / "coarse.png")
        (folder / meta_path.name).write_text(json.dumps(meta, indent=2), encoding="utf8")
    before = group_replay(baseline, dest / "before", normal=normal)
    after = group_replay(filtered, dest / "after", normal=normal)
    _require(before["merged"] == after["merged"], "projectile grouping changed")
    if not normal:
        _require(
            before["passed"]
            and after["passed"]
            and before["after_gate"]["passes"] == after["after_gate"]["passes"],
            "a first report was lost or changed",
        )
    report = dict(
        static_history=static_history,
        material_routing=material_routing,
        frames=count,
        reasons=reasons,
        before=before["after"],
        after=after["after"],
        sha256=meta["source"],
        config=meta["config_sha256"],
        offline_overrides=meta.get("offline_overrides", {}),
    )
    if normal:
        report.update(
            unblocked=after["unblocked_frames"],
            hourly_before=before["fp_per_hour"]["after"],
            hourly_after=after["fp_per_hour"]["after"],
        )
    else:
        report["retained"] = after["after_gate"]["retained"]
    (dest / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--normal", action="store_true")
    parser.add_argument(
        "--material-routing",
        action="store_true",
        help="Compare the previous static history baseline to unified material routing.",
    )
    parser.add_argument(
        "--coarse-mask", type=Path, help="Original DMS vote, before boundary refinement"
    )
    parser.add_argument(
        "--static-history",
        action="store_true",
        help="Use the previous appearance review as the baseline and compare history decisions.",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--mask", type=Path, help="Previously saved mask with the recorded SHA-256")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    print(
        _compare(
            args.video,
            args.source,
            args.output,
            args.config,
            args.mask,
            args.normal,
            static_history=args.static_history,
            material_routing=args.material_routing,
            coarse_mask=args.coarse_mask,
        )
    )


if __name__ == "__main__":
    main()
