"""Private PERF6 CUDA worker, launched only after the caller pins the child.

No model or numeric module is imported in the spawning process by this entry.
The camera process owns the output directory, clocks and (for office) slot.
"""
import gc
import json
import math
import os
import re
import time
import traceback
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter as now
from unittest.mock import patch


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def arguments(tag):
    parts = tag.split("_")
    require(re.fullmatch(r"[a-zA-Z0-9]+", parts[0]), "invalid trial name")
    if tag.startswith("post"):
        _, limit = parts
        case, threads = "B", 1
    else:
        _, case, threads, limit = parts
        require(case in ("A", "B"), "unknown office recording")
    require(int(threads) == 1 and int(limit) >= 0, "invalid replay settings")
    return dict(tag=tag, mode="live", kind="heldout-normal" + ("" if case == "A" else "-retry01"),
                variant="adjacent", case=case, threads=1, stride=1, limit=int(limit))


def _prepare(args, out, stack):
    import argus
    import cv2
    import torch
    import yaml
    from argus.core.pipeline import PipelineMode
    from argus.preprocessing.scene_profile import runtime_artifact_sha256
    from argus.validation.pipeline_video_eval import create_pipeline
    from lab_common import cam, digest, load, model, registry, scene, source, period_setup
    from fit_scales import check, counts as routes, tensor_hash
    import perf5_graph

    root = Path.cwd()
    require(Path(argus.__file__).resolve().is_relative_to(root), "not running isolated source")
    check()
    require(torch.cuda.is_available(), "CUDA missing on inference worker")
    video, sha = source(args["kind"])
    require(digest(video) == sha, "AI source hash mismatch")
    artifact = root / "scale-multi/model.pt"
    new_hash = runtime_artifact_sha256(artifact)
    old_hash = runtime_artifact_sha256(model)
    identity = load(root / "scale-identity.json")
    model_hash = digest(artifact)
    require(identity["runtime"] == new_hash and identity["model"] == model_hash
            and identity["calibration"] == digest(artifact.parent / "calibration.json"),
            "experimental package hash mismatch")
    require(new_hash and new_hash != old_hash and artifact.resolve().is_relative_to(root),
            "expected independent experimental artifact")
    version = "lab-scales-" + new_hash[:16]
    profile = registry / cam / scene
    ref_path = profile / "reference.jpg"
    ref_meta = load(profile / "metadata.json")["reference"]
    require(digest(ref_path) == ref_meta["sha256"], "reference hash mismatch")
    ref = cv2.imread(str(ref_path))
    require(ref is not None and ref.shape[:2] == (ref_meta["height"], ref_meta["width"]),
            "reference dimensions mismatch")
    cfg = yaml.safe_load((root / "configs/default.yaml").read_bytes())
    c = cfg["cameras"][0]
    c["camera_id"] = cam
    c["anomaly"]["inference_backend"] = "torch-cuda"
    c["scene_guard"]["profiles_dir"] = str(out / "ai_empty_profiles")
    cfg["storage"]["baselines_dir"] = str(out / "ai_empty_baselines")
    cfg_path = out / "ai-run.yaml"
    with cfg_path.open("x", encoding="utf8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True)
    report = dict(args=args, video=str(video), video_sha256=sha, version=version,
                  old_artifact=old_hash, experimental_artifact=new_hash, model_sha256=model_hash,
                  reference_file_sha256=ref_meta["sha256"], release_approved=False,
                  offline_reference_only=True, gpu=torch.cuda.get_device_name(), ai_pid=os.getpid(),
                  sampled=False, complete=False)
    pipe = create_pipeline(config_path=cfg_path, camera_id=cam, video_path=video,
                           model_path=artifact, model_version_id=version)
    stack.callback(pipe.shutdown)
    require(pipe.initialize(), "AI pipeline initialization failed")
    detector = pipe.get_anomaly_inference_handle()
    base = detector._base
    report.update(backend=pipe.get_anomaly_backend_status(), model_status=base.status.to_dict(),
                  scene_before=pipe.get_scene_guard_status(), pyramid=detector._pyramid_sizes,
                  overlap=detector._tile_overlap, threshold=detector.threshold)
    require(pipe._model_artifact_sha256 == new_hash and pipe.get_detector_status().model_loaded
            and report["backend"] == {"expected": "torch-cuda", "actual": "torch-cuda"},
            "failed to load experimental CUDA model")
    require(detector._pyramid_mode and list(detector._pyramid_sizes) == [512, 768, 1024]
            and detector._calibration_matches_topology() and base.is_calibrated,
            "not calibrated for the default pyramid")
    report["calibration_n"] = len(base._calibration_scores)
    report["scene_installed"] = pipe.set_scene_reference(
        ref, source="offline-lab:reference.jpg",
        metadata=dict(offline_evaluation=True, operator_approved=False,
                      model_version_id=version, model_artifact_sha256=new_hash))
    require(report["scene_installed"]["reference_available"], "reference not installed")
    pipe.set_mode(PipelineMode.ACTIVE)
    period_setup(pipe, args["kind"], report)
    pipe._persistent_change.enable_separation(ref)
    report["separation_release"] = load("adjacent-release.json")
    net = base._engine.model
    banks = load(root / "banks.json")
    require(net.bank_set == identity["bank_set"] == banks["sha256"], "wrong scale package")
    expected = [key for key, n in routes.items() for _ in range(n)]
    require(len(expected) == 28 and set(expected) == set(net.views), "wrong 28-view route")
    for key, inner in net.views.items():
        require(inner.memory_bank.is_cuda and
                tensor_hash(inner.memory_bank) == banks["banks"][key]["sha256"],
                "bad bank " + str(key))
    cv2.setNumThreads(1)
    require(pipe._fast_recovery is None, "AI process must not recover projectiles")
    pipe._fast_motion = None
    report["graph_validation"] = perf5_graph.install(net, ref)
    if not args["tag"].startswith("post"):
        import perf5_orb
        pipe._split_stage = {}
        report["slow_orb_checked"] = perf5_orb.install(pipe)
    trace = []

    def route(inputs, result, key):
        require(inputs[0].is_cuda and result.pred_score.is_cuda and result.anomaly_map.is_cuda,
                "CPU output on AI view")
        trace.append(key)

    for key, inner in net.views.items():
        hook = inner.register_forward_hook(lambda m, x, y, k=key: route(x, y, k))
        stack.callback(hook.remove)
    return report, video, cam, pipe, detector, trace, expected


def _start(control, report):
    import torch
    gc.collect()
    torch.cuda.synchronize()
    control.send(("ready", json.loads(json.dumps(report, default=str, allow_nan=False))))
    command, t0, m0, w0 = control.recv()
    require(command == "start" and all(math.isfinite(v) for v in (t0, m0, w0)),
            "invalid parent clock")
    return t0, m0, w0, time.process_time()


def _pressure(control, report, video, detector, trace, expected, log, stack):
    import av
    import torch
    container = stack.enter_context(av.open(str(video)))
    stream = container.streams.video[0]
    require(stream.codec_context.name == "mjpeg", "pressure source must be matched office footage")
    count = 0
    first = end = None
    t0, _, _, cpu0 = _start(control, report)
    for i, image in enumerate(container.decode(stream)):
        if control.poll():
            require(control.recv() == ("stop",), "invalid pressure termination")
            break
        frame = image.to_ndarray(format="bgr24")
        trace.clear()
        start = now() - t0
        prediction = detector.predict(frame)
        torch.cuda.synchronize()
        end = now() - t0
        require(trace == expected and not prediction.detection_failed, "pressure prediction failed")
        row = dict(i=i, start=start, end=end, views=len(trace), score=float(prediction.anomaly_score),
                   pid=os.getpid())
        log.write(json.dumps(row, allow_nan=False) + "\n")
        log.flush()
        if not count:
            first = start
        count += 1
    else:
        raise RuntimeError("office load ended before pressure stop")
    require(count > 0, "pressure run had no GPU inference")
    return dict(cuda_calls=count, cuda_views=count * len(expected), slow_frames=0, slow_alerts=0,
                first_start=first, last_end=end, cpu_s=time.process_time() - cpu0)


def _office(control, data, slot, report, cam, pipe, detector, trace, expected, log, stack):
    import torch
    from argus.capture.camera import FrameData
    from argus.core.frame_identity import FrameIdentity
    from argus.validation.pipeline_video_eval import _serialize_alert
    raw = detector.predict
    predlog = []

    def timed(*a, **kw):
        t = now()
        result = raw(*a, **kw)
        predlog.append([1000 * (now() - t), bool(result.detection_failed), float(result.anomaly_score)])
        return result

    stack.enter_context(patch.object(detector, "predict", timed))
    n = calls = notifications = 0
    previous_i = previous_ts = -1
    first = end = None
    t0, m0, w0, cpu0 = _start(control, report)
    while True:
        payload = data.recv()
        if payload is None:
            break
        i, ts = payload
        require(type(i) is int and i > previous_i and math.isfinite(ts) and ts > previous_ts and ts >= 0,
                "unordered office request")
        previous_i, previous_ts = i, ts
        trace.clear()
        predlog.clear()
        start = now() - t0
        arr = slot.read(i)
        require(arr.shape == (1080, 1920, 3) and arr.dtype.name == "uint8", "bad slow frame")
        ident = FrameIdentity(cam, "offline", "offline", None, i, w0 + ts, m0 + ts,
                              source_session_id="replay", source_epoch=1, source_frame_index=i)
        event = FrameData(frame=arr, camera_id=cam, timestamp=m0 + ts, frame_number=i,
                          resolution=(1920, 1080), identity=ident)
        alert = pipe.process_frame(event)
        torch.cuda.synchronize()
        end = now() - t0
        emitted = list(pipe._last_emitted_alerts or ([] if alert is None else [alert]))
        require(not pipe._last_detection_failed and not pipe.stats.frames_timeout,
                "failed or timed out AI frame")
        diag = pipe.get_diagnostics_buffer().get_recent(1)
        require(diag and diag[0].frame_number == i and "fail" not in str(pipe._last_frame_outcome_kind).lower(),
                "AI diagnostics missing or wrong frame")
        require(trace == expected * len(predlog) and not any(a[1] for a in predlog),
                "missing or failed 28-view AI call")
        alerts = [_serialize_alert(a, ts) for a in emitted]
        require(not any(a["detection_type"] == "projectile" for a in alerts),
                "projectile emitted on slow lane")
        item = dict(i=i, pts=ts, start=start, end=end, ms=1000 * (end - start), views=len(trace),
                    calls=predlog.copy(), alerts=alerts, usable=pipe.get_scene_guard_status()["usable"],
                    pid=os.getpid())
        record = json.dumps(item, default=str, allow_nan=False)
        log.write(record + "\n")
        log.flush()
        if not n:
            first = start
        n += 1
        calls += len(predlog)
        notifications += len(alerts)
        data.send(json.loads(record))
    require(calls > 0, "office replay had no GPU inference")
    return dict(cuda_calls=calls, cuda_views=calls * len(expected), slow_frames=n,
                slow_alerts=notifications, first_start=first, last_end=end,
                cpu_s=time.process_time() - cpu0)


def run(tag, control, data, slot):
    """Serve one replay using the parent's system-wide clocks and source index."""
    try:
        args = arguments(tag)
        out = Path.cwd() / tag
        require(out.is_dir() and out.resolve().parent == Path.cwd(), "need an isolated trial directory")
        pressure = tag.startswith("post")
        with ExitStack() as stack:
            report, video, cam, pipe, detector, trace, expected = _prepare(args, out, stack)
            path = out / ("gpu.jsonl" if pressure else "slow.jsonl")
            log = stack.enter_context(path.open("x", encoding="utf8"))
            if pressure:
                summary = _pressure(control, report, video, detector, trace, expected, log, stack)
            else:
                summary = _office(control, data, slot, report, cam, pipe, detector, trace, expected, log, stack)
            control.send(("done", summary))
    except BaseException:
        try:
            control.send(("error", traceback.format_exc()))
        except (OSError, EOFError):
            pass
        raise
    finally:
        if data is not None:
            data.close()
        control.close()
