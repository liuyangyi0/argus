"""Opt-in CUDA graph replay for the isolated PERF5 four-bank PatchCore lab.

Call install once during single-threaded setup, before starting any replay.
The model must remain immutable and use the setup CUDA stream for inference.
Preprocessing, scale routing and per-view forward hooks stay outside the graph.
"""

from __future__ import annotations

import time
from contextlib import ExitStack, contextmanager
from threading import Lock
from types import FunctionType, MethodType
from weakref import ref as weakref

import numpy as np


class _DeviceIndices:
    """Keep PatchCore's batch indices on the bank device during capture only."""

    def __init__(self, torch, device):
        self._torch = torch
        self._device = device

    def __getattr__(self, name):
        return getattr(self._torch, name)

    def arange(self, *args, **kwargs):
        kwargs.setdefault("device", self._device)
        return self._torch.arange(*args, **kwargs)


@contextmanager
def _device_indices(torch, module):
    # Clone the scorer's globals for this instance. Changing torch.arange itself
    # would also change all unrelated model computations in the process.
    original = module.compute_anomaly_score.__func__
    if original.__globals__.get("torch") is not torch or "arange" not in original.__code__.co_names:
        raise ValueError("PERF5 requires the original PatchCore batch index scorer")
    proxy = _DeviceIndices(torch, module.memory_bank.device)
    scorer = FunctionType(
        original.__code__, dict(original.__globals__, torch=proxy),
        original.__name__, original.__defaults__, original.__closure__,
    )
    scorer.__kwdefaults__ = original.__kwdefaults__
    module.compute_anomaly_score = MethodType(scorer, module)
    try:
        yield
    finally:
        del module.compute_anomaly_score


class _Captured:
    def __init__(self, torch, module, example):
        self._torch = torch
        self._module = weakref(module)
        self._bank = module.memory_bank
        self._buffer = example.clone()
        self._lock = Lock()
        self._stream = torch.cuda.current_stream()
        self._graph = torch.cuda.CUDAGraph()
        work = torch.cuda.Stream()
        work.wait_stream(self._stream)
        with _device_indices(torch, module):
            with torch.cuda.stream(work):
                for _ in range(3):
                    module.forward(self._buffer)
            self._stream.wait_stream(work)
            torch.cuda.synchronize()
            with torch.cuda.graph(self._graph, stream=work):
                self._result = module.forward(self._buffer)
            torch.cuda.synchronize()

    def run(self, image):
        module = self._module()
        if module is None or module.training or module.memory_bank is not self._bank:
            raise RuntimeError("PERF5 needs the original immutable evaluation model")
        if (not image.is_cuda or image.device != self._bank.device
                or image.shape != self._buffer.shape or image.dtype != self._buffer.dtype):
            raise ValueError("PERF5 CUDA graph input differs from the captured input")
        if self._torch.cuda.current_stream(image.device) != self._stream:
            raise RuntimeError("PERF5 CUDA graphs require the setup stream")
        # A lock orders the host submissions. The common stream orders the
        # asynchronous copies and prevents a later call overwriting a live result.
        with self._lock, self._torch.inference_mode():
            self._buffer.copy_(image)
            self._graph.replay()
            return self._result._replace(
                pred_score=self._result.pred_score.clone(),
                anomaly_map=self._result.anomaly_map.clone(),
            )


def _verify(torch, key, replay, original, images):
    for image in images:
        actual = replay(image)
        expected = original(image)
        for field in ("pred_score", "anomaly_map"):
            value, reference = getattr(actual, field), getattr(expected, field)
            if (not value.is_cuda or value.device != image.device or reference.device != image.device
                    or value.dtype != reference.dtype or not torch.equal(value, reference)):
                raise RuntimeError(f"PERF5 {key} CUDA graph {field} differs from eager inference")


def _time_ms(torch, forward, a, b):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for image in (a, b, a, b, a, b):
        forward(image)
    torch.cuda.synchronize()
    return round((time.perf_counter() - start) * 1000 / 6, 3)


def install(net, ref):
    """Return mean [eager, graph] ms by view. Any failure aborts the installation."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("PERF5 graph replay requires CUDA")
    from argus.anomaly.patchcore_scales import GEOMETRY

    if (getattr(net, "argus_scale_contract", None) != "scale-banks-v1"
            or len(GEOMETRY) != 4 or len(net.views) != 4
            or set(net.views) != set(GEOMETRY.values())
            or len({id(view) for view in net.views.values()}) != 4):
        raise ValueError("PERF5 requires four distinct calibrated view modules")
    if (not isinstance(ref, np.ndarray) or ref.dtype != np.uint8 or ref.ndim != 3
            or ref.shape[2] != 3 or any(h > ref.shape[0] or w > ref.shape[1] for h, w in GEOMETRY)):
        raise ValueError("expected a full-size BGR reference")
    for module in net.views.values():
        if module.training or not module.memory_bank.is_cuda:
            raise RuntimeError("PERF5 requires CUDA banks in evaluation mode")
        if "forward" in vars(module) or "compute_anomaly_score" in vars(module):
            raise ValueError("PERF5 requires unmodified PatchCore methods")

    stats = {}
    with torch.inference_mode(), ExitStack() as rollback:
        for (h, w), key in GEOMETRY.items():
            module = net.views[key]
            device = module.memory_bank.device
            with torch.cuda.device(device):
                images = []
                for rgb in (ref[:h, :w, ::-1], ref[-h:, -w:, ::-1][::-1]):
                    raw = net.prepare_rgb(np.ascontiguousarray(rgb))[None].to(device)
                    image = net.pre_processor(raw)
                    if not image.is_cuda or image.device != device:
                        raise RuntimeError("PERF5 preprocessing moved input off the bank device")
                    images.append(image)
                a, b = images
                original = module.forward
                captured = _Captured(torch, module, a)
                _verify(torch, key, captured.run, original, (a, b, a))
                stats[key] = [_time_ms(torch, fn, a, b) for fn in (original, captured.run)]
                module.forward = captured.run
                rollback.callback(delattr, module, "forward")
                _verify(torch, key, module.forward, original, (b, a))
        rollback.pop_all()
    return stats
