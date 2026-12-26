"""Exercise the offline graph install transaction without loading PyTorch."""

import sys
from collections import namedtuple
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import perf5_graph

torch = None
_GEOMETRY = {(1, 1): "a", (2, 2): "b", (3, 3): "c", (3, 4): "d"}
_Result = namedtuple("_Result", ["pred_score", "anomaly_map"])


class _Tensor:
    def __init__(self, data, device="cuda:1"):
        self.data = np.array(data)
        self.device = device
        self.is_cuda = device.startswith("cuda:")
        self.shape = self.data.shape
        self.dtype = self.data.dtype

    def clone(self):
        return _Tensor(self.data, self.device)

    def __getitem__(self, index):
        return _Tensor(self.data[index], self.device)

    def to(self, device):
        return _Tensor(self.data, device)

    def copy_(self, value):
        np.copyto(self.data, value.data)


class _Stream:
    def wait_stream(self, other):
        assert self is not other


class _Cuda:
    Stream = _Stream
    CUDAGraph = SimpleNamespace
    is_available = staticmethod(lambda: True)
    synchronize = staticmethod(lambda: None)

    def __init__(self):
        self.current = _Stream()
        self.active = None
        self.index_devices = []
        self.fail_at = None

    def current_stream(self, device=None):
        return self.current

    @contextmanager
    def device(self, device):
        assert device == "cuda:1"
        yield

    @contextmanager
    def stream(self, stream):
        previous, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = previous

    @contextmanager
    def graph(self, graph, stream):
        assert self.active is None
        self.active = graph
        try:
            with self.stream(stream):
                yield
        finally:
            self.active = None


class _View:
    training = False

    def __init__(self, key):
        self.key = key
        self.memory_bank = _Tensor([1.0])
        self.replays = 0

    def compute_anomaly_score(self):
        torch.arange(1)
        torch.arange(1, device="cpu")

    def forward(self, image):
        self.compute_anomaly_score()
        cuda = torch.cuda
        result = _Result(_Tensor(0), image.clone())

        def update():
            result.pred_score.data[...] = image.data.sum()
            result.anomaly_map.copy_(image)

        def replay():
            self.replays += 1
            update()
            if cuda.fail_at == (self.key, self.replays, "score"):
                result.pred_score.data[...] += 1
            if cuda.fail_at == (self.key, self.replays, "map"):
                result.anomaly_map.data[...] += 1

        if cuda.active:
            if cuda.fail_at == (self.key, "capture"):
                raise RuntimeError("capture failed")
            cuda.active.replay = replay
        update()
        return result


@pytest.fixture
def lab(monkeypatch):
    cuda = _Cuda()
    backend = SimpleNamespace(
        cuda=cuda, inference_mode=nullcontext,
        arange=lambda n, device=None: cuda.index_devices.append(device),
        equal=lambda a, b: np.array_equal(a.data, b.data),
    )
    monkeypatch.setitem(sys.modules, "torch", backend)
    monkeypatch.setitem(globals(), "torch", backend)
    monkeypatch.setitem(
        sys.modules, "argus.anomaly.patchcore_scales", SimpleNamespace(GEOMETRY=_GEOMETRY),
    )
    net = SimpleNamespace(
        views={k: _View(k) for k in _GEOMETRY.values()},
        argus_scale_contract="scale-banks-v1",
        prepare_rgb=lambda image: _Tensor(image, "cpu"),
        pre_processor=lambda image: image,
    )
    ref = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    yield net, ref
    assert cuda.active is None
    assert all("compute_anomaly_score" not in vars(v) for v in net.views.values())


def test_graph_reuses_storage_but_each_output_is_independent(lab):
    net, ref = lab
    other = _View("other")
    arange = torch.arange
    stats = perf5_graph.install(net, ref)
    assert set(stats) == set(net.views)
    assert all(len(t) == 2 and min(t) >= 0 for t in stats.values())
    assert torch.arange is arange and other.forward.__func__ is _View.forward
    assert _View.compute_anomaly_score.__globals__["torch"] is torch
    # Three warmups and one capture per view. Eager comparisons keep the CPU defaults.
    devices = torch.cuda.index_devices
    assert devices[::2].count("cuda:1") == 4 * 4 and None in devices[::2]
    assert set(devices[1::2]) == {"cpu"}
    for (h, w), key in _GEOMETRY.items():
        forward = net.views[key].forward
        original = ref[:h, :w, ::-1][None]
        first = forward(_Tensor(original))
        second = forward(_Tensor(original + 1))
        np.testing.assert_array_equal(first.anomaly_map.data, original)
        assert first.pred_score.data == original.sum()
        assert second.pred_score.data == (original + 1).sum()
    with pytest.raises(ValueError, match="unmodified"):
        perf5_graph.install(net, ref)


@pytest.mark.parametrize("failure", [
    ("c", "capture"), ("d", 2, "score"), ("c", 3, "map"),
    ("d", 10, "score"),  # Three checks, six timing calls, first installed call.
])
def test_failure_rolls_back_all_views_including_installed_methods(lab, failure):
    net, ref = lab
    torch.cuda.fail_at = failure
    with pytest.raises(RuntimeError, match="capture failed|differs"):
        perf5_graph.install(net, ref)
    for view in net.views.values():
        assert view.forward.__func__ is _View.forward
        assert view.compute_anomaly_score.__func__ is _View.compute_anomaly_score


@pytest.mark.parametrize("case", [
    "cuda_off", "cpu_bank", "training", "small", "bad_reference", "bad_contract",
    "missing", "duplicate", "cpu_preprocessor", "override",
])
def test_rejects_unsupported_setup_before_capture(lab, case):
    net, ref = lab
    if case == "cuda_off":
        torch.cuda.is_available = lambda: False
    elif case == "cpu_bank":
        net.views["d"].memory_bank = _Tensor([1], "cpu")
    elif case == "training":
        net.views["b"].training = True
    elif case == "small":
        ref = ref[:2]
    elif case == "bad_reference":
        ref = ref.astype(float)
    elif case == "bad_contract":
        net.argus_scale_contract = None
    elif case == "missing":
        del net.views["c"]
    elif case == "duplicate":
        net.views["d"] = net.views["a"]
    elif case == "cpu_preprocessor":
        net.pre_processor = lambda image: image.to("cpu")
    else:
        net.views["c"].forward = lambda image: None
    with pytest.raises((ValueError, RuntimeError)):
        perf5_graph.install(net, ref)
    assert not torch.cuda.index_devices
    if case == "override":
        assert net.views["c"].forward(None) is None


@pytest.mark.parametrize("change", [
    "cpu", "different_gpu", "shape", "dtype", "training", "bank", "stream",
])
def test_invalid_runtime_input_or_model_is_never_replayed(lab, change):
    net, ref = lab
    perf5_graph.install(net, ref)
    view = net.views["d"]
    replays = view.replays
    image = _Tensor(ref[None])
    if change == "cpu":
        image = image.to("cpu")
    elif change == "different_gpu":
        image = image.to("cuda:0")
    elif change == "shape":
        image = image[0]
    elif change == "dtype":
        image = _Tensor(ref[None].astype(float))
    elif change == "training":
        view.training = True
    elif change == "bank":
        view.memory_bank = view.memory_bank.clone()
    elif change == "stream":
        torch.cuda.current = _Stream()
    with pytest.raises((ValueError, RuntimeError)):
        view.forward(image)
    assert view.replays == replays
