"""Offline CLI and launch-plan contracts. No lab adapter or process runs here."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import run_perf6_benchmark as bench


@pytest.fixture(autouse=True)
def runner(monkeypatch):
    reject = AssertionError("unexpected attempt to launch a lab job")
    run = Mock(side_effect=reject)
    monkeypatch.setattr(bench, "subprocess", SimpleNamespace(run=run))
    monkeypatch.setattr(bench, "runpy", SimpleNamespace(run_path=Mock(side_effect=reject)))
    return run


@pytest.fixture
def lab(tmp_path, monkeypatch):
    for name in (
        "prep.py matched6.py launch6.py ai6.py sched5.py pressure6_run.py office6_run.py "
        "perf6_frames.py perf6_load.py perf6_process.py perf6_scene.py candidate-manifest.json"
    ).split():
        (tmp_path / name).write_bytes(b"fixture")
    monkeypatch.setattr(bench, "__file__", str(tmp_path / "run_perf6_benchmark.py"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_plan_keeps_trials_and_camera_pairs_in_order():
    assert bench.plan(["S9", "Cx2"]) == [
        ("S9-p", ["postnextS9_0"]),
        ("S9-o", ["nextS9_A_1_0", "nextS9_B_1_0"]),
        ("Cx2-p", ["postnextCx2_0"]),
        ("Cx2-o", ["nextCx2_A_1_0", "nextCx2_B_1_0"]),
    ]


@pytest.mark.parametrize(
    "labels",
    [[], ["SA", "SA"], ["Sx", "SX"], ["C"], ["X1"], ["S../2"], ["C_3"], ["S" + "a" * 16]],
)
def test_plan_rejects_unsafe_or_colliding_windows_names(labels):
    with pytest.raises(ValueError):
        bench.plan(labels)


@pytest.mark.parametrize("name", ["S2-o.log", "S2-o.err", "S2-o.inputs.json", "nextS2_B_1_0"])
def test_no_job_starts_when_even_the_last_output_exists(lab, runner, name):
    path = lab / name
    if not path.suffix:
        path.mkdir()
        path /= "result.json"
    path.write_bytes(b"keep")
    with pytest.raises(FileExistsError, match="overwrite"):
        bench.main(["C1", "S2"])
    assert path.read_bytes() == b"keep"
    assert not (lab / "C1-p.log").exists()
    runner.assert_not_called()


def test_lab_and_profile_prerequisites_checked_before_start(lab, runner):
    with pytest.raises(ValueError, match="perf6_sustained.py"):
        bench.main(["--profile", "sustained", "C1"])
    (lab / "ai6.py").unlink()
    with pytest.raises(ValueError, match="ai6.py"):
        bench.main(["S1"])
    (lab / "candidate-manifest.json").unlink()
    with pytest.raises(SystemExit) as exc:
        bench.main(["C1"])
    assert exc.value.code == 2
    runner.assert_not_called()


def _simulate(cmd, *, cwd, env, stdout, stderr, check, corrupt=None):
    assert check and not stdout.closed and not stderr.closed
    if cmd[-1] == "prep.py":
        return
    job, *tags = cmd[cmd.index("--child") + 1 :]
    for tag in tags:
        result = dict(complete=True, eof=True, args=dict(tag=tag))
        if job.startswith("S"):
            result["isolation"] = dict(fast_pid=101, ai_pid=102)
        stress = dict(cores=int(env["LAB_CORES"]), duty=1.0)
        profile = cmd[cmd.index("--profile") + 1]
        if profile in ("sustained", "focused", "partitioned"):
            stress["workload"] = "numpy-sin-f64"
        if profile in ("focused", "partitioned"):
            stress["pid"] = 103
            stress["mask"] = "0xfff"
        if corrupt:
            corrupt(result, stress)
        folder = cwd / tag
        folder.mkdir()
        (folder / "result.json").write_text(json.dumps(result), encoding="utf8")
        (folder / "stress-plan.json").write_text(json.dumps(stress), encoding="utf8")
        if profile in ("focused", "partitioned") and job.startswith("S"):
            evidence = dict(fast_pid=101, load_pid=103, active_verified=True, gc_restored=True,
                            normal_restored=True, complete=True)
            (folder / "focus.json").write_text(json.dumps(evidence), encoding="utf8")
        if profile == "partitioned" and job.startswith("S"):
            parts = dict(fast_pid=101, ai_pid=102, fast_mask="0x3f000", ai_mask="0xc0000",
                         camera_mask="0xff000", active_verified=True, restored=True,
                         ai_restored=True, complete=True)
            (folder / "partition.json").write_text(json.dumps(parts), encoding="utf8")


@pytest.mark.parametrize("profile,cores", [
    ("standard", 6), ("sustained", 5), ("focused", 6), ("partitioned", 6),
])
def test_each_child_follows_its_own_preparation_and_manifest(lab, runner, profile, cores):
    args = []
    if profile != "standard":
        (lab / "perf6_sustained.py").touch()
        (lab / "perf6_focus.py").touch()
        (lab / "perf6_partition.py").touch()
        args = ["--profile", profile, "--cores", str(cores)]
    runner.side_effect = _simulate
    bench.main([*args, "C1", "S2"])
    jobs = bench.plan(["C1", "S2"])
    assert runner.call_count == len(jobs) * 2
    for index, (job, tags) in enumerate(jobs):
        prep, child = runner.call_args_list[2 * index : 2 * index + 2]
        assert prep.args[0] == [sys.executable, "-B", "prep.py"]
        assert child.args[0] == [
            sys.executable,
            "-B",
            "-u",
            bench.__file__,
            "--profile",
            profile,
            "--child",
            job,
            *tags,
        ]
        assert prep.kwargs == child.kwargs
        assert child.kwargs["cwd"] == lab
        env = child.kwargs["env"]
        assert env["PYTHONPATH"] == str(lab / "src")
        assert env["LAB_CORES"] == str(cores)
        assert env["LAB_DUTY"] == env["MKL_NUM_THREADS"] == env["OMP_NUM_THREADS"] == "1"
        for key, suffix in (("stdout", ".log"), ("stderr", ".err")):
            stream = child.kwargs[key]
            assert stream.closed and Path(stream.name) == lab / (job + suffix)
        manifest = json.loads((lab / f"{job}.inputs.json").read_bytes())
        assert manifest["tags"] == tags
        assert manifest["profile"] == profile and manifest["cores"] == cores
        assert manifest["script_hashes"]["prep.py"] == hashlib.sha256(b"fixture").hexdigest()


def test_failure_in_preparation_does_not_launch_child(lab, runner):
    runner.side_effect = subprocess.CalledProcessError(1, "prep.py")
    with pytest.raises(subprocess.CalledProcessError):
        bench.main(["S1", "C2"])
    assert runner.call_count == 1
    assert not (lab / "S1-p.inputs.json").exists()


@pytest.mark.parametrize(
    "profile,change",
    [
        ("standard", lambda r, s: r.update(complete=False)),
        ("standard", lambda r, s: r.update(eof=False)),
        ("standard", lambda r, s: r["args"].update(tag="wrong")),
        ("standard", lambda r, s: r.pop("isolation")),
        ("standard", lambda r, s: s.update(cores=5)),
        ("standard", lambda r, s: s.update(duty=0.5)),
        ("standard", lambda r, s: s.update(workload="unknown")),
        ("standard", lambda r, s: s.update(workload="numpy-sin-f64")),
        ("sustained", lambda r, s: s.pop("workload")),
        ("sustained", lambda r, s: s.update(workload="unknown")),
    ],
)
def test_invalid_evidence_stops_before_next_trial(lab, runner, profile, change):
    (lab / "perf6_sustained.py").touch()
    runner.side_effect = lambda *args, **kw: _simulate(*args, **kw, corrupt=change)
    with pytest.raises(RuntimeError, match="postnextS1_0"):
        bench.main(["--profile", profile, "S1", "C1"])
    assert runner.call_count == 2


@pytest.mark.parametrize(
    "job,tags",
    [
        ("S1-p", ["postnextC1_0"]),
        ("C1-o", ["nextC1_B_1_0", "nextC1_A_1_0"]),
        ("S1-o", ["nextS1_A_1_0"]),
        ("S1-x", ["postnextS1_0"]),
    ],
)
def test_child_rejects_wrong_tags_before_adapter_import(lab, job, tags):
    with pytest.raises(ValueError, match="wrong trial tags"):
        bench.main(["--child", job, *tags])


@pytest.mark.parametrize("profile", ["standard", "sustained", "focused"])
@pytest.mark.parametrize("label,adapter", [("C1", "matched6.py"), ("S1", "launch6.py")])
def test_child_selects_profile_and_original_adapter(lab, monkeypatch, profile, label, adapter):
    standard, sustained = object(), object()
    focused = object()
    monkeypatch.setitem(sys.modules, "perf6_focus", focused)
    monkeypatch.setitem(sys.modules, "perf6_load", standard)
    monkeypatch.setitem(sys.modules, "perf6_sustained", sustained)
    monkeypatch.setattr(sys, "argv", [bench.__file__])
    bench.runpy.run_path.side_effect = None
    job, tags = bench.plan([label])[1]
    bench.main(["--profile", profile, "--child", job, *tags])
    expected = sustained if profile != "standard" else standard
    if label == "S1" and profile == "focused":
        expected = focused
    assert sys.modules["perf6_load"] is expected
    assert sys.argv == [adapter, *tags]
    bench.runpy.run_path.assert_called_once_with(adapter, run_name="__main__")


@pytest.mark.parametrize("key", ["fast_pid", "load_pid", "active_verified", "normal_restored",
                                 "gc_restored", "complete"])
def test_focus_requires_restoration_evidence(lab, runner, key):
    for filename in ("perf6_focus.py", "perf6_sustained.py"):
        (lab / filename).touch()

    def simulate(*args, **kwargs):
        _simulate(*args, **kwargs)
        evidence = lab / "postnextS1_0" / "focus.json"
        if evidence.exists():
            report = json.loads(evidence.read_bytes())
            report[key] = False
            evidence.write_text(json.dumps(report), encoding="utf8")

    runner.side_effect = simulate
    with pytest.raises(RuntimeError, match="restoration"):
        bench.main(["--profile", "focused", "S1"])
    assert runner.call_count == 2


@pytest.mark.parametrize("key,value", [
    ("ai_pid", 101), ("fast_pid", 102), ("ai_mask", "0x30000"), ("camera_mask", "0xf"),
    ("ai_restored", False), ("restored", False), ("fast_mask", "0x3f"),
])
def test_partition_check_rejects_wrong_ids_or_masks(lab, runner, key, value):
    for filename in ("perf6_focus.py", "perf6_sustained.py", "perf6_partition.py"):
        (lab / filename).touch()

    def simulate(*args, **kwargs):
        _simulate(*args, **kwargs)
        evidence = lab / "postnextS1_0" / "partition.json"
        if evidence.exists():
            report = json.loads(evidence.read_bytes())
            report[key] = value
            evidence.write_text(json.dumps(report), encoding="utf8")

    runner.side_effect = simulate
    with pytest.raises(RuntimeError, match="partition"):
        bench.main(["--profile", "partitioned", "S1"])
    assert runner.call_count == 2


def test_partitioned_worker_uses_importable_target(lab, monkeypatch):
    launch = SimpleNamespace(ai_worker=None)
    part = object()
    monkeypatch.setitem(sys.modules, "launch6", launch)
    monkeypatch.setitem(sys.modules, "run_perf6_benchmark", bench)
    monkeypatch.setitem(sys.modules, "perf6_load", object())
    monkeypatch.setitem(sys.modules, "perf6_partition", part)
    monkeypatch.setattr(sys, "argv", [bench.__file__])
    bench.runpy.run_path.side_effect = None
    bench.main(["--profile", "partitioned", "--child", "S7-p", "postnextS7_0"])
    assert launch.ai_worker is bench._pinned_ai
    assert sys.modules["perf6_load"] is part
