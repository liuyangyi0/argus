"""Burn frame-indexed evidence onto a copy of a constant-rate 1080p recording."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

# ASS uses BGR. Only the display rectangle is expanded when boxes coincide.
_COLORS = {
    "raw": "339CFF",
    "reflection": "FF77CD",
    "kept": "FFD435",
    "match": "7AEA56",
    "miss": "6460FF",
}
_HEADER = r"""[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1176
WrapStyle: 2
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Microsoft YaHei,30,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_video(path: Path, frames: int, fps: float, *, output: bool = False) -> None:
    """Reject shifted/truncated streams before using source frame numbers."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_packets",
        "-show_entries",
        "stream=width,height,nb_read_packets,avg_frame_rate,r_frame_rate,"
        "duration,start_time,codec_name,pix_fmt",
        "-of",
        "json",
        str(path.resolve()),
    ]
    (stream,) = json.loads(subprocess.check_output(cmd))["streams"]
    if (
        stream["width"] != 1920
        or stream["height"] != (1176 if output else 1080)
        or int(stream["nb_read_packets"]) != frames
        or any(float(Fraction(stream[k])) != fps for k in ("avg_frame_rate", "r_frame_rate"))
        or (output and abs(float(stream["start_time"])) > 0.001)
        or abs(float(stream["duration"]) * fps - frames) > 0.05
        or (output and (stream["codec_name"], stream["pix_fmt"]) != ("h264", "yuv420p"))
    ):
        raise ValueError(f"Stream does not match expected source timeline: {path} {stream}")


class Overlay:
    """Use half-open frame intervals, with a separate footer below the source."""

    def __init__(self, frames: int, fps: float, title: str, *, alerts: bool):
        if fps != 30 or frames <= 0:
            raise ValueError("Phase one uses 30 fps recordings")
        self.frames = frames
        self.fps = fps
        self.lines = [_HEADER]
        self.text(0, frames, 28, 1084, f"ARGUS    /    {title}", "FFFFFF", 34)
        label = "最终告警回放" if alerts else "候选复核    ·    未运行最终告警"
        self.text(0, frames, 360, 1087, label, "ACDAFF", 28)
        if alerts:
            self.text(0, frames, 28, 1130, "蓝框   有坐标的最终告警", _COLORS["kept"])
        else:
            for x, key, text in [
                (28, "raw", "原始候选"),
                (185, "kept", "复核保留或补充"),
                (425, "reflection", "反光相容"),
                (590, "match", "粗框已匹配"),
                (775, "miss", "粗框未匹配"),
            ]:
                self.text(0, frames, x, 1130, text, _COLORS[key])
            hint = {
                "快速目标": "快速分支逐帧   /   前 30 秒不评分",
                "静态异物": "静态框保持 6 帧   /   前 120 秒预热   /   含离线小物品补框",
                "正常场景": "快速逐帧   /   静态框保持 6 帧   /   前 30 秒与 120 秒分别预热",
            }[title]
            self.text(0, frames, 1060, 1132, hint, "C4B8AF", 26)

    def _time(self, i: int) -> str:
        # At 30 fps, flooring the boundaries puts frame i inside its own ASS event.
        cs = math.floor(i * 100 / self.fps)
        return f"{cs // 360000}:{cs // 6000 % 60:02}:{cs // 100 % 60:02}.{cs % 100:02}"

    def _event(self, i: int, end: int, content: str, layer: int = 0) -> None:
        if not 0 <= i < end <= self.frames:
            raise ValueError(f"Invalid frame interval [{i}, {end})")
        self.lines.append(
            f"Dialogue: {layer},{self._time(i)},{self._time(end)},Default,,0,0,0,,{content}\n"
        )

    def text(self, i, end, x, y, text, color, size=28):
        clean = " ".join(text.split()).translate(str.maketrans("", "", "{}\\"))
        self._event(i, end, rf"{{\pos({x},{y})\fs{size}\1c&H{color}&}}{clean}")

    def caption(self, i: int, end: int, text: str) -> None:
        self.text(i, end, 810, 1087, text[:30], "FFFFFF", 27)

    def box(self, i, end, xyxy, kind):
        x, y, right, bottom = xyxy
        if not (0 <= x < right <= 1920 and 0 <= y < bottom <= 1080):
            raise ValueError(f"Invalid {kind} box at frame {i}: {xyxy}")
        layer, extra = {
            "raw": (1, 5),
            "reflection": (2, 0),
            "kept": (3, 0),
            "match": (4, 10),
            "miss": (4, 10),
        }[kind]
        left = max(2, math.floor(x) - extra)
        top = max(2, math.floor(y) - extra)
        w = max(1, min(1918, math.ceil(right) + extra) - left)
        h = max(1, min(1078, math.ceil(bottom) + extra) - top)
        stroke = 4 if kind in ("kept", "miss", "match") else 3
        style = rf"\pos({left},{top})\p1\bord{stroke}\1a&HFF&\3c&H{_COLORS[kind]}&"
        self._event(i, end, f"{{{style}}}m 0 0 l {w} 0 {w} {h} 0 {h}", layer)

    def encode(self, source: Path, dest: Path, digest: str, *, qsv: bool = False) -> None:
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=dest.stem + "-") as temp:
            root = Path(temp)
            (root / "overlay.ass").write_text("".join(self.lines), encoding="utf-8")
            (root / "clock.txt").write_text("F %{n}    %{pts:hms}", encoding="ascii")
            clock = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/consola.ttf"
            font = ""
            if clock.is_file():
                shutil.copyfile(clock, root / "clock.ttf")
                font = "fontfile=clock.ttf:"
            vf = (
                "setpts=N/(30*TB),pad=iw:ih+96:0:0:color=0x101C2C,ass=overlay.ass,"
                f"drawtext={font}textfile=clock.txt:fontsize=26:x=1520:fontcolor=white:y=1094"
            )
            if qsv:
                encoder = ["-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "18"]
            else:
                encoder = ["-c:v", "libx264", "-threads", "6", "-preset", "veryfast", "-crf", "18"]
            cmd = [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-stats_period",
                "5",
                "-progress",
                "progress.txt",
                "-threads",
                "3",
                "-filter_threads",
                "3",
                "-i",
                str(source.resolve()),
                "-map",
                "0:v:0",
                "-an",
                "-vf",
                vf,
                *encoder,
                "-pix_fmt",
                "nv12" if qsv else "yuv420p",
                "-g",
                "30",
                "-movflags",
                "+faststart",
                "video.mp4",
            ]
            subprocess.run(cmd, cwd=root, check=True)
            video = root / "video.mp4"
            verify_video(video, self.frames, self.fps, output=True)
            if sha256(source) != digest:
                raise ValueError(f"Source changed during replay: {source}")
            video.replace(dest)


def _picks(clips):
    """Choose examples for a short reel, keeping all cases in the full player."""
    for clip in clips:
        cases = clip["cases"]
        if clip["id"] == "normal":
            chosen = [c for c in cases if c["id"].startswith("N-S")][:2]
            chosen.extend([c for c in cases if c["id"].startswith("N-F")][:1])
        else:
            chosen = [c for c in cases if c["status"] in {"miss", "partial"}][:10]
        for case in chosen:
            fast = clip["id"] == "fast" or case["id"].startswith("N-F")
            at = round(case["at"] * 30)
            radius = 17 if fast else 72
            first, stop = max(0, at - radius), min(clip["frames"], at + radius)
            yield clip, case, first, stop - first, 4 if fast else 1


def highlights(root: Path, clips: list[dict]) -> list[dict]:
    """Re-encode short excerpts of the verified copies, preserving their source clocks."""
    entries = []
    total = 0
    with tempfile.TemporaryDirectory(dir=root) as work:
        directory = Path(work)
        for clip, case, start, size, slow in _picks(clips):
            filename = f"{len(entries)}.mp4"
            entries.append(
                dict(
                    clip=clip["id"],
                    case=case["id"],
                    at=total / 30,
                    source_start=start / 30,
                    speed=1 / slow,
                )
            )
            total += size * slow
            text = {"miss": "轨迹未匹配", "partial": "静态位置不稳定", "suspect": "正常片残留候选"}
            label = f"{case['id']}    /    {'慢放 0.25 倍' if slow > 1 else '原速'}    /    "
            label += text[case["status"]]
            content = r"Dialogue: 0,0:00:00.00,0:00:10.00,Default,,0,0,0,,{\pos(810,1087)\fs28}"
            (directory / "title.ass").write_text(_HEADER + content + label + "\n", encoding="utf8")
            vf = (
                f"trim=end_frame={size},setpts={slow}*(PTS-STARTPTS),"
                "tpad=stop_mode=clone:stop_duration=1,fps=30,"
                "drawbox=x=795:y=1080:w=710:h=48:c=0x101C2C:t=fill,ass=title.ass"
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-xerror",
                    "-threads",
                    "2",
                    "-filter_threads",
                    "2",
                    "-ss",
                    f"{start / 30:.7f}",
                    "-i",
                    str((root / clip["video"]).resolve()),
                    "-vf",
                    vf,
                    "-frames:v",
                    str(size * slow),
                    "-an",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "17",
                    "-threads",
                    "4",
                    "-preset",
                    "veryfast",
                    "-g",
                    "30",
                    filename,
                ],
                cwd=directory,
                check=True,
            )
        if not entries:
            return []
        (directory / "list.txt").write_text(
            "".join(f"file {i}.mp4\n" for i in range(len(entries))), encoding="ascii"
        )
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-f",
                "concat",
                "-i",
                "list.txt",
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                "highlights.mp4",
            ],
            cwd=directory,
            check=True,
        )
        dest = directory / "highlights.mp4"
        verify_video(dest, total, 30, output=True)
        dest.replace(root / dest.name)
    return entries
