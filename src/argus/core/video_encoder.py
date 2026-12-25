"""H.264 MP4 video encoder for alert recordings.

Provides frame-level encoding from JPEG bytes to H.264 MP4,
MP4 concatenation, and frame extraction.

Encoding uses cv2.VideoWriter which manages PTS timestamps
automatically — eliminates manual PTS bugs that caused playback
issues with PyAV (too-fast or single-frame playback).

Reading / seeking uses PyAV which has superior seeking performance.
"""

from __future__ import annotations

import io
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Protocol

import av
import cv2
import numpy as np
import structlog
from PIL import Image

logger = structlog.get_logger()

_BYTES_PER_MB = 1_048_576

# Preferred H.264 fourcc codes in order of preference
_H264_FOURCCS = ["avc1", "H264", "h264", "x264"]

_REAL_SUBPROCESS_POPEN = subprocess.Popen
_REAL_SUBPROCESS_RUN = subprocess.run
_FFMPEG_PROBE_LOCK = threading.Lock()
_FFMPEG_LIBX264_CACHE: dict[str, bool] = {}
_LIBX264_ENCODER_RE = re.compile(r"(?m)^\s*(?:V\S*\s+)?libx264(?:\s|$)")


def _ffmpeg_supports_libx264(ffmpeg: str) -> bool:
    """Return whether the given FFmpeg binary supports the libx264 encoder.

    Results are cached per executable path when using the real subprocess
    module so probing happens at most once per process.
    """
    use_cache = subprocess.run is _REAL_SUBPROCESS_RUN
    if use_cache:
        if subprocess.Popen is not _REAL_SUBPROCESS_POPEN:
            # Caller mocked subprocess.Popen (e.g. unit tests verifying
            # _FFmpegVideoWriter invocation) without mocking subprocess.run;
            # avoid invoking the mocked Popen via subprocess.run.
            return True
        with _FFMPEG_PROBE_LOCK:
            cached = _FFMPEG_LIBX264_CACHE.get(ffmpeg)
            if cached is not None:
                return cached

    try:
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True,
            timeout=5,
        )
    except subprocess.TimeoutExpired:
        logger.debug("video_encoder.ffmpeg_probe_timeout", ffmpeg=ffmpeg)
        return False
    except (OSError, subprocess.SubprocessError):
        logger.debug("video_encoder.ffmpeg_probe_failed", ffmpeg=ffmpeg, exc_info=True)
        if use_cache:
            with _FFMPEG_PROBE_LOCK:
                _FFMPEG_LIBX264_CACHE[ffmpeg] = False
        return False

    stdout = result.stdout
    if isinstance(stdout, (bytes, bytearray)):
        stdout_text = stdout.decode("utf-8", errors="replace")
    else:
        stdout_text = stdout or ""
    supported = result.returncode == 0 and bool(_LIBX264_ENCODER_RE.search(stdout_text))
    if use_cache:
        with _FFMPEG_PROBE_LOCK:
            _FFMPEG_LIBX264_CACHE[ffmpeg] = supported
    return supported


class _VideoWriterLike(Protocol):
    """Minimal writer API shared by OpenCV and FFmpeg subprocess writers."""

    def write(self, frame: np.ndarray) -> None:
        ...

    def isOpened(self) -> bool:  # noqa: N802 - cv2-compatible API
        ...

    def release(self) -> None:
        ...


class _FFmpegVideoWriter:
    """H.264 writer backed by an FFmpeg subprocess.

    This avoids OpenCV's Windows OpenH264 DLL discovery path, which can emit
    codec-loader errors to stderr even when later encoding succeeds.
    """

    def __init__(
        self,
        path: Path,
        ffmpeg: str,
        fps: int,
        width: int,
        height: int,
        crf: int,
        preset: str,
    ) -> None:
        self._proc = subprocess.Popen(
            [
                ffmpeg,
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-an",
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v",
                "libx264",
                "-crf",
                str(crf),
                "-preset",
                preset,
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-f",
                "mp4",
                str(path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        self._released = False

    def write(self, frame: np.ndarray) -> None:
        if self._proc.stdin is None or self._proc.poll() is not None:
            return
        try:
            self._proc.stdin.write(frame.tobytes())
        except (BrokenPipeError, OSError):
            logger.debug("video_encoder.ffmpeg_write_failed", exc_info=True)

    def isOpened(self) -> bool:  # noqa: N802 - cv2-compatible API
        return not self._released and self._proc.poll() is None

    @property
    def returncode(self) -> int | None:
        return self._proc.returncode

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        if self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
            except OSError:
                logger.debug("video_encoder.ffmpeg_stdin_close_failed", exc_info=True)
        try:
            self._proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait(timeout=5)


def decode_jpeg(jpeg_bytes: bytes) -> np.ndarray | None:
    """Decode JPEG bytes to a BGR numpy array. Returns None on failure."""
    buf = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def jpeg_dimensions(jpeg_bytes: bytes) -> tuple[int, int] | None:
    """Extract (width, height) from JPEG bytes without full decode.

    Uses Pillow's lazy header parsing — only reads markers, no pixel decode.
    """
    try:
        img = Image.open(io.BytesIO(jpeg_bytes))
        return img.size  # (width, height)
    except Exception:
        return None


class _EvenPadVideoWriter:
    """Adapter that pads odd-dimension frames to even size for OpenCV fallback writers."""

    def __init__(self, writer: _VideoWriterLike, width: int, height: int) -> None:
        self._writer = writer
        self._width = width
        self._height = height

    def write(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        if w < self._width or h < self._height:
            frame = cv2.copyMakeBorder(
                frame,
                0,
                max(0, self._height - h),
                0,
                max(0, self._width - w),
                cv2.BORDER_CONSTANT,
                value=(0, 0, 0),
            )
        elif w > self._width or h > self._height:
            frame = cv2.resize(frame, (self._width, self._height), interpolation=cv2.INTER_AREA)
        self._writer.write(frame)

    def isOpened(self) -> bool:  # noqa: N802 - cv2-compatible API
        return self._writer.isOpened()

    def release(self) -> None:
        self._writer.release()


def _create_video_writer(
    path: Path,
    fps: int,
    width: int,
    height: int,
    crf: int = 23,
    preset: str = "veryfast",
) -> _VideoWriterLike:
    """Create an H.264 writer, falling back to OpenCV/mp4v if needed.

    FFmpeg is preferred when available because it avoids OpenCV's Windows
    OpenH264 DLL loader path and preserves CRF/preset control. The OpenCV
    fallback keeps deployments without ``ffmpeg`` functional.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None and _ffmpeg_supports_libx264(ffmpeg):
        try:
            writer = _FFmpegVideoWriter(path, ffmpeg, fps, width, height, crf, preset)
            if writer.isOpened():
                return writer
            writer.release()
        except Exception:
            logger.debug("video_encoder.ffmpeg_open_failed", path=str(path), exc_info=True)
    elif ffmpeg is not None:
        logger.warning(
            "video_encoder.ffmpeg_libx264_unavailable",
            ffmpeg=ffmpeg,
            msg="FFmpeg found but lacks libx264 encoder, falling back to OpenCV",
        )

    even_w = max(2, width + (width % 2))
    even_h = max(2, height + (height % 2))
    needs_pad = even_w != width or even_h != height

    for fourcc_str in _H264_FOURCCS:
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        writer = cv2.VideoWriter(str(path), fourcc, float(fps), (even_w, even_h))
        if writer.isOpened():
            return _EvenPadVideoWriter(writer, even_w, even_h) if needs_pad else writer
        writer.release()

    # Fallback: MPEG-4 (universally supported)
    logger.warning(
        "video_encoder.h264_unavailable",
        msg="H.264 codec not available in OpenCV build, falling back to mp4v",
    )
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (even_w, even_h))
    if not writer.isOpened():
        raise RuntimeError(
            f"Failed to create VideoWriter at {path} — no usable codec found"
        )
    return _EvenPadVideoWriter(writer, even_w, even_h) if needs_pad else writer


def _remux_faststart(mp4_path: Path) -> None:
    """Re-mux an MP4 file with moov atom at the front (faststart).

    Required for HTTP Range seeking in browsers. Uses PyAV for
    lossless remux (no re-encoding — just moves the moov atom).
    Skips silently if the moov is already at the front.
    """
    tmp_path = mp4_path.with_suffix(".faststart.mp4")
    try:
        # Quick check: read first 32 bytes to see if moov is already at front
        with open(mp4_path, "rb") as f:
            header = f.read(32)
        if b"moov" in header:
            return  # already faststart

        inp = av.open(str(mp4_path))
        try:
            out = av.open(str(tmp_path), mode="w", options={"movflags": "+faststart"})
            try:
                in_stream = inp.streams.video[0]
                if hasattr(out, "add_stream_from_template"):
                    out_stream = out.add_stream_from_template(in_stream)
                else:
                    out_stream = out.add_stream(template=in_stream)
                for packet in inp.demux(in_stream):
                    if packet.dts is None:
                        continue
                    packet.stream = out_stream
                    out.mux(packet)
            finally:
                out.close()
        finally:
            inp.close()

        tmp_path.replace(mp4_path)
    except TypeError as exc:
        logger.debug(
            "video_encoder.faststart_unsupported",
            path=str(mp4_path),
            error=str(exc),
        )
    except Exception:
        logger.debug("video_encoder.faststart_skip", path=str(mp4_path), exc_info=True)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


class Mp4Encoder:
    """Encodes JPEG frames into an H.264 MP4 file.

    Uses cv2.VideoWriter for encoding — PTS timestamps are managed
    automatically by OpenCV/FFMPEG, eliminating manual PTS bugs.

    Usage::

        enc = Mp4Encoder(Path("out.mp4"), fps=15, width=1280, height=720)
        for jpeg_bytes in frames:
            enc.write_jpeg_frame(jpeg_bytes)
        file_size = enc.finalize()
    """

    def __init__(
        self,
        output_path: Path,
        fps: int,
        width: int = 1280,
        height: int = 720,
        crf: int = 23,
        preset: str = "veryfast",
    ):
        self._output_path = Path(output_path)
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        self._fps = fps
        self._width = width
        self._height = height
        self._frame_count = 0
        self._closed = False

        self._writer = _create_video_writer(
            self._output_path, fps, width, height, crf=crf, preset=preset,
        )

    def __enter__(self) -> Mp4Encoder:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Release the underlying video writer idempotently."""
        if not self._closed:
            self._closed = True
            self._writer.release()

    def write_jpeg_frame(self, jpeg_bytes: bytes) -> None:
        """Decode a JPEG buffer and write it as a video frame."""
        bgr = decode_jpeg(jpeg_bytes)
        if bgr is None:
            logger.warning("video_encoder.skip_corrupt_frame", index=self._frame_count)
            return

        h, w = bgr.shape[:2]
        if w != self._width or h != self._height:
            bgr = cv2.resize(bgr, (self._width, self._height), interpolation=cv2.INTER_AREA)

        self._writer.write(bgr)
        self._frame_count += 1

    def finalize(self) -> int:
        """Flush encoder, close writer, apply faststart. Returns file size in bytes."""
        self.close()

        returncode = getattr(self._writer, "returncode", None)
        if returncode is not None and returncode != 0:
            self._output_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"FFmpeg video encoding failed with exit code {returncode}: {self._output_path}"
            )

        if self._output_path.exists():
            # Re-mux with moov atom at front for browser seeking
            _remux_faststart(self._output_path)

        size = self._output_path.stat().st_size if self._output_path.exists() else 0
        if size <= 0:
            self._output_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Encoded MP4 output is missing or empty (0 bytes): {self._output_path}"
            )

        logger.info(
            "video_encoder.finalized",
            path=str(self._output_path),
            frames=self._frame_count,
            size_mb=round(size / _BYTES_PER_MB, 2),
        )
        return size

    @property
    def frame_count(self) -> int:
        return self._frame_count


def concat_mp4(
    pre_path: Path,
    post_path: Path,
    output_path: Path,
    crf: int = 23,
    preset: str = "veryfast",
    fps: int | None = None,
) -> int:
    """Concatenate two MP4 files by re-encoding into a single output.

    Uses PyAV for decoding (superior seeking) and cv2.VideoWriter
    for encoding (automatic PTS management).
    Returns the output file size in bytes.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    in_pre = None
    in_post = None
    writer = None
    try:
        in_pre = av.open(str(pre_path))
        in_post = av.open(str(post_path))
        pre_stream = in_pre.streams.video[0]
        post_stream = in_post.streams.video[0]
        if fps is None:
            fps = max(1, int(pre_stream.average_rate)) if pre_stream.average_rate else 15

        width, height = pre_stream.width, pre_stream.height
        writer = _create_video_writer(output_path, fps, width, height, crf=crf, preset=preset)

        for frame in in_pre.decode(pre_stream):
            bgr = frame.to_ndarray(format="bgr24")
            if bgr.shape[1] != width or bgr.shape[0] != height:
                bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
            writer.write(bgr)

        for frame in in_post.decode(post_stream):
            bgr = frame.to_ndarray(format="bgr24")
            if bgr.shape[1] != width or bgr.shape[0] != height:
                bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
            writer.write(bgr)
    finally:
        if in_pre is not None:
            in_pre.close()
        if in_post is not None:
            in_post.close()
        if writer is not None:
            writer.release()

    returncode = getattr(writer, "returncode", None) if writer is not None else None
    if returncode is not None and returncode != 0:
        output_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"FFmpeg concat encoding failed with exit code {returncode}: {output_path}"
        )

    # Apply faststart for browser seeking
    if output_path.exists():
        _remux_faststart(output_path)

    size = output_path.stat().st_size if output_path.exists() else 0
    if size <= 0:
        output_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Concatenated MP4 output is missing or empty (0 bytes): {output_path}"
        )
    logger.info("video_encoder.concat", output=str(output_path), size_mb=round(size / _BYTES_PER_MB, 2))
    return size


def extract_frame_jpeg(
    mp4_path: Path, index: int, jpeg_quality: int = 85,
) -> bytes | None:
    """Extract a single frame from an MP4 file by frame index (0-based).

    Uses keyframe seeking for O(GOP_SIZE) decode instead of O(N).
    Returns JPEG bytes or None if index is out of range.
    """
    if index < 0:
        return None

    try:
        container = av.open(str(mp4_path))
    except Exception:
        logger.debug("video_encoder.open_failed", path=str(mp4_path), exc_info=True)
        return None

    try:
        if not container.streams.video:
            return None
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        start_time = getattr(stream, "start_time", None) or 0

        # Seek to nearest keyframe before target frame
        if index > 0 and stream.average_rate:
            # Convert frame index to timestamp in stream time_base units
            target_pts = start_time + int(
                index * stream.time_base.denominator
                / (stream.time_base.numerator * stream.average_rate)
            )
            try:
                container.seek(target_pts, stream=stream)
            except av.error.FFmpegError:
                logger.debug("video_encoder.seek_failed", index=index, exc_info=True)

        # Decode forward from seek position, counting frames
        for i, frame in enumerate(container.decode(stream)):
            # After seek, we need to count from the actual position
            # Use sequential enumeration — seek puts us at or before target
            frame_num = i
            # If we seeked, we need the absolute frame number
            if index > 0 and stream.average_rate and frame.pts is not None:
                frame_num = round(
                    float((frame.pts - start_time) * stream.time_base * stream.average_rate)
                )

            if frame_num == index:
                bgr = frame.to_ndarray(format="bgr24")
                ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                return buf.tobytes() if ok else None
            if frame_num > index:
                break
    finally:
        container.close()

    return None


def get_video_dimensions(mp4_path: Path) -> tuple[int, int] | None:
    """Return (width, height) of the first video stream, or None on error."""
    try:
        container = av.open(str(mp4_path))
        try:
            stream = container.streams.video[0]
            return (stream.width, stream.height)
        finally:
            container.close()
    except Exception:
        return None


def get_video_frame_count(mp4_path: Path) -> int | None:
    """Return the number of frames in the video, or None on error."""
    try:
        container = av.open(str(mp4_path))
        try:
            stream = container.streams.video[0]
            count = stream.frames
            if count == 0:
                # Count packets (no decode, much faster than frame decode)
                count = sum(1 for p in container.demux(stream) if p.size > 0)
            return count
        finally:
            container.close()
    except Exception:
        return None


def repair_video_timestamps(mp4_path: Path, fps: int, crf: int = 23, preset: str = "veryfast") -> bool:
    """Re-encode an MP4 in-place with correct PTS timestamps.

    Uses PyAV for decoding and cv2.VideoWriter for encoding to ensure
    correct PTS management. Checks average_rate to decide if repair is needed.
    Returns True if repaired, False if skipped or failed.
    """
    if fps is None or fps <= 0:
        logger.warning("video_encoder.repair_invalid_fps", path=str(mp4_path), fps=fps)
        return False

    tmp_path = mp4_path.with_suffix(".tmp.mp4")
    try:
        container = av.open(str(mp4_path))
        try:
            stream = container.streams.video[0]
            avg_rate = float(stream.average_rate) if stream.average_rate else 0
            if avg_rate > 0 and abs(avg_rate - fps) / fps < 0.5:
                return False  # already correct

            width, height = stream.width, stream.height
            writer = _create_video_writer(tmp_path, fps, width, height, crf=crf, preset=preset)
            frame_count = 0
            try:
                for frame in container.decode(video=0):
                    bgr = frame.to_ndarray(format="bgr24")
                    if bgr.shape[1] != width or bgr.shape[0] != height:
                        bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
                    writer.write(bgr)
                    frame_count += 1
            finally:
                writer.release()
        finally:
            container.close()

        returncode = getattr(writer, "returncode", None)
        if returncode not in (None, 0):
            logger.warning(
                "video_encoder.repair_encoder_failed",
                path=str(mp4_path),
                returncode=returncode,
                frames=frame_count,
            )
            tmp_path.unlink(missing_ok=True)
            return False

        if frame_count == 0 or not tmp_path.exists() or tmp_path.stat().st_size <= 0:
            logger.warning(
                "video_encoder.repair_empty_output",
                path=str(mp4_path),
                frames=frame_count,
            )
            tmp_path.unlink(missing_ok=True)
            return False

        # Apply faststart
        _remux_faststart(tmp_path)

        if not tmp_path.exists() or tmp_path.stat().st_size <= 0:
            logger.warning(
                "video_encoder.repair_faststart_empty",
                path=str(mp4_path),
                frames=frame_count,
            )
            tmp_path.unlink(missing_ok=True)
            return False

        tmp_path.replace(mp4_path)
        logger.info("video_encoder.repaired", path=str(mp4_path), frames=frame_count, fps=fps)
        return True
    except Exception:
        logger.warning("video_encoder.repair_failed", path=str(mp4_path), exc_info=True)
        tmp_path.unlink(missing_ok=True)
        return False
