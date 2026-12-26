"""One-shot alignment cache preservation for fixed-reference PERF5 replays.

The first successful scene check rebuilds a pinned PhaseCorrelator reference.
The split workers may already have aligned many frames using that same image.
Retain their identity key only when the complete reset recreated identical
alignment inputs. All subsequent resets, including scene loss, run untouched.
"""

from __future__ import annotations

import numpy as np


def _plane(value):
    return (isinstance(value, np.ndarray) and value.ndim == 2 and value.size > 0
            and value.dtype == np.float32 and value.flags.c_contiguous)


def _identical(before, after):
    return (_plane(after) and before.shape == after.shape
            and np.array_equal(before.view(np.uint32), after.view(np.uint32)))


def install(fast):
    """Arm after binding the fixed scene and split, before starting workers."""
    reset = fast._reset_scene_sensitive_state
    aligner = fast._aligner
    frame = fast._scene_guard_reference_frame
    edges = fast._scene_guard_reference_edges
    digest = fast._scene_guard_reference_sha256
    if (fast._scene_guard_last_usable is not False or frame is None or edges is None
            or not digest or aligner is None or not aligner._reference_pinned
            or not _plane(aligner._ref_small) or not _plane(aligner._hanning)
            or aligner._ref_small.shape != aligner._hanning.shape
            or getattr(reset, "_perf5_armed", False)):
        raise ValueError("expected an unarmed, pinned PERF5 reference before calibration")
    small, window = aligner._ref_small, aligner._hanning
    settings = (aligner.max_shift_px, aligner.downsample)

    def eligible():
        return (fast._scene_guard_last_usable is True and fast._aligner is aligner
                and aligner._reference_pinned and fast._scene_guard_reference_frame is frame
                and fast._scene_guard_reference_edges is edges
                and fast._scene_guard_reference_sha256 == digest
                and (aligner.max_shift_px, aligner.downsample) == settings)

    def first_reset():
        # The ordered owner alone calls reset. Disarm even if the original
        # raises or this was a different transition than the first release.
        fast._reset_scene_sensitive_state = reset
        candidate = eligible() and aligner._ref_small is small and aligner._hanning is window
        result = reset()
        if (candidate and eligible() and _identical(small, aligner._ref_small)
                and _identical(window, aligner._hanning)):
            # Keep the fresh timestamp, window, and every other reset effect.
            aligner._ref_small = small
        return result

    first_reset._perf5_armed = True
    fast._reset_scene_sensitive_state = first_reset
