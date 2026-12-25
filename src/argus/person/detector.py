"""YOLO-based object detection for frame filtering.

Detects objects in frames using Ultralytics YOLO11n. Primary use case is
filtering out human operators (person masking), but also supports multi-class
COCO detection (YOLO-001) and object tracking (YOLO-002) for semantic
alert context.

YOLO-003: Refactored from YOLOPersonDetector to YOLOObjectDetector.
Backward-compatible aliases maintained for existing code.
"""

from __future__ import annotations

import threading
import weakref
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import structlog

logger = structlog.get_logger()

# COCO class names for industrial facility relevant classes
COCO_CLASS_NAMES: dict[int, str] = {
    0: "person",
    14: "bird",
    15: "cat",
    16: "dog",
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    28: "suitcase",
    39: "bottle",
    41: "cup",
    56: "chair",
    63: "laptop",
    64: "mouse",
    66: "keyboard",
    67: "cell_phone",
    73: "book",
    76: "scissors",
}

# Default: person only (backward compatible)
_DEFAULT_CLASSES = [0]

# DET-012: Shared YOLO model registry — one model instance across all pipelines
_shared_yolo_registry: dict[str, Any] = {}
_shared_yolo_locks: dict[str, threading.Lock] = {}
_external_model_locks: weakref.WeakKeyDictionary[Any, threading.Lock] = (
    weakref.WeakKeyDictionary()
)
_registry_lock = threading.Lock()


def _create_yolo_instance(model_name: str) -> Any:
    """Instantiate a YOLO model and move it to CUDA when available."""
    from ultralytics import YOLO

    model = YOLO(model_name)
    try:
        import torch
        if torch.cuda.is_available():
            model.to("cuda:0")
            logger.info("yolo.shared_loaded", model=model_name, device="cuda:0")
        else:
            logger.info("yolo.shared_loaded", model=model_name, device="cpu")
    except ImportError:
        logger.info("yolo.shared_loaded", model=model_name, device="cpu")
    return model


def get_shared_yolo(model_name: str, *, shared: bool = True) -> Any:
    """Get or create a YOLO model instance. Thread-safe.

    Automatically places the model on CUDA when available to avoid
    the 5-10x inference slowdown of CPU execution.

    When ``shared=True`` (default), returns the cached singleton instance for
    ``model_name``. When ``shared=False``, instantiates and returns a dedicated
    model instance not stored in ``_shared_yolo_registry`` (required for
    stateful BoT-SORT tracking so multi-camera tracker state never interleaves).
    """
    if not shared:
        return _create_yolo_instance(model_name)
    with _registry_lock:
        if model_name not in _shared_yolo_registry:
            _shared_yolo_registry[model_name] = _create_yolo_instance(model_name)
        _shared_yolo_locks.setdefault(model_name, threading.Lock())
        return _shared_yolo_registry[model_name]


def get_shared_yolo_lock(model_name: str, model: Any | None = None) -> threading.Lock:
    """Return the per-model inference lock guarding a shared YOLO instance."""
    with _registry_lock:
        if model is not None:
            if _shared_yolo_registry.get(model_name) is model:
                return _shared_yolo_locks.setdefault(model_name, threading.Lock())
            for reg_name, reg_model in _shared_yolo_registry.items():
                if reg_model is model:
                    return _shared_yolo_locks.setdefault(reg_name, threading.Lock())
            try:
                return _external_model_locks.setdefault(model, threading.Lock())
            except TypeError:
                pass
        return _shared_yolo_locks.setdefault(model_name, threading.Lock())


@dataclass
class ObjectDetection:
    """A detected object bounding box with semantic class (YOLO-001)."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    class_id: int = 0
    class_name: str = "person"
    track_id: int | None = None  # YOLO-002: from BoT-SORT tracking


@dataclass
class ObjectDetectionResult:
    """Result of the object detection stage (YOLO-003)."""

    persons: list[PersonDetection] = field(default_factory=list)
    has_persons: bool = False
    objects: list[ObjectDetection] = field(default_factory=list)
    has_objects: bool = False
    non_person_objects: list[ObjectDetection] = field(default_factory=list)
    masked_frame: np.ndarray | None = None  # frame with persons blacked out
    filter_available: bool = True  # False when YOLO model failed to load


# Backward-compatible aliases
PersonDetection = ObjectDetection
PersonFilterResult = ObjectDetectionResult


class YOLOObjectDetector:
    """Multi-class object detector with optional tracking (YOLO-001/002/003).

    Extends the original person-only detector to support:
    - Multi-class COCO detection (configurable class list)
    - BoT-SORT object tracking (persistent track IDs across frames)
    - Gaussian blur masking for person regions (DET-011)
    - SAHI sliced inference for small/distant object detection
    - Graceful degradation if YOLO unavailable
    """

    def __init__(
        self,
        model_name: str = "yolo11n.pt",
        confidence: float = 0.4,
        skip_frame_on_person: bool = False,
        mask_padding: int = 20,
        shared_model: Any | None = None,
        classes_to_detect: list[int] | None = None,
        enable_tracking: bool = False,
        sahi_enabled: bool = False,
        sahi_slice_size: int = 640,
        sahi_overlap_ratio: float = 0.25,
        camera_id: str = "unknown",
    ):
        from argus.core.model_status import ModelStatus
        self.confidence = confidence
        self.skip_frame_on_person = skip_frame_on_person
        self.mask_padding = mask_padding
        self.classes_to_detect = classes_to_detect or _DEFAULT_CLASSES
        self.enable_tracking = enable_tracking
        self._model = None
        self._model_name = model_name
        self._shared_model = shared_model
        self._model_lock: threading.Lock = threading.Lock()
        self._available: bool | None = None  # None = not yet attempted
        self._sahi_enabled = sahi_enabled
        self._sahi_slice_size = sahi_slice_size
        self._sahi_overlap_ratio = sahi_overlap_ratio
        self._sahi_model = None  # lazy-loaded AutoDetectionModel
        self.status = ModelStatus(
            name="yolo",
            camera_id=camera_id,
            model_path=model_name,
        )
        self.status.set_extra(classes=list(self.classes_to_detect),
                              tracking=enable_tracking,
                              sahi=sahi_enabled)

    def _ensure_model(self):
        """Lazy-load the YOLO model on first use. Degrades gracefully on failure."""
        if self._available is not None:
            return
        try:
            if self.enable_tracking:
                # Never reuse a shared YOLO instance when tracking is enabled:
                # BoT-SORT stores per-stream tracker state on the model object.
                if self._shared_model is not None:
                    logger.debug(
                        "yolo.tracking_dedicated_model",
                        model=self._model_name,
                        msg="Ignoring shared_model when enable_tracking=True to isolate tracker state",
                    )
                self._model = get_shared_yolo(self._model_name, shared=False)
                self._model_lock = threading.Lock()
            elif self._shared_model is not None:
                self._model = self._shared_model
                self._model_lock = get_shared_yolo_lock(self._model_name, self._model)
            else:
                self._model = get_shared_yolo(self._model_name)
                self._model_lock = get_shared_yolo_lock(self._model_name, self._model)
            self._available = True
            logger.info(
                "yolo.loaded",
                model=self._model_name,
                classes=self.classes_to_detect,
                tracking=self.enable_tracking,
            )
            # Detect actual backend — ultralytics YOLO exposes .device
            device = "unknown"
            try:
                dev = getattr(self._model, "device", None)
                if dev is not None:
                    device = str(dev).replace(":", "-")  # cuda:0 -> cuda-0
                    if "cuda" in device:
                        device = "cuda"
                    elif "cpu" in device:
                        device = "cpu"
            except Exception:
                pass
            self.status.mark_loaded(backend=device, model_path=self._model_name)
        except Exception as e:
            self._available = False
            logger.error(
                "yolo.unavailable",
                error=str(e),
                msg="Person filtering OFFLINE — all frames will be analyzed unfiltered",
            )
            self.status.mark_load_failed(str(e))

    def _detect_sahi(self, frame: np.ndarray) -> list[ObjectDetection]:
        """Run SAHI sliced inference for small/distant object detection."""
        try:
            from sahi import AutoDetectionModel
            from sahi.predict import get_sliced_prediction

            if self._sahi_model is None:
                self._sahi_model = AutoDetectionModel.from_pretrained(
                    model_type="ultralytics",
                    model=self._model,
                    confidence_threshold=self.confidence,
                )
                logger.info("yolo.sahi_initialized", slice_size=self._sahi_slice_size)

            result = get_sliced_prediction(
                image=frame,
                detection_model=self._sahi_model,
                slice_height=self._sahi_slice_size,
                slice_width=self._sahi_slice_size,
                overlap_height_ratio=self._sahi_overlap_ratio,
                overlap_width_ratio=self._sahi_overlap_ratio,
                verbose=0,
            )

            objects: list[ObjectDetection] = []
            for pred in result.object_prediction_list:
                bbox = pred.bbox
                class_id = pred.category.id
                if class_id not in self.classes_to_detect:
                    continue
                class_name = COCO_CLASS_NAMES.get(class_id, f"class_{class_id}")
                objects.append(ObjectDetection(
                    x1=int(bbox.minx), y1=int(bbox.miny),
                    x2=int(bbox.maxx), y2=int(bbox.maxy),
                    confidence=pred.score.value,
                    class_id=class_id,
                    class_name=class_name,
                ))
            return objects
        except Exception as e:
            logger.warning("yolo.sahi_error", error=str(e), error_type=type(e).__name__)
            raise

    def detect(self, frame: np.ndarray) -> ObjectDetectionResult:
        """Detect objects in the frame.

        Returns empty result if YOLO is unavailable (graceful degradation).
        Uses SAHI sliced inference when enabled for small object detection.
        """
        self._ensure_model()

        if not self._available:
            return PersonFilterResult(persons=[], has_persons=False, filter_available=False)

        try:
            # SAHI sliced inference for small/distant objects
            if self._sahi_enabled:
                with self._model_lock:
                    objects = self._detect_sahi(frame)
            else:
                # YOLO-002: Use tracking if enabled, otherwise standard predict
                with self._model_lock:
                    if self.enable_tracking:
                        results = self._model.track(
                            frame,
                            classes=self.classes_to_detect,
                            conf=self.confidence,
                            persist=True,
                            verbose=False,
                        )
                    else:
                        results = self._model.predict(
                            frame,
                            classes=self.classes_to_detect,
                            conf=self.confidence,
                            verbose=False,
                        )

                objects = []
                if results and results[0].boxes is not None:
                    for box in results[0].boxes:
                        x1, y1, x2, y2 = (
                            int(v) for v in box.xyxy[0].cpu().numpy().astype(int)
                        )
                        conf = float(box.conf[0])
                        class_id = int(box.cls[0])
                        class_name = COCO_CLASS_NAMES.get(class_id, f"class_{class_id}")

                        # YOLO-002: Extract track ID if available
                        track_id = None
                        if self.enable_tracking and box.id is not None:
                            track_id = int(box.id[0])

                        objects.append(ObjectDetection(
                            x1=x1, y1=y1, x2=x2, y2=y2,
                            confidence=conf,
                            class_id=class_id,
                            class_name=class_name,
                            track_id=track_id,
                        ))
            self.status.mark_inference_success()
        except Exception as e:
            logger.warning("yolo.predict_failed", error=str(e), error_type=type(e).__name__)
            self.status.mark_inference_failure(f"{type(e).__name__}: {e}")
            return PersonFilterResult(persons=[], has_persons=False, filter_available=False)

        # Split into persons vs non-person objects
        persons = [o for o in objects if o.class_id == 0]
        non_person = [o for o in objects if o.class_id != 0]
        has_persons = len(persons) > 0
        has_objects = len(objects) > 0

        # Mask person regions (blur, not non-person objects)
        masked_frame = None
        if has_persons and not self.skip_frame_on_person:
            masked_frame = frame.copy()
            h, w = frame.shape[:2]
            for p in persons:
                px1 = max(0, p.x1 - self.mask_padding)
                py1 = max(0, p.y1 - self.mask_padding)
                px2 = min(w, p.x2 + self.mask_padding)
                py2 = min(h, p.y2 + self.mask_padding)
                # DET-011: Gaussian blur instead of black fill
                region = masked_frame[py1:py2, px1:px2]
                if region.size > 0:
                    ksize = max(51, ((min(px2 - px1, py2 - py1) // 2) | 1))
                    masked_frame[py1:py2, px1:px2] = cv2.GaussianBlur(
                        region, (ksize, ksize), 0
                    )

        return ObjectDetectionResult(
            objects=objects,
            has_objects=has_objects,
            has_persons=has_persons,
            persons=persons,
            non_person_objects=non_person,
            masked_frame=masked_frame,
        )

    def detect_batch(self, frames: list[np.ndarray]) -> list[ObjectDetectionResult]:
        """Detect objects in a batch of frames.

        Ultralytics YOLO natively supports batch input, passing all frames
        in a single forward pass for better GPU utilization.

        Falls back to sequential detection if tracking is enabled (tracking
        requires sequential frame ordering).
        """
        if not frames:
            return []

        # Tracking requires sequential processing (state is per-frame)
        if self.enable_tracking or self._sahi_enabled:
            return [self.detect(frame) for frame in frames]

        self._ensure_model()
        if not self._available:
            return [
                PersonFilterResult(persons=[], has_persons=False, filter_available=False)
                for _ in frames
            ]

        # Batch predict
        try:
            with self._model_lock:
                batch_results = self._model.predict(
                    frames,
                    classes=self.classes_to_detect,
                    conf=self.confidence,
                    verbose=False,
                )
        except Exception:
            # Fallback to sequential
            return [self.detect(frame) for frame in frames]

        results_out: list[ObjectDetectionResult] = []
        for i, frame in enumerate(frames):
            objects = []
            if i < len(batch_results) and batch_results[i].boxes is not None:
                for box in batch_results[i].boxes:
                    x1, y1, x2, y2 = (
                        int(v) for v in box.xyxy[0].cpu().numpy().astype(int)
                    )
                    conf = float(box.conf[0])
                    class_id = int(box.cls[0])
                    class_name = COCO_CLASS_NAMES.get(class_id, f"class_{class_id}")
                    objects.append(ObjectDetection(
                        x1=x1, y1=y1, x2=x2, y2=y2,
                        confidence=conf,
                        class_id=class_id,
                        class_name=class_name,
                    ))

            persons = [o for o in objects if o.class_id == 0]
            non_person = [o for o in objects if o.class_id != 0]
            has_persons = len(persons) > 0

            masked_frame = None
            if has_persons and not self.skip_frame_on_person:
                masked_frame = frame.copy()
                h, w = frame.shape[:2]
                for p in persons:
                    px1 = max(0, p.x1 - self.mask_padding)
                    py1 = max(0, p.y1 - self.mask_padding)
                    px2 = min(w, p.x2 + self.mask_padding)
                    py2 = min(h, p.y2 + self.mask_padding)
                    region = masked_frame[py1:py2, px1:px2]
                    if region.size > 0:
                        ksize = max(51, ((min(px2 - px1, py2 - py1) // 2) | 1))
                        masked_frame[py1:py2, px1:px2] = cv2.GaussianBlur(
                            region, (ksize, ksize), 0
                        )

            results_out.append(ObjectDetectionResult(
                objects=objects,
                has_objects=len(objects) > 0,
                has_persons=has_persons,
                persons=persons,
                non_person_objects=non_person,
                masked_frame=masked_frame,
            ))

        self.status.mark_inference_success()
        return results_out


# Backward-compatible alias
YOLOPersonDetector = YOLOObjectDetector
