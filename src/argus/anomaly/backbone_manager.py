"""Backbone Manager: shared DINOv2 backbone with per-camera heads.

Loads the backbone once and shares it across all cameras. Per-camera heads
are small (few MB) and loaded independently. Backbone upgrade atomically
swaps for all cameras.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from pathlib import Path

import structlog

from argus.storage.release_pipeline import BackboneIncompatibleError

logger = structlog.get_logger()


def _resolve_device(torch_mod, requested_device: str | None = None) -> str:
    """Resolve and validate torch device without silent CUDA->CPU fallback."""
    if requested_device is not None:
        if requested_device.startswith("cuda") and not torch_mod.cuda.is_available():
            raise RuntimeError(
                f"{requested_device} requested but torch.cuda.is_available() is false"
            )
        return requested_device
    return "cuda" if torch_mod.cuda.is_available() else "cpu"


def _read_backbone_metadata(backbone_path: Path) -> dict | None:
    """Read optional architecture metadata sidecar written by BackboneTrainer."""
    meta_path = backbone_path.with_suffix(".meta.json")
    if not meta_path.is_file():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


class BackboneManager:
    """Manages a single shared DINOv2 backbone for all cameras.

    Thread-safe singleton pattern. The backbone is loaded once and its
    features are shared. Upgrade swaps atomically.
    """

    _instance: BackboneManager | None = None
    _creation_lock = threading.Lock()

    def __init__(self):
        self._backbone = None
        self._backbone_version: str | None = None
        self._backbone_path: Path | None = None
        self._backbone_metadata: dict | None = None
        self._device: str = "cpu"
        self._lock = threading.Lock()
        self._loaded = False

    @classmethod
    def get_instance(cls) -> BackboneManager:
        """Get or create the singleton BackboneManager."""
        if cls._instance is not None:
            return cls._instance
        with cls._creation_lock:
            if cls._instance is None:
                cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Reset the singleton (for testing)."""
        cls._instance = None

    def load(
        self,
        backbone_path: Path,
        backbone_version: str,
        *,
        device: str | None = None,
    ) -> bool:
        """Load a DINOv2 backbone safely. Returns True on success.

        Uses ``weights_only=True`` to avoid arbitrary pickle execution. When a
        ``state_dict`` mapping (as produced by ``BackboneTrainer``) is loaded,
        reconstructs the matching DINOv2 module and loads weights strictly.
        Non-module arbitrary objects are rejected cleanly instead of crashing
        with ``AttributeError: ... has no attribute 'eval'``.
        """
        try:
            import torch

            logger.info(
                "backbone_manager.loading",
                path=str(backbone_path),
                version=backbone_version,
            )

            target_device = _resolve_device(torch, device)
            metadata = _read_backbone_metadata(backbone_path)
            version_arch = backbone_version.split("-")[0]

            if metadata and metadata.get("backbone_type"):
                meta_arch = str(metadata["backbone_type"])
                if version_arch.startswith("dinov2_") and meta_arch != version_arch:
                    raise ValueError(
                        f"Backbone metadata architecture '{meta_arch}' does not match "
                        f"requested version '{backbone_version}'"
                    )
                arch = meta_arch
            else:
                arch = version_arch

            if backbone_path.suffix in (".bin", ".pt", ".pth"):
                loaded = torch.load(
                    backbone_path,
                    map_location=target_device,
                    weights_only=True,
                )
                if isinstance(loaded, Mapping):
                    state_dict = (
                        loaded["state_dict"]
                        if "state_dict" in loaded and isinstance(loaded["state_dict"], Mapping)
                        else loaded
                    )
                    if not state_dict:
                        raise ValueError("Backbone state_dict is empty")
                    if "backbone_type" in loaded and isinstance(loaded["backbone_type"], str):
                        arch = loaded["backbone_type"]
                    backbone = torch.hub.load(
                        "facebookresearch/dinov2",
                        arch,
                        pretrained=False,
                    )
                    backbone.load_state_dict(state_dict, strict=True)
                    backbone = backbone.to(target_device)
                elif callable(getattr(loaded, "eval", None)):
                    backbone = loaded
                else:
                    raise TypeError(
                        "Loaded backbone artifact must be a state_dict or torch module "
                        f"with eval(), got {type(loaded).__name__}"
                    )
            else:
                # torch.hub.load always loads to CPU; move after
                backbone = torch.hub.load(
                    "facebookresearch/dinov2", arch,
                )
                backbone = backbone.to(target_device)

            backbone.eval()

            with self._lock:
                self._backbone = backbone
                self._backbone_version = backbone_version
                self._backbone_path = backbone_path
                self._backbone_metadata = metadata
                self._device = target_device
                self._loaded = True

            logger.info(
                "backbone_manager.loaded",
                version=backbone_version,
                device=target_device,
            )
            return True

        except Exception as e:
            logger.error("backbone_manager.load_failed", error=str(e))
            return False

    def upgrade(
        self,
        new_backbone_path: Path,
        new_version: str,
        *,
        device: str | None = None,
    ) -> bool:
        """Upgrade backbone atomically, preserving the current device by default.

        Old backbone is kept until swap succeeds; all cameras automatically use
        the new backbone on their next frame.
        """
        with self._lock:
            old_backbone = self._backbone
            old_version = self._backbone_version
            old_path = self._backbone_path
            old_metadata = self._backbone_metadata
            old_device = self._device
            target_device = device if device is not None else (
                self._device if self._loaded else None
            )

        success = self.load(new_backbone_path, new_version, device=target_device)
        if not success and old_backbone is not None:
            with self._lock:
                self._backbone = old_backbone
                self._backbone_version = old_version
                self._backbone_path = old_path
                self._backbone_metadata = old_metadata
                self._device = old_device
            logger.warning("backbone_manager.upgrade_rollback", version=old_version)

        return success

    def get_backbone(self):
        """Get the loaded backbone model. Thread-safe."""
        with self._lock:
            return self._backbone

    @property
    def version(self) -> str | None:
        return self._backbone_version

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def validate_head_compatibility(self, head_backbone_ref: str | None) -> None:
        """Validate a head is compatible with the loaded backbone.

        Raises BackboneIncompatibleError if mismatched.
        """
        if head_backbone_ref is None:
            return

        if self._backbone_version is None:
            raise BackboneIncompatibleError(
                f"Head requires backbone {head_backbone_ref}, but no backbone is loaded"
            )

        if head_backbone_ref != self._backbone_version:
            raise BackboneIncompatibleError(
                f"Head requires backbone {head_backbone_ref}, "
                f"but loaded backbone is {self._backbone_version}"
            )


class HeadDetector:
    """Lightweight per-camera anomaly head that uses shared backbone features.

    Only loads the small head weights (few MB). Relies on BackboneManager
    for feature extraction.
    """

    def __init__(
        self,
        head_path: Path,
        camera_id: str,
        backbone_ref: str | None = None,
        threshold: float = 0.5,
        device: str | None = None,
    ):
        self._head_path = head_path
        self._camera_id = camera_id
        self._backbone_ref = backbone_ref
        self._threshold = threshold
        self._device: str | None = device
        self._head = None
        self._lock = threading.Lock()
        self._loaded = False

    def _prepare_head_artifact(self, loaded: object, device: str) -> object:
        """Move loaded head module or state_dict onto ``device`` and set eval mode."""
        if callable(getattr(loaded, "to", None)) and callable(getattr(loaded, "eval", None)):
            prepared = loaded.to(device)
            prepared.eval()
            return prepared
        if isinstance(loaded, Mapping):
            return {
                key: (value.to(device) if callable(getattr(value, "to", None)) else value)
                for key, value in loaded.items()
            }
        raise TypeError(
            "Loaded head artifact must be a state_dict or torch module "
            f"with to()/eval(), got {type(loaded).__name__}"
        )

    def load(self) -> bool:
        """Load the head weights. Validates backbone compatibility first."""
        try:
            manager = BackboneManager.get_instance()
            manager.validate_head_compatibility(self._backbone_ref)

            import torch

            device = _resolve_device(torch, self._device)
            head_weights = torch.load(
                self._head_path, map_location="cpu", weights_only=True,
            )
            head_weights = self._prepare_head_artifact(head_weights, device)

            with self._lock:
                self._head = head_weights
                self._device = device
                self._loaded = True

            logger.info(
                "head_detector.loaded",
                camera_id=self._camera_id,
                path=str(self._head_path),
                device=device,
            )
            return True

        except BackboneIncompatibleError:
            raise
        except Exception as e:
            logger.error(
                "head_detector.load_failed",
                camera_id=self._camera_id,
                error=str(e),
            )
            return False

    def hot_reload(self, new_head_path: Path, backbone_ref: str | None = None) -> bool:
        """Hot-reload the head weights onto ``self._device`` in eval mode. Atomic swap."""
        manager = BackboneManager.get_instance()
        manager.validate_head_compatibility(backbone_ref or self._backbone_ref)

        try:
            import torch

            device = _resolve_device(torch, self._device)
            new_head = torch.load(
                new_head_path, map_location="cpu", weights_only=True,
            )
            new_head = self._prepare_head_artifact(new_head, device)

            with self._lock:
                self._head = new_head
                self._head_path = new_head_path
                self._device = device
                self._loaded = True
                if backbone_ref:
                    self._backbone_ref = backbone_ref

            logger.info(
                "head_detector.hot_reloaded",
                camera_id=self._camera_id,
                path=str(new_head_path),
                device=device,
            )
            return True

        except Exception as e:
            logger.error(
                "head_detector.hot_reload_failed",
                camera_id=self._camera_id,
                error=str(e),
            )
            return False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def camera_id(self) -> str:
        return self._camera_id

    @property
    def backbone_ref(self) -> str | None:
        return self._backbone_ref
