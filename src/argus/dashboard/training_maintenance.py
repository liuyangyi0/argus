"""Pure ASGI exclusion for legacy ad-hoc compute in training maintenance."""

from argus.dashboard.api_response import api_conflict


class TrainingMaintenanceMiddleware:
    def __init__(self, app, *, enabled=False, compute_admission=None, maintenance_check=None,
                 require_compute_authority=False):
        self.app, self.enabled = app, enabled is True
        self.compute_admission = compute_admission
        self.maintenance_check = maintenance_check
        self.require_compute_authority = require_compute_authority

    @staticmethod
    def _executes_model(path):
        path = path.rstrip("/")
        if path in {
            "/api/models/batch-inference", "/api/models/ab-live-compare", "/api/models/backbone/upgrade",
            "/api/baseline/compare", "/api/baseline/job", "/api/baseline/capture",
        }:
            return True
        parts = path.strip("/").split("/")
        return len(parts) == 4 and parts[:2] == ["api", "models"] and parts[-1] in {"reexport", "recalibrate"}

    @staticmethod
    def _is_legacy_compute_prefix(path: str) -> bool:
        return any(
            path == prefix or path.startswith(prefix + "/")
            for prefix in ("/api/models", "/api/baseline", "/api/config")
        )

    @staticmethod
    def _is_maintenance_only_blocked_path(path: str) -> bool:
        normalized = path.rstrip("/")
        if normalized == "/api/training-jobs" or normalized.startswith("/api/training-jobs/"):
            return True
        if normalized == "/api/labeling/trigger-retrain":
            return True
        parts = normalized.strip("/").split("/")
        # /api/scene-workflow/{camera_id}/workflows/{workflow_id}/{baseline-jobs|training-jobs}
        if (
            len(parts) == 6
            and parts[:2] == ["api", "scene-workflow"]
            and parts[3] == "workflows"
            and parts[5] in {"baseline-jobs", "training-jobs"}
        ):
            return True
        return False

    def _is_maintenance_active(self) -> bool:
        maintenance = self.enabled
        if not maintenance and self.maintenance_check is not None:
            try:
                maintenance = self.maintenance_check() is not False
            except Exception:
                maintenance = True
        return maintenance

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] not in {"GET", "HEAD", "OPTIONS"}:
            path = scope.get("path", "")
            # These older workflows can construct a detector/trainer or load
            # auxiliary weights independently of managed task workers. Keep
            # new task data/approval/queue and camera source operations usable.
            if self._is_legacy_compute_prefix(path):
                maintenance = self._is_maintenance_active()
                if maintenance:
                    response = api_conflict("独占训练维护模式禁止旧模型计算或配置热更新；请以普通配置重启后操作")
                elif self.require_compute_authority and self.compute_admission is None and self._executes_model(path):
                    response = api_conflict("模型计算缺少已装配的资源所有权，不能绕过主机计算互斥")
                elif self.compute_admission is not None and self.compute_admission() is not True:
                    response = api_conflict("另一 Argus 实例持有计算资源；当前实例不能加载或执行模型")
                else:
                    response = None
                if response is not None:
                    await response(scope, receive, send)
                    return
            elif self._is_maintenance_only_blocked_path(path) and self._is_maintenance_active():
                response = api_conflict("独占训练维护模式禁止提交旧训练或场景基线任务；请以普通配置重启后操作")
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)
