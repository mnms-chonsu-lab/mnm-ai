"""모델 관리 (명세 ADM-10 · A-S07 · REQ-OPS-05, mnm-dev#71).

어드민이 백엔드를 거쳐 부르는 기능 세 가지:
- 모델 목록: MLflow 모델 레지스트리의 버전·지표·운영 버전(@serving)·직전 버전(@previous)
- 승격·되돌리기: @serving 별칭을 바꾸고, 그 버전의 설정을 서버 재시작 없이 바로 적용
- 부위 확인 대체 경로(OpenAI Vision) 켜기·끄기

버전 = 설정 묶음
- 부위 확인은 제로샷이라 가중치가 없다. 버전마다 다른 것은 설정(모델 버전 태그 `mnm.second_opinion` ·
  `mnm.match_threshold`)이고, 승격하면 그 설정으로 바로 바뀐다.
- 행동 인식은 가중치가 이미지 안에 있다. 지금 올라온 가중치와 같은 버전(태그 `model_version`)만 운영 버전으로
  고를 수 있고, 다른 가중치는 이미지 배포가 필요하다 (`switchable: false`).

MLflow 가 꺼져 있어도 추론은 멈추지 않는다. 서버는 코드 기본값(지금 서비스 설정)으로 돌고, 목록은
`registry.status = unavailable` 로 알려 준다. 바꾸기(승격·되돌리기·켜기/끄기)는 MLflow 에 먼저 기록이 되어야
적용한다 (서버를 다시 켜도 같은 상태로 돌아오게).
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Optional

import httpx

logger = logging.getLogger("mnm_ai.serving")

# 기능 → MLflow 등록 모델 이름 (mlops/mlflow/log_existing.py · register_part_versions.py 와 같게)
REGISTERED = {"part_check": "part_check_siglip2", "behavior": "behavior_yolo11s"}
SERVING, PREVIOUS = "serving", "previous"
TAG_SECOND_OPINION = "mnm.second_opinion"
TAG_THRESHOLD = "mnm.match_threshold"
TAG_FALLBACK = "mnm.part_fallback_vision"  # 등록 모델 태그. 켜기/끄기를 재시작 뒤에도 유지


class AdminError(Exception):
    """모델 관리 오류. status: 404 모르는 모델·버전 / 409 바꿀 수 없음 / 503 MLflow 연결 안 됨."""

    def __init__(self, status: int, reason: str, message: str):
        super().__init__(message)
        self.status, self.reason, self.message = status, reason, message


# ---------------------------------------------------------------------------- MLflow REST
class MlflowRegistry:
    """MLflow 모델 레지스트리 REST 클라이언트 (읽기 + 별칭·태그 쓰기만). mlflow 패키지 없이 httpx 로 부른다."""

    def __init__(self, base_url: str, http: Optional[httpx.Client] = None, timeout_sec: float = 3.0):
        self.base = base_url.rstrip("/")
        self.http = http or httpx.Client(timeout=timeout_sec)

    def _call(self, method: str, path: str, **kw) -> dict:
        try:
            r = self.http.request(method, f"{self.base}/api/2.0/mlflow/{path}", **kw)
        except httpx.HTTPError as e:
            raise AdminError(503, "registry_unavailable", f"MLflow 연결 실패: {type(e).__name__}") from e
        if r.status_code == 404 or (r.status_code == 400 and "RESOURCE_DOES_NOT_EXIST" in r.text):
            raise AdminError(404, "not_found", "MLflow에 없는 모델·버전")
        if r.status_code >= 400:
            raise AdminError(503, "registry_error", f"MLflow 응답 {r.status_code}")
        return r.json() if r.content else {}

    def get_model(self, name: str) -> dict:
        return self._call("GET", "registered-models/get", params={"name": name}).get("registered_model", {})

    def versions(self, name: str) -> list[dict]:
        out = self._call("GET", "model-versions/search", params={"filter": f"name='{name}'", "max_results": 100})
        return out.get("model_versions", [])

    def run_metrics(self, run_id: str) -> tuple[dict[str, float], dict[str, str]]:
        if not run_id:
            return {}, {}
        try:
            run = self._call("GET", "runs/get", params={"run_id": run_id}).get("run", {})
        except AdminError as e:
            if e.status == 404:
                return {}, {}
            raise
        data = run.get("data", {})
        metrics = {m["key"]: m["value"] for m in data.get("metrics", [])}
        tags = {t["key"]: t["value"] for t in data.get("tags", [])}
        return metrics, tags

    def set_alias(self, name: str, alias: str, version: str) -> None:
        self._call("POST", "registered-models/alias", json={"name": name, "alias": alias, "version": version})

    def set_model_tag(self, name: str, key: str, value: str) -> None:
        self._call("POST", "registered-models/set-tag", json={"name": name, "key": key, "value": value})

    def close(self) -> None:
        self.http.close()


# ---------------------------------------------------------------------------- 서버 안 상태
@dataclass(frozen=True)
class PartConfig:
    """부위 확인 실행 설정. 기본값 = 코드 기본값 (MLflow 를 못 읽었을 때)."""

    second_opinion: bool = True
    threshold: float = 0.0
    version: Optional[str] = None  # 적용한 MLflow 버전. None = 코드 기본값

    @classmethod
    def from_tags(cls, tags: dict[str, str], version: str, default: "PartConfig") -> "PartConfig":
        so = tags.get(TAG_SECOND_OPINION)
        th = tags.get(TAG_THRESHOLD)
        return cls(
            second_opinion=default.second_opinion if so is None else so.strip().lower() in ("1", "true", "on"),
            threshold=default.threshold if th is None else float(th),
            version=version,
        )


def _tags(items: list[dict] | None) -> dict[str, str]:
    return {t["key"]: t["value"] for t in (items or [])}


def _aliases(model: dict) -> dict[str, str]:
    return {a["alias"]: str(a["version"]) for a in model.get("aliases", [])}


def _iso(ms: Any) -> Optional[str]:
    try:
        return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc).isoformat().replace("+00:00", "Z")
    except (TypeError, ValueError):
        return None


class ModelAdmin:
    """승격·되돌리기·대체 경로 상태를 들고 있다. 부위 확인 요청은 `part` 와 `models.vision` 을 읽는다.

    바꿀 때는 `part_lock` 을 잡아서, 처리 중인 부위 확인이 끝난 뒤 바뀐다 (한 요청 안에서 설정이 섞이지 않음).
    """

    def __init__(self, models: Any, registry: Optional[MlflowRegistry],
                 behavior_version: str = "", vision_factory: Optional[Callable[[], Any]] = None):
        self.models = models
        self.registry = registry
        self.behavior_version = behavior_version
        self.vision_factory = vision_factory
        self.part = PartConfig()
        self.behavior_applied: Optional[str] = None
        self._write = threading.Lock()  # 바꾸기 요청끼리 순서대로

    # ------------------------------------------------------------ 시작
    def bootstrap(self) -> None:
        """서버 시작 때 MLflow @serving 설정과 대체 경로 상태를 읽어 적용. 실패해도 코드 기본값으로 계속."""
        if self.registry is None:
            logger.warning("MLFLOW_TRACKING_URI 가 비어 있어 모델 관리(ADM-10)를 코드 기본값으로 둡니다")
            return
        try:
            part = self.registry.get_model(REGISTERED["part_check"])
            serving = _aliases(part).get(SERVING)
            if serving:
                self.part = self._part_config(serving)
            fb = _tags(part.get("tags")).get(TAG_FALLBACK)
            if fb is not None:
                self._apply_fallback(fb == "1")
            beh = _aliases(self.registry.get_model(REGISTERED["behavior"])).get(SERVING)
            self.behavior_applied = beh
            logger.info("모델 관리: 부위 확인 v%s 적용 (재확인 %s, 기준 %.2f), 대체 경로 %s",
                        self.part.version, self.part.second_opinion, self.part.threshold,
                        "켜짐" if self.models.vision is not None else "꺼짐")
        except AdminError as e:
            logger.warning("모델 관리: MLflow 를 못 읽어 코드 기본값으로 둡니다 (%s)", e.message)

    # ------------------------------------------------------------ 읽기
    def snapshot(self) -> dict:
        settings = {"part_fallback_vision": self.models.vision is not None,
                    "part_fallback_available": self._vision_possible()}
        if self.registry is None:
            return {"registry": {"status": "unavailable", "reason": "not_configured"},
                    "models": [self._offline_entry("part_check"), self._offline_entry("behavior")],
                    "settings": settings}
        try:
            entries = [self._entry(f) for f in REGISTERED]
        except AdminError as e:
            return {"registry": {"status": "unavailable", "reason": e.reason},
                    "models": [self._offline_entry("part_check"), self._offline_entry("behavior")],
                    "settings": settings}
        return {"registry": {"status": "ok", "reason": None}, "models": entries, "settings": settings}

    def _offline_entry(self, feature: str) -> dict:
        applied = self.part.version if feature == "part_check" else self.behavior_applied
        return {"feature": feature, "name": REGISTERED[feature], "serving_version": None,
                "previous_version": None, "applied_version": applied, "versions": []}

    def _entry(self, feature: str) -> dict:
        name = REGISTERED[feature]
        model = self.registry.get_model(name)
        aliases = _aliases(model)
        versions = []
        for v in sorted(self.registry.versions(name), key=lambda x: int(x["version"])):
            tags = _tags(v.get("tags"))
            metrics, run_tags = self.registry.run_metrics(v.get("run_id", ""))
            versions.append({
                "version": str(v["version"]),
                "model_version": tags.get("model_version"),
                "description": v.get("description") or run_tags.get("mlflow.runName"),
                "created_at": _iso(v.get("creation_timestamp")),
                "metrics": metrics,
                "condition": run_tags.get("mnm.condition"),
                "config": self._config_view(feature, tags),
                "switchable": self._switchable(feature, tags),
            })
        applied = self.part.version if feature == "part_check" else self.behavior_applied
        return {"feature": feature, "name": name, "serving_version": aliases.get(SERVING),
                "previous_version": aliases.get(PREVIOUS), "applied_version": applied, "versions": versions}

    def _config_view(self, feature: str, tags: dict[str, str]) -> dict:
        if feature == "part_check":
            c = PartConfig.from_tags(tags, "", PartConfig())
            return {"second_opinion": c.second_opinion, "match_threshold": c.threshold}
        return {"weights_sha256": tags.get("weights_sha256")}

    def _switchable(self, feature: str, tags: dict[str, str]) -> bool:
        if feature == "part_check":
            return True
        # 행동 인식은 가중치가 이미지 안에 있다. 지금 올라온 가중치와 같은 버전만 고를 수 있다
        return bool(self.behavior_version) and tags.get("model_version") == self.behavior_version

    def _part_config(self, version: str) -> PartConfig:
        name = REGISTERED["part_check"]
        v = next((x for x in self.registry.versions(name) if str(x["version"]) == str(version)), None)
        if v is None:
            raise AdminError(404, "not_found", f"{name} v{version} 없음")
        return PartConfig.from_tags(_tags(v.get("tags")), str(version), PartConfig())

    # ------------------------------------------------------------ 바꾸기
    def promote(self, feature: str, version: str) -> dict:
        """version 을 운영 버전(@serving)으로. 직전 운영 버전은 @previous 로 남긴다 (되돌리기용)."""
        reg = self._need_registry()
        if feature not in REGISTERED:
            raise AdminError(404, "not_found", f"모르는 모델: {feature}")
        name = REGISTERED[feature]
        with self._write:
            v = next((x for x in reg.versions(name) if str(x["version"]) == str(version)), None)
            if v is None:
                raise AdminError(404, "not_found", f"{name} v{version} 없음")
            if not self._switchable(feature, _tags(v.get("tags"))):
                raise AdminError(409, "not_switchable", "이 버전은 가중치가 달라 이미지 배포가 필요해요")
            current = _aliases(reg.get_model(name)).get(SERVING)
            new_cfg = self._part_config(version) if feature == "part_check" else None
            if current and current != str(version):
                reg.set_alias(name, PREVIOUS, current)
            reg.set_alias(name, SERVING, str(version))
            self._apply(feature, str(version), new_cfg)
            logger.info("모델 관리: %s 운영 버전 v%s → v%s", name, current, version)
            return self._entry(feature)

    def rollback(self, feature: str) -> dict:
        """@previous 버전으로 되돌린다. 되돌린 뒤에는 방금까지의 운영 버전이 @previous 가 된다."""
        reg = self._need_registry()
        if feature not in REGISTERED:
            raise AdminError(404, "not_found", f"모르는 모델: {feature}")
        prev = _aliases(reg.get_model(REGISTERED[feature])).get(PREVIOUS)
        if not prev:
            raise AdminError(409, "no_previous", "되돌릴 직전 버전이 없어요")
        return self.promote(feature, prev)

    def set_fallback(self, on: bool) -> dict:
        reg = self._need_registry()
        if on and not self._vision_possible():
            raise AdminError(409, "not_available", "OpenAI 키가 없어 대체 경로를 켤 수 없어요")
        with self._write:
            reg.set_model_tag(REGISTERED["part_check"], TAG_FALLBACK, "1" if on else "0")
            self._apply_fallback(on)
            logger.info("모델 관리: 부위 확인 대체 경로 %s", "켜짐" if on else "꺼짐")
        return {"part_fallback_vision": self.models.vision is not None,
                "part_fallback_available": self._vision_possible()}

    def _apply(self, feature: str, version: str, part_cfg: Optional[PartConfig]) -> None:
        if feature == "part_check":
            with self.models.part_lock:
                self.part = part_cfg
        else:
            self.behavior_applied = version

    def _apply_fallback(self, on: bool) -> None:
        with self.models.part_lock:
            if not on:
                self.models.vision = None
            elif self.models.vision is None and self.vision_factory is not None:
                self.models.vision = self.vision_factory()

    def _vision_possible(self) -> bool:
        return self.models.vision is not None or self.vision_factory is not None

    def _need_registry(self) -> MlflowRegistry:
        if self.registry is None:
            raise AdminError(503, "registry_unavailable", "MLFLOW_TRACKING_URI 가 설정되지 않음")
        return self.registry

    def close(self) -> None:
        if self.registry is not None:
            self.registry.close()


def vision_factory_for(models: Any) -> Optional[Callable[[], Any]]:
    """OpenAI 클라이언트가 있으면 대체 경로를 새로 만들 수 있다 (키가 없으면 켜기 불가)."""
    if models.openai is None:
        return None
    from part_check_siglip2.part_check import VisionFallback

    return lambda: VisionFallback(models.openai)
