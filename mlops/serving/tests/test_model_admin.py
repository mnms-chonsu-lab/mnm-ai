"""모델 관리(ADM-10) 테스트. MLflow 는 REST 를 흉내 내는 가짜 서버(httpx MockTransport)로 바꾼다.

실제 MLflow 서버와 REST 주소가 맞는지는 README 의 로컬 확인(mlflow 3.18 서버)으로 본다.
"""

from __future__ import annotations

import json

import httpx
import jsonschema
import pytest
from fastapi.testclient import TestClient

from mlops.serving import app as app_mod
from mlops.serving.config import Settings
from mlops.serving.model_admin import MlflowRegistry, ModelAdmin
from mlops.serving.models import Models

from mlops.serving.tests.test_app import FakeEmbedder, H, KB, STORAGE, TOKEN, fake_detector, png_bytes, schema, storage

BEHAVIOR_MV = "yolo11s-960-adaptA"


class FakeMlflow:
    """registered-models/get · model-versions/search · runs/get · alias · set-tag 만 흉내 낸다."""

    def __init__(self):
        self.models = {
            "part_check_siglip2": {"aliases": {"serving": "2"}, "tags": {}, "versions": {
                "1": {"tags": {"model_version": "siglip2-b384-zs-A_simple-v1", "mnm.second_opinion": "false",
                               "mnm.match_threshold": "0.0"}, "run_id": "r1"},
                "2": {"tags": {"model_version": "siglip2-b384-zs-A_simple-v1+recheck",
                               "mnm.second_opinion": "true", "mnm.match_threshold": "0.0"}, "run_id": "r2"},
            }},
            "behavior_yolo11s": {"aliases": {"serving": "1"}, "tags": {}, "versions": {
                "1": {"tags": {"model_version": BEHAVIOR_MV}, "run_id": "r3"},
                "2": {"tags": {"model_version": "yolo11s-960-adaptB"}, "run_id": ""},
            }},
        }
        self.runs = {
            "r1": {"eval405_pass_rate_requested_part": 0.886, "eval405_false_pass_rate_other_part": 0.038},
            "r2": {"eval405_pass_rate_requested_part": 0.936, "eval405_false_pass_rate_other_part": 0.053},
            "r3": {"test_macro_f1": 0.857},
        }
        self.down = False
        self.calls: list[tuple[str, str]] = []

    def handler(self, req: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("down")
        path = req.url.path.removeprefix("/api/2.0/mlflow/")
        self.calls.append((req.method, path))
        q = dict(req.url.params)
        body = json.loads(req.content) if req.content else {}
        if path == "registered-models/get":
            m = self.models.get(q["name"])
            if m is None:
                return httpx.Response(404, json={"error_code": "RESOURCE_DOES_NOT_EXIST"})
            return httpx.Response(200, json={"registered_model": {
                "name": q["name"],
                "aliases": [{"alias": a, "version": v} for a, v in m["aliases"].items()],
                "tags": [{"key": k, "value": v} for k, v in m["tags"].items()]}})
        if path == "model-versions/search":
            name = q["filter"].split("'")[1]
            vs = self.models[name]["versions"]
            return httpx.Response(200, json={"model_versions": [
                {"name": name, "version": k, "run_id": v["run_id"], "creation_timestamp": 1764460800000,
                 "tags": [{"key": a, "value": b} for a, b in v["tags"].items()]} for k, v in vs.items()]})
        if path == "runs/get":
            r = self.runs.get(q["run_id"])
            if r is None:
                return httpx.Response(404, json={"error_code": "RESOURCE_DOES_NOT_EXIST"})
            return httpx.Response(200, json={"run": {"data": {
                "metrics": [{"key": k, "value": v} for k, v in r.items()],
                "tags": [{"key": "mnm.condition", "value": "405장"}]}}})
        if path == "registered-models/alias" and req.method == "POST":
            self.models[body["name"]]["aliases"][body["alias"]] = str(body["version"])
            return httpx.Response(200, json={})
        if path == "registered-models/set-tag":
            self.models[body["name"]]["tags"][body["key"]] = body["value"]
            return httpx.Response(200, json={})
        return httpx.Response(404, json={"error_code": "ENDPOINT_NOT_FOUND"})


class FakeVision:
    model_version = "vision-fake"

    def __init__(self, part: str = "none"):
        self.part = part
        self.calls = 0

    def classify(self, img, timeout_sec=None):
        self.calls += 1
        return self.part, 0.9


@pytest.fixture
def mlflow():
    return FakeMlflow()


@pytest.fixture
def make(mlflow):
    def _make(registry: bool = True, vision=None, vision_factory=None):
        models = Models(embedder=FakeEmbedder(), detector=fake_detector, kb=KB,
                        http=storage({"/b/cow.png": png_bytes()}), vision=vision)
        reg = MlflowRegistry("http://mlflow:5000", http=httpx.Client(transport=httpx.MockTransport(mlflow.handler)))
        admin = ModelAdmin(models, reg if registry else None, behavior_version=BEHAVIOR_MV,
                           vision_factory=vision_factory)
        admin.bootstrap()
        settings = Settings(internal_token=TOKEN, fetch_allowed_hosts=(STORAGE,))
        return TestClient(app_mod.create_app(settings=settings, models=models, admin=admin)), models, admin

    return _make


def part_req(part="mouth"):
    return {"image_url": f"https://{STORAGE}/b/cow.png", "requested_part": part}


# ---------------------------------------------------------------------------- 읽기
def test_list_models_matches_schema(make):
    c, _, _ = make()
    with c:
        r = c.get("/ai/admin/models", headers=H)
    assert r.status_code == 200
    jsonschema.validate(r.json(), schema("model_admin", "models_response"))
    body = r.json()
    assert body["registry"]["status"] == "ok"
    part = next(m for m in body["models"] if m["feature"] == "part_check")
    assert part["serving_version"] == "2" and part["applied_version"] == "2"
    v1, v2 = part["versions"]
    assert v1["config"] == {"second_opinion": False, "match_threshold": 0.0}
    assert v2["metrics"]["eval405_pass_rate_requested_part"] == 0.936
    assert v2["created_at"].endswith("Z")
    beh = next(m for m in body["models"] if m["feature"] == "behavior")
    assert [v["switchable"] for v in beh["versions"]] == [True, False]  # 다른 가중치는 이미지 배포 필요


def test_token_required(make):
    c, _, _ = make()
    with c:
        r = c.get("/ai/admin/models")
    assert r.status_code == 401
    assert r.json()["code"] == "MODEL-ADMIN-FAIL" and r.json()["detail"]["reason"] == "unauthorized"


def test_registry_down_list_still_answers(make, mlflow):
    c, _, _ = make()
    mlflow.down = True
    with c:
        r = c.get("/ai/admin/models", headers=H)
    assert r.status_code == 200
    assert r.json()["registry"] == {"status": "unavailable", "reason": "registry_unavailable"}
    assert next(m for m in r.json()["models"] if m["feature"] == "part_check")["applied_version"] == "2"


def test_bootstrap_registry_down_keeps_code_defaults(mlflow):
    mlflow.down = True
    models = Models(embedder=FakeEmbedder())
    reg = MlflowRegistry("http://mlflow:5000", http=httpx.Client(transport=httpx.MockTransport(mlflow.handler)))
    admin = ModelAdmin(models, reg)
    admin.bootstrap()  # 예외 없이 끝남
    assert admin.part.version is None and admin.part.second_opinion is True


def test_not_configured(make):
    c, _, _ = make(registry=False)
    with c:
        r = c.get("/ai/admin/models", headers=H)
        p = c.post("/ai/admin/models/part_check/serving", json={"version": "1"}, headers=H)
    assert r.json()["registry"] == {"status": "unavailable", "reason": "not_configured"}
    assert p.status_code == 503 and p.json()["detail"]["reason"] == "registry_unavailable"


# ---------------------------------------------------------------------------- 승격·되돌리기
def test_promote_changes_part_check_behavior_without_restart(make, mlflow):
    vision = FakeVision("none")  # 소가 아니라고 보는 Vision
    c, _, admin = make(vision=vision)
    with c:
        # v2 (재확인): SigLIP 2 는 mouth 라고 해도 Vision 이 none 이라 불통과
        r = c.post("/ai/part-check", json=part_req(), headers=H)
        assert r.json()["match"] is False and r.json()["fallback"] is True
        p = c.post("/ai/admin/models/part_check/serving", json={"version": "1"}, headers=H)
        assert p.status_code == 200
        jsonschema.validate(p.json(), schema("model_admin", "model"))
        assert p.json()["serving_version"] == "1" and p.json()["previous_version"] == "2"
        # v1 (재확인 없음): Vision 을 부르지 않고 SigLIP 2 결과 그대로 통과
        calls = vision.calls
        r = c.post("/ai/part-check", json=part_req(), headers=H)
        assert r.json()["match"] is True and r.json()["fallback"] is False
        assert vision.calls == calls
    assert mlflow.models["part_check_siglip2"]["aliases"] == {"serving": "1", "previous": "2"}
    assert admin.part.second_opinion is False


def test_rollback_goes_to_previous(make, mlflow):
    c, _, admin = make()
    with c:
        c.post("/ai/admin/models/part_check/serving", json={"version": "1"}, headers=H)
        r = c.post("/ai/admin/models/part_check/rollback", headers=H)
    assert r.status_code == 200
    assert r.json()["serving_version"] == "2" and r.json()["previous_version"] == "1"
    assert admin.part.version == "2" and admin.part.second_opinion is True


def test_rollback_without_previous(make):
    c, _, _ = make()
    with c:
        r = c.post("/ai/admin/models/part_check/rollback", headers=H)
    assert r.status_code == 409 and r.json()["detail"]["reason"] == "no_previous"


@pytest.mark.parametrize("feature, version, status, reason", [
    ("part_check", "9", 404, "not_found"),
    ("nope", "1", 404, "not_found"),
    ("behavior", "2", 409, "not_switchable"),
])
def test_promote_errors(make, mlflow, feature, version, status, reason):
    c, _, _ = make()
    with c:
        r = c.post(f"/ai/admin/models/{feature}/serving", json={"version": version}, headers=H)
    assert r.status_code == status and r.json()["detail"]["reason"] == reason
    jsonschema.validate(r.json(), schema("model_admin", "error"))
    assert mlflow.models["part_check_siglip2"]["aliases"] == {"serving": "2"}  # 아무것도 안 바뀜


def test_promote_bad_body(make):
    c, _, _ = make()
    with c:
        r = c.post("/ai/admin/models/part_check/serving", json={"version": "1", "x": 1}, headers=H)
    assert r.status_code == 422 and r.json()["code"] == "MODEL-ADMIN-FAIL"


def test_promote_registry_down_does_not_apply(make, mlflow):
    c, _, admin = make()
    mlflow.down = True
    with c:
        r = c.post("/ai/admin/models/part_check/serving", json={"version": "1"}, headers=H)
    assert r.status_code == 503
    assert admin.part.version == "2"  # MLflow 에 못 남기면 적용하지 않음


def test_part_check_log_shows_config_version(make, caplog):
    import logging
    c, _, _ = make()
    with caplog.at_level(logging.INFO, logger="mnm_ai.calls"), c:
        c.post("/ai/part-check", json=part_req(), headers=H)
    lines = [json.loads(r.message) for r in caplog.records if r.name == "mnm_ai.calls"]
    assert lines[-1]["result_summary"].endswith("cfg=v2")


# ---------------------------------------------------------------------------- 대체 경로
def test_fallback_off_and_on(make, mlflow):
    made = []

    def factory():
        made.append(1)
        return FakeVision("mouth")

    c, models, _ = make(vision=FakeVision("mouth"), vision_factory=factory)
    with c:
        r = c.put("/ai/admin/settings", json={"part_fallback_vision": False}, headers=H)
        assert r.status_code == 200 and r.json()["part_fallback_vision"] is False
        jsonschema.validate(r.json(), schema("model_admin", "settings"))
        assert models.vision is None
        assert c.get("/ai/admin/models", headers=H).json()["settings"]["part_fallback_vision"] is False
        r = c.put("/ai/admin/settings", json={"part_fallback_vision": True}, headers=H)
        assert r.json()["part_fallback_vision"] is True and models.vision is not None and made == [1]
    assert mlflow.models["part_check_siglip2"]["tags"]["mnm.part_fallback_vision"] == "1"


def test_fallback_state_survives_restart(make, mlflow):
    mlflow.models["part_check_siglip2"]["tags"]["mnm.part_fallback_vision"] = "0"
    _, models, _ = make(vision=FakeVision())  # 환경변수로 켜져 있어도 MLflow 에 꺼짐이 남아 있으면 꺼짐
    assert models.vision is None


def test_fallback_on_without_openai(make):
    c, _, _ = make(vision=None, vision_factory=None)
    with c:
        r = c.put("/ai/admin/settings", json={"part_fallback_vision": True}, headers=H)
    assert r.status_code == 409 and r.json()["detail"]["reason"] == "not_available"
