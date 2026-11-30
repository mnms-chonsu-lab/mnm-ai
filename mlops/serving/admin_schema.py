"""모델 관리(ADM-10) 입출력 형식. mnm-dev 는 이 형식을 따른다.

`python mlops/serving/admin_schema.py` 로 `schemas/model_admin.json` 을 다시 만든다.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Feature = Literal["part_check", "behavior"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ServingRequest(_Strict):
    version: str = Field(description="운영 버전으로 올릴 MLflow 모델 버전 번호 (예: \"2\")")


class SettingsRequest(_Strict):
    part_fallback_vision: bool = Field(description="부위 확인 대체·재확인 경로(OpenAI Vision) 켜기/끄기")


class Registry(_Strict):
    status: Literal["ok", "unavailable"] = Field(description="MLflow 연결 상태. unavailable 이어도 추론은 그대로 돈다")
    reason: Optional[str] = Field(description="unavailable 이유: not_configured · registry_unavailable · registry_error")


class Version(_Strict):
    version: str = Field(description="MLflow 모델 버전 번호")
    model_version: Optional[str] = Field(description="버전 태그 model_version (inference_log.model_version 과 같은 이름)")
    description: Optional[str] = Field(description="버전 설명 또는 학습·평가 run 이름")
    created_at: Optional[str] = Field(description="등록 시각 (ISO-8601 UTC)")
    metrics: dict[str, float] = Field(description="연결된 run 의 지표 그대로. 화면에 쓸 키는 README 표 참고")
    condition: Optional[str] = Field(description="지표 측정 조건 (run 태그 mnm.condition)")
    config: dict = Field(description="부위 확인: second_opinion·match_threshold / 행동 인식: weights_sha256")
    switchable: bool = Field(description="운영 버전으로 고를 수 있는지. false = 가중치가 달라 이미지 배포 필요")


class Model(_Strict):
    feature: Feature
    name: str = Field(description="MLflow 등록 모델 이름")
    serving_version: Optional[str] = Field(description="MLflow @serving 별칭 버전")
    previous_version: Optional[str] = Field(description="MLflow @previous 별칭 버전 (되돌리기 대상)")
    applied_version: Optional[str] = Field(description="AI 서버가 지금 실제로 적용한 버전. null = 코드 기본값")
    versions: list[Version]


class Settings(_Strict):
    part_fallback_vision: bool = Field(description="대체·재확인 경로가 지금 켜져 있는지 (서버 실제 상태)")
    part_fallback_available: bool = Field(description="켤 수 있는지 (OpenAI 키 있음)")


class ModelsResponse(_Strict):
    registry: Registry
    models: list[Model]
    settings: Settings


class AdminError(_Strict):
    code: Literal["MODEL-ADMIN-FAIL"]
    message: str
    detail: dict = Field(description="reason: unauthorized(401) · bad_request(422) · not_found(404) · "
                                     "not_switchable·no_previous·not_available(409) · registry_unavailable·registry_error(503)")


ENDPOINTS = {
    "GET /ai/admin/models": {"response": "models_response"},
    "POST /ai/admin/models/{feature}/serving": {"request": "serving_request", "response": "model"},
    "POST /ai/admin/models/{feature}/rollback": {"response": "model"},
    "PUT /ai/admin/settings": {"request": "settings_request", "response": "settings"},
}


def export(path: Path) -> None:
    doc = {
        "endpoints": ENDPOINTS,
        "serving_request": ServingRequest.model_json_schema(),
        "settings_request": SettingsRequest.model_json_schema(),
        "models_response": ModelsResponse.model_json_schema(),
        "model": Model.model_json_schema(),
        "settings": Settings.model_json_schema(),
        "error": AdminError.model_json_schema(),
    }
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[2] / "schemas" / "model_admin.json"
    export(out)
    print(f"저장: {out}")
