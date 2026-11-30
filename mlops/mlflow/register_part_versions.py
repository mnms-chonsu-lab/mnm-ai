"""부위 확인 버전 2개를 모델 관리(ADM-10)에서 고를 수 있게 MLflow 에 등록한다 (mnm-dev#71).

부위 확인은 제로샷이라 가중치가 없다. 버전 = 실행 설정이다. AI 서버는 @serving 버전의 태그
(`mnm.second_opinion` · `mnm.match_threshold`)를 읽어 바로 적용한다 (mlops/serving/model_admin.py).

| 버전 | 설정 | 지표 (dataset_v1 405장, 같은 사진 비교) | 출처 |
| --- | --- | --- | --- |
| v1 | SigLIP 2만 (재확인 없음) | 맞는 부위 통과 0.886 · 다른 부위 잘못 통과 0.038 | mnm-ai#23 본문 |
| v2 | SigLIP 2 + OpenAI Vision 항상 재확인, none 이면 불통과 | 0.936 · 0.053 | mnm-ai#23 댓글 (#25 동시 호출) |

- v1 은 log_existing.py 가 이미 등록한 버전이다. 태그·405장 지표만 더한다 (값은 다시 계산하지 않음).
- v2 는 새 run 으로 기록하고 등록한다. 지금 서비스가 v2 로 돌고 있어서 @serving = v2, @previous = v1 로 둔다.
- 대체 경로 상태 태그(`mnm.part_fallback_vision`)가 없으면 지금 스테이징 값(켜짐, 1)으로 둔다.
- 여러 번 실행해도 기록이 늘지 않는다 (`mnm.key` 로 찾음). 별칭·상태 태그가 이미 있으면 바꾸지 않는다.

    MLFLOW_TRACKING_URI=http://127.0.0.1:5000 \
    SERVING_IMAGE=ghcr.io/mnms-chonsu-lab/mnm-ai-inference:<커밋 SHA> \
    python mlops/mlflow/register_part_versions.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
from log_existing import PART_CONFIG, PART_MODEL_VERSION, find_run  # noqa: E402

NAME = "part_check_siglip2"
EXPERIMENT = "part_check_siglip2"
V1_KEY = "part/2nd/siglip2-b384"
V2_KEY = "part/3rd/siglip2+vision-recheck"
EVAL405 = ("dataset_v1 405장(입 218·유방 75·발굽 41·옆모습 71), Colab T4, gpt-5.4-mini, "
           "사진마다 요청 부위 4개로 판정 (맞는 부위 404회 · 다른 부위 1,212회)")

V1_TAGS = {"mnm.second_opinion": "false", "mnm.match_threshold": "0.0"}
V1_EVAL = {"eval405_pass_rate_requested_part": 0.886, "eval405_false_pass_rate_other_part": 0.038,
           "eval405_openai_call_rate": 0.0}

V2_MODEL_VERSION = PART_MODEL_VERSION + "+recheck"
V2_TAGS = {"model_version": V2_MODEL_VERSION, "vision_model_version": "gpt-5.4-mini+vision-v2",
           "hf_model": PART_CONFIG["model"], "mnm.second_opinion": "true", "mnm.match_threshold": "0.0"}
V2_PARAMS = {"model": PART_CONFIG["model"], "prompt_set": "A_simple", "match_threshold": 0.0,
             "second_opinion": "always", "vision_model": "gpt-5.4-mini", "none_blocks_pass": "true",
             "parallel_vision": "true"}
V2_EVAL = {"eval405_pass_rate_requested_part": 0.936, "eval405_false_pass_rate_other_part": 0.053,
           "eval405_openai_call_rate": 1.0, "openai_latency_s_p50": 0.76, "openai_latency_s_p95": 1.01}
V2_DESC = "SigLIP 2 + OpenAI Vision 항상 재확인 (소가 아니면 none → 불통과). mnm-ai#23·#25"


def main() -> int:
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        print("MLFLOW_TRACKING_URI 가 비어 있어요", file=sys.stderr)
        return 2
    image = os.environ.get("SERVING_IMAGE", "")
    client = MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT)
    if exp is None:
        print("part_check_siglip2 실험이 없어요. log_existing.py 를 먼저 실행하세요", file=sys.stderr)
        return 3
    versions = client.search_model_versions(f"name = '{NAME}'")

    # v1: log_existing.py 가 등록한 버전에 설정 태그 + 405장 지표
    r1 = find_run(client, exp.experiment_id, V1_KEY)
    v1 = next((v for v in versions if r1 and v.run_id == r1.info.run_id), None)
    if v1 is None:
        print(f"{NAME} v1 (run {V1_KEY}) 이 없어요. log_existing.py 를 먼저 실행하세요", file=sys.stderr)
        return 3
    for k, val in V1_TAGS.items():
        client.set_model_version_tag(NAME, v1.version, k, val)
    if "eval405_pass_rate_requested_part" not in r1.data.metrics:
        for k, val in V1_EVAL.items():
            client.log_metric(r1.info.run_id, k, val)
        client.set_tag(r1.info.run_id, "mnm.condition_eval405", EVAL405 + ". 출처 mnm-ai#23 본문")
        print(f"  v{v1.version}: 405장 지표 추가")
    print(f"  v{v1.version}: 재확인 없음 (SigLIP 2만)")

    # v2: 새 run + 설정 파일 + 등록
    r2 = find_run(client, exp.experiment_id, V2_KEY)
    if r2 is None:
        with mlflow.start_run(experiment_id=exp.experiment_id, run_name="3차: SigLIP 2 + Vision 항상 재확인 — 서비스 중") as run:
            mlflow.set_tags({"mnm.key": V2_KEY, "mnm.source": "mnm-ai#23 댓글 · #25",
                             "mnm.condition": EVAL405 + ". v1 과 같은 사진으로 비교",
                             "mnm.recorded": "기존 실험 결과 옮겨 적음 (재계산 아님)"})
            mlflow.log_params(V2_PARAMS)
            mlflow.log_metrics(V2_EVAL)
            with tempfile.TemporaryDirectory() as d:
                cfg = Path(d) / "part_check_config.json"
                cfg.write_text(json.dumps({**PART_CONFIG, "second_opinion": True, "model_version": V2_MODEL_VERSION},
                                          ensure_ascii=False, indent=2), encoding="utf-8")
                mlflow.log_artifact(str(cfg), artifact_path="config")
            run_id = run.info.run_id
        print("  기록: v2 run (지표 5개, 설정 파일)")
    else:
        run_id = r2.info.run_id
        print("  건너뜀 (이미 있음): v2 run")
    v2 = next((v for v in versions if v.run_id == run_id), None)
    if v2 is None:
        v2 = client.create_model_version(NAME, f"runs:/{run_id}/config", run_id=run_id,
                                         tags={**V2_TAGS, "serving_image": image}, description=V2_DESC)
        print(f"  등록: {NAME} v{v2.version}")
    else:
        print(f"  건너뜀 (이미 등록): {NAME} v{v2.version}")

    # 별칭: 처음 한 번만 (이후는 어드민 승격·되돌리기가 바꾼다)
    model = client.get_registered_model(NAME)
    if model.aliases.get("previous") is None:
        client.set_registered_model_alias(NAME, "serving", v2.version)
        client.set_registered_model_alias(NAME, "previous", v1.version)
        print(f"  별칭: @serving → v{v2.version}, @previous → v{v1.version}")
    else:
        print(f"  별칭 그대로: @serving v{model.aliases.get('serving')}, @previous v{model.aliases['previous']}")
    if "mnm.part_fallback_vision" not in model.tags:
        client.set_registered_model_tag(NAME, "mnm.part_fallback_vision", "1")
        print("  대체 경로 상태: 켜짐 (스테이징 PART_FALLBACK_VISION=1)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
