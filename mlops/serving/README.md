# mlops/serving

AI 기능 6개를 내부 API로 여는 FastAPI 서버입니다. `services/api`(Spring)가 같은 Docker 네트워크 안에서 부릅니다. 외부(nginx)로는 열지 않습니다.

- **담당**: @dooooing
- **명세**: mnm-dev `docs/api/ai-internal.yaml` (주소·상태 코드·시간 제한) · `schemas/` (요청·응답 형식)

## 구조

| 파일 | 내용 |
| --- | --- |
| `app.py` | 주소 7개, 토큰 검사, 서버 시간 제한, 오류 → 상태 코드 |
| `models.py` | 시작할 때 1회 불러오는 모델·OpenAI 클라이언트·지식베이스 |
| `fetch.py` | 사진·영상 주소(Object Storage 서명 URL)에서 파일 받기 |
| `errors.py` | 기능별 `detail.reason` → HTTP 상태 코드 |
| `inference_log.py` | AI 호출 기록 → DB `inference_log` (백그라운드 쓰기) |
| `call_window.py` | 최근 5분 호출 수·실패 수 (`/health` `calls_5m`, 알람용) |
| `config.py` | 환경변수 |
| `model_admin.py` | 모델 관리(ADM-10): MLflow 운영 버전 읽기·승격·되돌리기, 대체 경로 켜기/끄기 |
| `admin_schema.py` | 모델 관리 입출력 형식 → `schemas/model_admin.json` |

기능 로직은 새로 만들지 않고 `agents/`·`inference/`의 진입 함수를 `common.call_ai`로 감싸 부릅니다.

| 주소 | 부르는 함수 | 입력 처리 |
| --- | --- | --- |
| `POST /ai/stt` | `farm_router.transcribe` | 업로드 파일 → 임시 파일 |
| `POST /ai/route` | `farm_router.route` | JSON 그대로 |
| `POST /ai/part-check` | `part_check_siglip2.check_part` | `image_url` → 바이트 |
| `POST /ai/behavior` | `behavior_yolo11s.analyze_video` | `video_url` → 임시 파일 |
| `POST /ai/guide` | `guide_rag.guide` | `GUIDE_KB_PATH` 조항 목록 사용 |
| `POST /ai/summary` | `receiver_copilot.summarize` | JSON 그대로 |
| `GET /ai/admin/models` · `POST /ai/admin/models/{feature}/serving` · `POST /ai/admin/models/{feature}/rollback` · `PUT /ai/admin/settings` | `model_admin.ModelAdmin` | 아래 "모델 관리" |
| `GET /health` | — | 토큰 없이 열림. 불러온 모델 버전과 못 불러온 이유, `inference_log` 기록 상태, 최근 5분 호출 수·실패 수(`calls_5m`) |

## 실행

```bash
# 저장소 루트에서
pip install -r mlops/serving/requirements.txt
export AI_INTERNAL_TOKEN=로컬용_아무_문자열
uvicorn mlops.serving.app:app --host 0.0.0.0 --port 8000
curl localhost:8000/health
```

- torch·가중치 없이 띄우려면 `AI_LOAD_PART_CHECK=0 AI_LOAD_BEHAVIOR=0`. 그 기능은 503 `not_loaded`를 돌려줍니다.
- 로컬에서 `image_url`을 다른 호스트로 시험하려면 `AI_FETCH_ALLOWED_HOSTS=`(빈 값)로 제한을 끕니다.
- 자동 문서: `localhost:8000/docs`

## 환경변수

| 키 | 기본값 | 설명 |
| --- | --- | --- |
| `AI_INTERNAL_TOKEN` | 없음 | `X-Internal-Token` 헤더 값. **비어 있으면 `/ai/*`를 모두 거절** |
| `AI_TIMEOUT_SEC` | `8` | 서버 시간 제한 (부위 확인 제외) |
| `AI_PART_CHECK_TIMEOUT_SEC` | `10` | 부위 확인 서버 시간 제한 (모델 1.5초 + Vision 대체 경로) |
| `AI_FETCH_ALLOWED_HOSTS` | `kr.object.ncloudstorage.com` | 파일을 받을 수 있는 호스트 (쉼표 구분). 하위 도메인(`버킷.kr.object.ncloudstorage.com`)도 허용 |
| `AI_MAX_IMAGE_BYTES` · `AI_MAX_VIDEO_BYTES` | 15MB · 200MB | 받는 파일 크기 상한 (제안값, 실측으로 조정) |
| `AI_LOAD_PART_CHECK` · `AI_LOAD_BEHAVIOR` | `1` | `0`이면 그 모델을 불러오지 않음 |
| `GUIDE_KB_PATH` | 없음 | 방역 안내 게시 조항 파일 (JSON·JSONL). 없거나 못 읽으면 `/ai/guide`는 503 `LLM-FAIL` (`not_loaded`), 파일은 있는데 조항 0개면 404 `RAG-NONE` |
| `GUIDE_EMBED_CACHE` | 없음 | 조항 임베딩 캐시 파일 |
| `MLFLOW_TRACKING_URI` | 없음 | 모델 관리(ADM-10)용 MLflow 주소 (스테이징 `http://mlflow:5000`). 비우면 코드 기본값(v2 설정)으로만 돌고, 어드민 목록은 `registry.status=unavailable` |
| `AI_LOG_DB_URL` | 없음 | `inference_log` 기록 DB 주소 (`postgresql://계정:비밀번호@호스트:5432/DB`). INSERT 전용 계정. 비우면 DB에 기록하지 않고 로그 줄만 남김 |

기능 모듈이 쓰는 키(`OPENAI_API_KEY`, `BEHAVIOR_WEIGHTS`, `PART_FALLBACK_VISION` 등)는 각 폴더 README를 봅니다.

## AI 호출 기록 (`inference_log`)

어드민 A-S07(AI 호출 로그)과 계산식 ⑪(AI 오류율 = 실패 호출 수 ÷ 전체 호출 수)의 원천입니다. 테이블은 mnm-data `migrations/0001_init_operational.sql` + `0004_inference_log_http_status.sql`.

| 컬럼 | 값 |
| --- | --- |
| `feature` | `stt` · `route` · `part_check` · `behavior` · `guide` · `summary` |
| `model_version` | 각 모듈의 `MODEL_VERSION` |
| `input_kind` | `audio/webm` · `text` · `image` · `video` · `json` |
| `result_summary` | 코드·개수만 (예: `match=True fallback=False`, 서버 시간 초과는 `error=server_timeout`) |
| `latency_ms` | 처리 시간 (서버 시간 초과는 제한값) |
| `error` | 실패하면 오류 코드 (`PART-FAIL` 등), 성공하면 비움 |
| `http_status` | AI 서버 응답 상태 (200·404·422·503·504). 24시간 오류율 = `http_status IN (503, 504)` ÷ 전체 (mnm-data `0004`) |
| `at` | 호출 시각 (UTC) |

- 호출 1건 = 기록 1건. 서버 시간 제한(504)을 먼저 돌려준 호출은 뒤늦게 끝나도 다시 기록하지 않습니다.
- 응답을 기다리게 하지 않습니다. 큐에 넣고 백그라운드 스레드가 50건씩 씁니다. 큐가 1,000건을 넘거나 DB 쓰기가 실패하면 그 기록은 버리고 `/health`의 `inference_log.dropped`로 셉니다 (제안값, 실측으로 조정).
- 원문(발화·사진·영상·주소)과 `request_id`는 DB에 넣지 않습니다. `request_id`는 로그 줄(`mnm_ai.calls`)에만 남습니다.
- 실패 원인은 클래스 이름만 남깁니다 (오류 문구에 접속 정보가 섞일 수 있어서).

## 최근 5분 오류율 (`calls_5m`, 알람용)

`/health` 응답의 `calls_5m`: `{"window_sec": 300, "calls": 12, "failures": 1, "error_rate": 0.0833}` (호출이 없으면 `error_rate`는 `null`).

- 계산식 ⑪ 기준 (#14 @kkamret 결정): 호출 수는 모델 처리까지 간 호출. 실패 수는 **AI 장애(응답 503·504)만**.

| 응답 | 예 | 호출 수 | 실패 수 |
| --- | --- | --- | --- |
| 200 | 정상 | 셈 | — |
| 404 | 근거 없음 `RAG-NONE` | 셈 | 안 셈 |
| 422 (처리 중) | 무음·빈 파일, 열 수 없는 사진·영상, 만료된 주소(`fetch_rejected`) | 셈 | 안 셈 |
| 503 | 저장소 연결 실패(`fetch_failed`), 모델 미로드(`not_loaded`) | 셈 | 셈 |
| 504 | 서버 시간 초과 | 셈 | 셈 |
| 422 형식 오류 · 401 | `bad_request`, 토큰 오류 | 안 셈 | — |

- `inference_log`의 `error`는 그대로 남깁니다 (어드민 A-S07에서 근거 없음·무음 건수를 따로 보기 위해). 호출 로그 줄(`mnm_ai.calls`)에는 응답 상태(`status`)도 남깁니다.
- 메모리에만 두어서 서버를 재시작하면 0부터 다시 셉니다. 24시간 오류율은 DB `inference_log`로 계산합니다.
- 알람은 mnm-dev 감시 프로그램(`infra/docker/monitor`)이 이 값을 1분마다 읽어 판단합니다.

## 상태 코드

| 상태 | 뜻 | 예 (`detail.reason`) |
| --- | --- | --- |
| 200 | 성공 | — |
| 401 | 내부 토큰 없음·불일치 | `unauthorized` |
| 404 | 근거 조항 없음 (`RAG-NONE`, 강제 오류 포함) | `no_rule`, `no_evidence` |
| 422 | 입력 때문에 실패. 다시 불러도 같음 | `bad_request`, `silence`, `format`, `open`, `fetch_rejected`(만료된 서명 URL·허용 밖 호스트), `too_large`, `report_fields` |
| 503 | 외부 API·모델 실패 | `api`, `inference`, `fallback`, `fetch_failed`, `not_loaded`(모델·guide 지식베이스), `config`, 강제 오류(`AI_FORCE_ERROR`) |
| 504 | 시간 초과 | `timeout`, `server_timeout` |

- 오류 본문은 모두 `{ code, message, detail }`. 입력값과 서명 URL은 오류·로그에 넣지 않습니다.
- 재시도는 호출하는 서버가 엔드포인트별로 정합니다 (mnm-dev#5).
- `X-Request-Id`를 보내면 응답 헤더와 호출 로그(`mnm_ai.calls`)에 그대로 남깁니다.
- 서버 시간 제한으로 504를 돌려준 호출은 기록 1건만 남깁니다 (뒤에서 끝난 작업은 기록하지 않음).
- 호출 기록은 지금 로그로만 남깁니다. `inference_log` 테이블 기록은 다음 PR.

## 모델 관리 (ADM-10, mnm-dev#71)

어드민(A-S07) → 백엔드 `/api/admin/models` → 이 서버 `/ai/admin/*` → MLflow 순서로 부릅니다. 백엔드는 MLflow·서버 재시작을 몰라도 됩니다. 형식: `schemas/model_admin.json`.

| 주소 | 하는 일 | 응답 |
| --- | --- | --- |
| `GET /ai/admin/models` | 모델별 MLflow 버전·지표·설정, `@serving`·`@previous`, 서버가 실제 적용한 버전(`applied_version`), 대체 경로 상태 | `models_response` |
| `POST /ai/admin/models/{feature}/serving` `{"version":"1"}` | 승격: `@previous` ← 지금 운영 버전, `@serving` ← 고른 버전 → **재시작 없이 바로 적용** | `model` |
| `POST /ai/admin/models/{feature}/rollback` | 되돌리기: `@previous` 버전으로 승격과 같게 | `model` |
| `PUT /ai/admin/settings` `{"part_fallback_vision":false}` | 부위 확인 대체·재확인 경로(OpenAI Vision) 켜기/끄기. MLflow 태그에 남겨 재시작 뒤에도 유지 | `settings` |

- `feature`: `part_check` · `behavior`. 내부 토큰(`X-Internal-Token`) 필요. 추론이 아니라 `inference_log`에는 남기지 않습니다. 누가 바꿨는지(감사 로그)는 백엔드가 남깁니다
- **버전 = 설정 묶음.** 부위 확인은 제로샷이라 버전마다 설정(`mnm.second_opinion` · `mnm.match_threshold`)만 다르고, 승격하면 다음 요청부터 바로 바뀝니다. 처리 중인 요청은 끝난 뒤 바뀝니다(`part_lock`)
- 행동 인식은 가중치가 이미지 안에 있어서, 지금 올라온 가중치와 같은 버전만 고를 수 있습니다. 다른 버전은 `switchable: false`, 승격하면 409 `not_switchable`
- 바꾸기는 MLflow에 먼저 남긴 뒤 적용합니다. MLflow에 못 남기면 503이고 아무것도 바뀌지 않습니다
- 서버 시작 때 `@serving` 설정과 대체 경로 태그를 읽습니다. MLflow가 꺼져 있으면 코드 기본값(`second_opinion=true`, 기준 0.0, 대체 경로는 `PART_FALLBACK_VISION`)으로 켜집니다
- 부위 확인 호출 기록 `result_summary` 끝에 적용 버전이 붙습니다 (`match=True fallback=False cfg=v2`). 어드민 AI 로그에서 승격 효과를 바로 볼 수 있습니다

화면에 쓰기 좋은 지표 키 (부위 확인 v1·v2가 같은 405장으로 비교됨):

| 키 | 뜻 |
| --- | --- |
| `eval405_pass_rate_requested_part` | 맞는 부위 통과율 (v1 0.886 · v2 0.936) |
| `eval405_false_pass_rate_other_part` | 다른 부위 잘못 통과율 (v1 0.038 · v2 0.053) |
| `test_macro_f1` | 행동 인식 시험 Macro F1 (0.857) |

| 상태 | `detail.reason` |
| --- | --- |
| 401 | `unauthorized` |
| 404 | `not_found` (모르는 모델·버전) |
| 409 | `not_switchable` (가중치가 다른 버전) · `no_previous` (되돌릴 버전 없음) · `not_available` (OpenAI 키 없음) |
| 422 | `bad_request` |
| 503 | `registry_unavailable` · `registry_error` (MLflow) |

- 오류 본문: `{ "code": "MODEL-ADMIN-FAIL", "message", "detail": { "reason" } }`

## 테스트

```bash
pip install -r mlops/serving/requirements-dev.txt
pytest mlops/serving/tests
```

모델·OpenAI는 가짜로 바꾸고 주소·토큰·상태 코드·응답 형식(`schemas/*.json`)만 확인합니다. 모델 정확도·속도는 각 모듈 테스트와 스테이징 측정에서 봅니다.

## 이미지 (GHCR)

- `.github/workflows/build-inference.yml`: develop 머지 → 테스트 → `ghcr.io/mnms-chonsu-lab/mnm-ai-inference:{커밋 SHA, develop}` 푸시
- 직접 빌드: `docker build -f mlops/serving/Dockerfile -t mnm-ai-inference .` (저장소 루트에서)
- torch는 CPU 전용 휠. 이미지에 가중치는 넣지 않습니다.

| 실행할 때 붙이는 것 | 위치 |
| --- | --- |
| 행동 인식 가중치 `best.pt` | `/models/behavior/best.pt` 마운트 (`BEHAVIOR_WEIGHTS`) |
| SigLIP 2 가중치 | 첫 실행 때 Hugging Face에서 받아 `/models/hf` 볼륨에 저장 (`HF_HOME`). 두 번째부터는 볼륨에서 읽음 |
| 키·토큰 | `env_file` |
