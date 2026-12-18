# Brain Tumor 3-Class Diagnosis System

뇌 MRI(`.nii`)를 업로드하면 **GLI · MEN · MET** 3종 뇌종양을 자동 분류하고, 3D MRI 뷰어 · MDT 다학제 협진 · 라디오제노믹스 · 임상시험 매칭 · RANO 종단 추적을 제공하는 풀스택 의료 AI 플랫폼입니다.

---

## 시연 영상

[![Brain Tumor Diagnosis System 시연](https://img.youtube.com/vi/F76tPz2htGA/maxresdefault.jpg)](https://youtu.be/F76tPz2htGA)

---

## 목차

1. [시스템 아키텍처](#시스템-아키텍처)
2. [예측 모드](#예측-모드)
3. [고급 분석 기능](#고급-분석-기능)
4. [창의적 UX 기능](#창의적-ux-기능)
5. [기술 스택](#기술-스택)
6. [구현 과정](#구현-과정)
7. [트러블슈팅](#트러블슈팅)
8. [설치 및 실행](#설치-및-실행)
9. [디렉토리 구조](#디렉토리-구조)

---

## 시스템 아키텍처

```
┌─────────────────────────────────────────────────────────────────┐
│                    Frontend (React 19 + Vite)                    │
│  FileUpload → NiiVueViewer(3D) → ResultPanel(보고서)             │
│  RadiogenomicsPanel · TrialsPanel · MDTPanel · TimelinePanel     │
└───────────────────────────┬─────────────────────────────────────┘
                            │ REST API (axios)
┌───────────────────────────▼─────────────────────────────────────┐
│                     Backend (FastAPI)                            │
│                                                                  │
│  POST /api/predict                                               │
│    └─ pipeline/predict.py                                       │
│         ├─ [cnn]    T1c MRI → 3D CNN → GLI/MEN/MET (기본)       │
│         ├─ [seg]    nibabel → 세그 마스크 → 21개 특징 → RF       │
│         ├─ [hybrid] GLI=업로드 seg / MEN·MET=BraTS Docker → RF  │
│         └─ [no_seg] SegResNet → (실패 시) BraTS Docker → RF     │
│                                                                  │
│  POST /api/report/{id}                                           │
│    └─ rag/report_generator.py                                   │
│         ├─ ChromaDB (RAG) → WHO CNS 가이드라인 검색              │
│         └─ Claude Haiku / Groq / Ollama → 보고서 생성            │
│                                                                  │
│  GET  /api/radiogenomics/{id}  → services/radiogenomics.py      │
│  GET  /api/trials/{id}         → services/trial_matching.py     │
│  POST /api/report/{id}         → rag/report_generator.py        │
│  GET  /api/mdt/{id}            → services/mdt_agents.py (LLM)   │
│  GET  /api/mdt/{id}/stream     → SSE 실시간 스트리밍            │
│  POST /api/mdt/{id}/chat       → What-if 가상 시나리오 채팅     │
│  POST /api/mdt/{id}/patient-mode → 환자 설명 모드 번역          │
│  PATCH /api/history/{id}/patient → 환자 ID·스캔 메타 등록       │
│  GET  /api/patients/{pid}/timeline → RANO 종단 추적             │
│                                                                  │
│  PostgreSQL ←→ SQLAlchemy ORM (auto-migration on startup)       │
└──────────────────────────────────────────────────────────────────┘
```

### ML 파이프라인

```
업로드 파일 조합 감지
    │
    ├─ T1c MRI만 → [cnn 모드] ★ 기본 (CLASSIFIER_TYPE=cnn)
    │    ├─ extract_t1c_patch() → 64×64×64 패치
    │    │    (seg 있으면 centroid 기준 / 없으면 최대신호 위치)
    │    └─ 3D CNN (cnn3d_classifier.pkl) → GLI / MEN / MET
    │         └─ CNN 완료 후 SegResNet 백그라운드 세그 생성 → features 업데이트
    │
    ├─ seg만 → [seg 모드]
    │    └─ nibabel → 동일 마스크를 GLI·MEN·MET에 복사 → 레이블 재해석
    │
    ├─ seg + MRI → [hybrid 모드] ★ RF 최고 정확도
    │    ├─ GLI: 업로드 seg 직접 사용 (BraTS 표준 레이블 가정)
    │    └─ MEN·MET: BraTS 2023 Docker 타입별 세그멘테이션
    │
    └─ MRI만 → [no_seg 모드] (CLASSIFIER_TYPE=rf/mlp 또는 CNN fallback)
         ├─ SegResNet (MONAI) → 세그멘테이션 시도
         └─ 실패 시 BraTS Docker fallback (GLI·MEN·MET 각각)
                │
                ▼
        feature_extractor.py
          타입별 7개 × 3종 = 21차원 특징 벡터
                │
                ▼
        Random Forest / MLP Classifier
                │
                ▼
        예측 결과 + 확률 (GLI / MEN / MET)
```

> `CLASSIFIER_TYPE` 환경변수: `cnn` (Docker 기본) | `rf` | `mlp`

---

## 고급 분석 기능

예측 완료 후 `record_id`를 기반으로 추가 분석을 요청할 수 있습니다.

| 기능 | 엔드포인트 | 설명 |
|------|-----------|------|
| **라디오제노믹스** | `GET /api/radiogenomics/{id}` | 영상 특징(ET비율·부종·병변 수)에서 IDH 변이·MGMT 메틸화 등 분자 마커 추정 |
| **임상시험 매칭** | `GET /api/trials/{id}` | ClinicalTrials.gov API로 종양 타입·예측 결과에 맞는 임상시험 목록 반환 |
| **MDT 보고서** | `POST /api/mdt/{id}` | **2라운드 토론 프로토콜**: Round1(4개 전문과 독립 소견) → Round2(상호 검토·반론) → 종합 치료 계획 |
| **MDT 스트리밍** | `GET /api/mdt/{id}/stream` | **SSE 실시간 스트리밍**: RAG → Round1 → Round2 → Synthesis 단계별 카드 렌더링 |
| **종단 추적** | `PATCH /api/history/{id}/patient` + `GET /api/patients/{pid}/timeline` | 환자 ID·스캔 날짜·라벨 등록 → RANO 기준 반응 평가 타임라인 |

---

## UX 기능

MDT 패널을 중심으로 4가지 UX 기능이 추가되었습니다.

### 1. 세그멘테이션 오버레이 불투명도 슬라이더

NiiVueViewer에 세그멘테이션 오버레이 불투명도를 실시간으로 조절하는 슬라이더를 추가했습니다.

- **SEG ON 상태**에서만 슬라이더 표시 (10% ~ 100%, 기본값 80%)
- NiiVue API: `volume.opacity` + `updateGLVolume()` 직접 조작 → 페이지 리로드 없이 즉시 반영
- 사용법: 세그멘테이션 오버레이를 활성화한 뒤 슬라이더를 좌우로 드래그

### 2. MDT 토론 실시간 SSE 스트리밍

MDT 보고서 생성 과정을 Server-Sent Events(SSE)로 실시간 렌더링합니다.

- **PhaseBar**: RAG 조회 → Round 1 → Round 2 → Synthesis 단계 진행률 표시
- 각 전문의 의견이 완성될 때마다 카드 형태로 순차 등장 (fade-in 애니메이션)
- 캐시 히트 시: 0.3초 간격 재생 애니메이션으로 UX 일관성 유지
- FastAPI `StreamingResponse` + `asyncio.Queue` 패턴, `media_type="text/event-stream"`

```
이벤트 흐름:
  phase(rag) → phase(round1) → round1(×4) → phase(round2) → round2(×4) → phase(synthesis) → complete
```

### 3. What-if 가상 시나리오 채팅

MDT 보고서 완료 후 하단에 채팅 UI가 나타나 MDT 맥락 위에서 가상 시나리오를 질의할 수 있습니다.

- MDT 보고서 전문이 시스템 프롬프트에 포함되어 대화 컨텍스트 유지
- Enter 전송, 대화 히스토리 UI 렌더링
- 엔드포인트: `POST /api/mdt/{id}/chat` (Pydantic `MDTChatRequest` 검증)
- 활용 예시: "방사선 치료 대신 수술만 한다면 예후는?", "MGMT 양성이라면 테모졸로마이드 추가 가능한가?"

### 4. 환자 설명 모드

MDT 보고서를 의학 용어 없이 환자가 이해할 수 있는 평이한 한국어로 번역합니다.

- 토글 버튼 클릭 → 첫 번째 호출 시 LLM 번역 실행 → 이후 캐시에서 즉시 반환
- 엔드포인트: `POST /api/mdt/{id}/patient-mode`
- 번역 조건: 의학 약어 풀어쓰기, 치료 옵션 쉬운 표현, 보호자·환자 눈높이

---

## 예측 모드

| 모드 | 업로드 파일 | GLI 세그 | MEN 세그 | MET 세그 | 정확도 |
|------|------------|---------|---------|---------|-------|
| `seg` | seg만 | 업로드 파일 복사 | 동일 파일 레이블 재해석 | 동일 파일 레이블 재해석 | 기본 |
| **`hybrid`** | **seg + MRI** | **업로드 파일 직접 사용** | **BraTS Docker 전용 모델** | **BraTS Docker 전용 모델** | **최고** |
| `no_seg` | MRI 채널만 | SegResNet / BraTS Docker | 동일 | 동일 | 높음 |

> **BraTS 레이블 주의**: 타입마다 레이블 번호 의미가 다릅니다.  
> GLI: `1=NCR, 2=ED, 3=ET` / MEN: `1=ET, 2=NE-T, 3=SNFH` / MET: `1=NETC, 2=SNFH, 3=ET`  
> `feature_extractor.py`의 `ET_LABEL`, `EDEMA_LABEL`, `CORE_LABEL` 딕셔너리가 타입별로 올바른 번호를 처리합니다.

---

## 기술 스택

### 딥러닝 / ML

| 기술 | 역할 | 설명 |
|------|------|------|
| **PyTorch 3D CNN** | 3종 분류기 (기본) | T1c 패치(64×64×64) End-to-End 분류. `cnn3d_classifier.pkl`. 사전 세그멘테이션 없이 raw MRI에서 직접 GLI/MEN/MET 분류 |
| **MONAI SegResNet** | 뇌 병변 세그멘테이션 | UCSF 데이터셋으로 학습된 3D 세그멘테이션 모델. BraTS 형식 마스크(NCR/ED/ET) 출력. 가중치 없을 시 BraTS Docker로 자동 fallback |
| **BraTS 2023 Docker** | 타입별 전용 세그멘테이션 | `AdultGliomaPreTreatmentSegmenter` · `MeningiomaSegmenter` · `MetastasesSegmenter`. hybrid 모드에서 MEN·MET 전용 추론에 사용 |
| **Random Forest** | 분류기 (fallback/실험) | 21개 정량적 특징(부피·ET 비율·부종·병변 수 등)으로 GLI/MEN/MET 분류. `feature_importances_`로 근거 확인 가능. `CLASSIFIER_TYPE=rf`로 활성화 |
| **nibabel** | NIfTI 처리 | `.nii` / `.nii.gz` 형식 MRI·세그멘테이션 파일 로드, voxel→mm³ 변환 |

### 백엔드

| 기술 | 역할 | 설명 |
|------|------|------|
| **FastAPI** | REST API | 비동기 엔드포인트, multipart 파일 업로드. `asyncio.Semaphore(1)`로 동시 ML 추론 1개 제한 |
| **Uvicorn** | ASGI 서버 | FastAPI 비동기 런타임 |
| **SQLAlchemy 2.0** | ORM | 동기·비동기 세션 혼용. `asyncpg` 호환 문제로 `psycopg2` 사용(URL 자동 변환) |
| **PostgreSQL 15** | 관계형 DB | 예측 결과, 보고서, Job 상태 영구 저장 |
| **ChromaDB** | 벡터 DB | WHO CNS 가이드라인 임베딩. `all-MiniLM-L6-v2` (384d, cosine). 증분 로드 + 스키마 마이그레이션 자동화 |
| **Loguru** | 로깅 | 구조화된 로그, 모드별 추론 흐름 추적 |

### LLM 보고서 생성

| 값 | LLM | 비고 |
|----|-----|------|
| `claude` | Claude Haiku (claude-haiku-4-5) | 고품질 한국어, 추천 |
| `groq` | Groq llama3-70b-8192 | 클라우드 고속 처리 |
| `ollama` | Ollama Llama3:8b (기본값) | 로컬 환경, 오프라인 가능 |

### 프론트엔드

| 기술 | 역할 | 설명 |
|------|------|------|
| **React 19 + Vite** | UI 프레임워크 | 컴포넌트 기반 SPA |
| **Tailwind CSS 4** | 스타일링 | 다크 테마 유틸리티 클래스 |
| **NiiVue** | 3D MRI 뷰어 | WebGL 기반 NIfTI 렌더링. 커스텀 `brats_seg` LUT로 NCR(붉은색)/ED(주황색)/ET(노란색) 오버레이. 불투명도 슬라이더로 실시간 조절 |
| **EventSource (SSE)** | 실시간 스트리밍 | MDT 토론 단계별 실시간 렌더링. `openMDTStream()` 헬퍼로 추상화 |
| **axios** | HTTP 클라이언트 | 백엔드 API 통신, Job 상태 폴링 |

### 인프라

| 기술 | 역할 | 설명 |
|------|------|------|
| **Docker Compose** | 컨테이너화 | 프론트(Nginx) + 백엔드 + PostgreSQL + Celery Worker + Redis 5개 서비스 단일 명령 실행. BraTS Docker 소켓 마운트 포함 |
| **Nginx** | 프론트엔드 서빙 | 멀티스테이지 빌드(`vite build` → Nginx). `/api/` 역방향 프록시 + SSE 버퍼링 비활성화 + SPA 라우팅(`try_files`) |
| **Celery + Redis** | 비동기 태스크 큐 | Celery Worker(concurrency=1)로 무거운 ML 태스크 큐잉. Redis를 브로커·결과 저장소로 사용 |
| **pytest** | 테스트 | 단위 168개 + 통합 31개 = **199 passed, 2 skipped** (신규: MDT 스트리밍 17개 + MDT 통합 14개) |

---

## 구현 과정

### Phase 1 — ML 파이프라인 설계

BraTS 2023 세그멘테이션 마스크에서 nibabel로 복셀 통계를 추출하는 `feature_extractor.py` 작성. GLI · MEN · MET 각 타입의 레이블 맵이 다르다는 점을 발견하고, `ET_LABEL` / `EDEMA_LABEL` / `CORE_LABEL` 딕셔너리로 타입별 올바른 레이블 번호를 처리. 7개 특징 × 3 타입 = 21차원 벡터로 Random Forest 분류기 학습.

### Phase 2 — BraTS Docker 연동 및 3종 분류

`brainlesion/brats` 패키지의 `AdultGliomaPreTreatmentSegmenter`, `MeningiomaSegmenter`, `MetastasesSegmenter`를 Docker 컨테이너로 실행하는 `brats_infer.py` 작성. `run_all_types()` / `run_selected_types()` 구조로 hybrid 모드에서 MEN·MET만 선택 실행 가능하도록 설계.

### Phase 3 — FastAPI 백엔드 + PostgreSQL

비동기 Job 패턴 도입: 파일 업로드 즉시 `job_id` 반환 → `asyncio.create_task()`로 ML 추론 백그라운드 실행. `asyncio.Semaphore(1)`로 동시 추론 1개 제한. 서버 재시작 후 폴링 복구를 위해 `JobRecord` 테이블에 상태 영속화.

### Phase 4 — NiiVue 3D 뷰어 + BraTS 컬러맵

NiiVue의 LUT 인덱스 계산 방식(`value / cal_max × 255`)을 분석하여 256-entry `brats_seg` 커스텀 컬러맵 구현. `cal_min=0.5, cal_max=4.0`으로 불연속 레이블 렌더링. Subject 전환 시 `activeModality` 상태 리셋 버그 수정.

### Phase 5 — RAG 파이프라인

16개 WHO CNS 가이드라인 문서를 `builtin_docs.json`으로 외부화. `all-MiniLM-L6-v2`로 임베딩 후 ChromaDB 저장. 슬라이딩 윈도 청킹(size=300, overlap=50). 쿼리 조합에 신뢰도·병변 수·종양 크기 반영. 서버 재시작 시 `doc_id` 메타데이터 없는 구 스키마 자동 감지 → 재인덱싱.

### Phase 6 — hybrid 모드 구현

seg 단독 모드에서 동일 마스크를 3종에 복사해 레이블 재해석하는 방식의 한계 발견. seg + MRI 채널을 함께 업로드하면 GLI는 업로드 seg, MEN·MET는 BraTS Docker 타입별 추론을 수행하는 `run_prediction_hybrid()` 추가. BraTS Docker 실패 시 seg 단독 모드로 자동 fallback.

### Phase 7 — 코드 품질 및 보안 개선

Python 3.12 호환성(`asyncio.get_event_loop()` → `get_running_loop()` 7곳), datetime UTC 경고 해소(`datetime.utcnow` → `datetime.now(timezone.utc)`), CORS+Credentials 와일드카드 충돌 수정, 파일 크기 500MB 제한, DB 인덱스 추가, AI 보고서 면책 조항 자동 첨부.

### Phase 8 — 고급 분석 기능 추가

예측 결과를 기반으로 4가지 고급 분석 서비스 구현.

- **라디오제노믹스**: 영상 특징(ET비율·부종·병변 수)에서 IDH·MGMT·1p19q 등 분자 마커 추정. 근거 기반 신뢰도 스코어 산출.
- **임상시험 매칭**: ClinicalTrials.gov API(v2)를 종양 타입·예측 결과로 쿼리. 적격 기준·연구 단계·모집 상태 반환.
- **MDT 보고서**: 신경방사선과·신경외과·방사선종양학과·신경종양내과 4개 관점의 다학제 협진 보고서를 LLM으로 생성. 치료 권고·추적 계획 포함.
- **RANO 종단 추적**: 환자 ID·스캔 날짜·라벨을 등록해 동일 환자의 시계열 예측 타임라인 조회. 종양 반응(CR/PR/SD/PD) 자동 판정.

DB 컬럼 5개(`mdt_report`, `radiogenomics`, `patient_id`, `scan_date`, `scan_label`) 추가와 함께 `migrate_add_columns.py`를 `run_migrations()` 함수로 리팩터링하여 `lifespan`에서 서버 시작 시 자동 실행되도록 구현. 신규 컬럼이 없으면 추가, 이미 있으면 건너뜀.

### Phase 9 — MDT 2라운드 토론 & ML 검증 프레임워크

**MDT 에이전트 2라운드 토론 프로토콜**: 기존 순차 소견 생성 방식을 실제 MDT 회의 구조로 개선.

- **Round 1**: 4개 전문과(신경방사선과·신경외과·방사선종양학과·신경종양내과)가 AI 분석 결과만 보고 독립적으로 1차 소견 작성
- **Round 2**: 각 전문의가 나머지 3명의 Round 1 소견을 검토하고 동의·반론·보완 의견 추가 (`round2_template` 필드 신설)
- **종합**: MDT 코디네이터가 두 라운드 전체를 반영해 최종 치료 계획 작성
- LLM 호출 횟수: 기존 5회(4+1) → 9회(4+4+1). 이견 발생 시 종합 단계에 반영됨.
- 하위 호환: `opinions` 키 유지(Round 1 소견 == 기존 형식), `round1_opinions`·`round2_opinions` 키 추가

**ML 모델 검증 프레임워크** (`validation/`):

- `validate_model.py`: 라벨된 NIfTI 디렉토리 → Accuracy·Macro F1·ROC-AUC·혼동 행렬 측정. GLI/MEN/MET 서브폴더 방식과 `manifest.csv` 방식 모두 지원.
- `kaggle_data.py`: Kaggle API로 BraTS 2024 경쟁 데이터 자동 다운로드. `--guide` 옵션으로 수동 준비 가이드 출력.
- 신규 단위 테스트 28개 추가: MDT v2 구조 12개 + 검증 모듈 16개

### Phase 11 — 코드 품질 개선 및 안정화

**NiiVueViewer 버그 수정:**
- LUT 중복 등록 제거: 초기화 시 한 번만 `addColormap("brats_seg", lut)` 등록. 이전에는 볼륨 로드마다 중복 등록돼 메모리 증가
- stale closure 방지: `prevHasSegRef` useEffect에서 `activeModality`, `fileExts`가 클로저에 갇히는 문제를 `activeModalityRef`·`fileExtsRef`로 해결. 세그 감지 직후 항상 최신 모달리티·확장자로 볼륨 로드

**이력 선택 버그 수정:**
- `handleHistorySelect`에서 `features`, `mode` 필드 누락 수정 → 이력 케이스 선택 시 종양 정량 지표·예측 모드가 올바르게 복원됨
- 폴링 10분 타임아웃 알림 추가: 세그 자동 생성이 10분 내 완료되지 않으면 사용자에게 오류 메시지 표시

**job_id / subject_id 분리:**
- 예측 엔드포인트에서 `job_id`와 `subject_id`를 별도 UUID로 분리. 동일 subject에 여러 Job을 연결할 수 있도록 확장성 확보
- `predict_status`에서 `job_id≠subject_id`가 된 이후 의미 없어진 fallback 조회 제거

**MDT synthesis 완전 출력 보장:**
- `max_tokens`: 900 → 2000. 한국어는 영어 대비 토큰 효율이 낮아 `[다학제팀 종합 의견]` 항목이 잘리는 문제가 있었음
- 프롬프트 개선: 항목당 2-3문장 이내 명시, 세부 프로토콜 목록 금지, 3개 항목 모두 완성 후 종료 지시
- MDT 패널 케이스 전환 초기화: `recordId` 변경 시 `useEffect`로 모든 상태(`opinions`, `mdtReport`, `synthesis` 등) 초기화 → 이전 케이스 보고서가 새 케이스에 잔류하는 버그 수정

**프론트엔드 도커라이제이션:**
- `frontend/Dockerfile`: Node 20 멀티스테이지 빌드 → Nginx alpine 서빙
- `frontend/nginx.conf`: `/api/` 역방향 프록시(`proxy_buffering off`로 SSE 지원), SPA 라우팅
- `docker-compose.yml`: `frontend` 서비스 추가 (port 3006→80)

### Phase 10 — UX 기능 & 테스트 완성

**4가지 UX 기능** 구현 (NiiVue 오버레이 슬라이더 · SSE 스트리밍 · What-if 채팅 · 환자 설명 모드).

**세그멘테이션 오버레이 불투명도 슬라이더**: NiiVue `volume.opacity` + `updateGLVolume()` API를 직접 조작해 리로드 없이 슬라이더 실시간 반영. SEG ON 상태에서만 슬라이더 표시.

**MDT SSE 스트리밍**: `run_mdt()`에 `event_queue: asyncio.Queue | None` 파라미터 추가. 내부 `_emit()` 헬퍼로 각 단계 종료 시 이벤트를 큐에 발송. `GET /api/mdt/{id}/stream` 엔드포인트가 `StreamingResponse`로 큐 이벤트를 SSE 형식(`data: {...}\n\n`)으로 클라이언트에 중계. 프론트 `MDTPanel`에서 `EventSource`로 수신 → 단계별 PhaseBar 진행 + OpinionCard 순차 등장.

**What-if 가상 시나리오 채팅**: `POST /api/mdt/{id}/chat`로 MDT 보고서 전문을 시스템 컨텍스트에 주입. `MDTChatRequest` Pydantic 모델로 `question` 필드 검증.

**환자 설명 모드**: `POST /api/mdt/{id}/patient-mode`로 MDT 보고서를 의학 용어 없는 평이한 한국어로 LLM 번역. 프론트 첫 클릭 시 호출, 이후 캐시 반환.

**테스트 완성**: 단위 테스트 17개(MDT 스트리밍 이벤트 타입·순서·에러 처리) + 통합 테스트 14개(SSE Content-Type·data 라인·chat·patient-mode) 추가. `conftest.py`에 `services.mdt_agents.vector_store` 전역 패치 추가로 기존 테스트 하위 호환 유지. **총 199 passed, 2 skipped.**

---

## 트러블슈팅

### T1. `WindowsPath` — Linux 컨테이너에서 pickle 오류

**문제** Windows에서 저장한 `meta_classifier.pkl`을 Linux 컨테이너에서 로드 시 `WindowsPath` 클래스 없음 오류.

**탐색** pickle은 경로 객체를 OS별 클래스(`pathlib.WindowsPath`)로 직렬화. Linux에는 해당 클래스가 없음.

**해결** 커스텀 `_CrossPlatformUnpickler` 작성 — `WindowsPath` 클래스 요청 시 `PurePosixPath`로 대체.

```python
class _CrossPlatformUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "pathlib" and name == "WindowsPath":
            return pathlib.PurePosixPath
        return super().find_class(module, name)
```

---

### T2. `No module named 'src'` (Docker)

**문제** Docker 컨테이너에서 `ml_pipeline/src/` 패키지를 찾지 못해 ImportError.

**탐색** 컨테이너 내부 `sys.path` 확인 → `/ml_pipeline`이 PYTHONPATH에 없음.

**해결** `backend/Dockerfile`에 환경변수 추가 및 런타임에 동적 경로 등록.

```dockerfile
ENV PYTHONPATH="/ml_pipeline:${PYTHONPATH}"
```

```python
# backend/pipeline/predict.py
_ml_root = str(settings.ml_path)
if _ml_root not in sys.path:
    sys.path.insert(0, _ml_root)
```

---

### T3. Random Forest 특징 컬럼명 불일치

**문제** `feature_extractor` 반환값(`gli_total_volume_mm3`)과 `FEAT_COLS` 정의 불일치로 KeyError.

**탐색** 두 파일의 키 명칭 비교.

**해결** `FEAT_COLS`를 소문자 prefix + 표준 suffix 조합으로 통일.

```python
FEAT_COLS = [f"{c.lower()}_{f}" for c in CLASSES
             for f in ["total_voxels", "total_volume_mm3", "et_ratio",
                       "edema_ratio", "core_ratio", "lesion_count", "has_tumor"]]
```

---

### T4. NiiVue `brats_seg` 컬러맵 색상 미적용

**문제** 레이블(0~3)에 색상 지정 후에도 단색만 표시.

**탐색** NiiVue LUT 인덱스 계산 방식: `Math.round((value / cal_max) × 255)`. 단순 레이블 번호 ≠ LUT 인덱스.

**해결** 256-entry LUT + `cal_min=0.5, cal_max=4.0` 설정으로 불연속 레이블 정확 매핑.

```javascript
// label 1→64, 2→128, 3→191 인덱스에 색상 주입
const idx = Math.round((label / 4.0) * 255);
lut[idx * 4 + 0] = r;  // R
lut[idx * 4 + 1] = g;  // G
lut[idx * 4 + 2] = b;  // B
lut[idx * 4 + 3] = 255; // A
```

---

### T5. NiiVue `toUpperCase` 오류

**문제** Blob URL로 볼륨 전달 시 확장자 인식 실패.

**탐색** NiiVue가 URL에서 확장자를 파싱해 파일 타입 결정. Blob URL에 확장자 없음.

**해결** 볼륨 객체에 `name` 필드 추가.

```javascript
{ url: blobUrl, name: `${modality}.nii.gz` }
```

---

### T6. Subject 전환 시 404 오류 (모달리티 리셋 버그)

**문제** 이전 Subject의 모달리티(`t1c`)가 없는 새 Subject로 전환 시 404.

**탐색** `activeModality` 상태가 Subject 전환 시 초기화되지 않음.

**해결** `subjectId` 변경 감지 시 첫 번째 유효 모달리티로 자동 리셋.

```javascript
useEffect(() => {
  const defaultMod = availableModalities.includes("t1c")
    ? "t1c"
    : availableModalities[0];
  setActiveModality(defaultMod);
}, [subjectId]);
```

---

### T7. Python 3.12 — `asyncio.get_event_loop()` DeprecationWarning

**문제** Python 3.10부터 Deprecation Warning, 3.12에서 RuntimeError 발생 가능.

**탐색** `db/crud.py` (7곳), `db/database.py`, `tests/unit/test_crud.py`에서 `get_event_loop()` 사용 확인.

**해결** 비동기 컨텍스트에서 `get_running_loop()`로 전면 교체.

```python
# Before
loop = asyncio.get_event_loop()
# After
loop = asyncio.get_running_loop()
```

---

### T8. CORS + Credentials 와일드카드 충돌

**문제** `allow_origins=["*"]`와 `allow_credentials=True` 동시 사용 시 브라우저 보안 정책 오류.

**탐색** CORS 스펙: 자격증명(쿠키/Authorization) 포함 요청에는 와일드카드 오리진 금지.

**해결** `CORS_ORIGINS=*`일 때 `allow_credentials=False`로 자동 처리.

```python
_cors_origins = [o.strip() for o in settings.cors_origins.split(",")]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=settings.cors_origins != "*",
    ...
)
```

---

### T9. hybrid 모드 — MRI 채널 부족 시 오류

**문제** seg + 일부 MRI 채널만 업로드 시 Docker 추론에서 `NoneType` 오류.

**탐색** BraTS Docker는 T1c + T2f 최소 필요. 없는 채널은 `None`.

**해결** 누락 채널을 가장 유사한 채널로 대체 후, 최소 채널 없을 시 seg 단독 모드로 fallback.

```python
t1c = mri_paths.get("t1c") or mri_paths.get("t1n")
t2f = mri_paths.get("t2f") or mri_paths.get("t2w")
if not (t1c and t2f):
    return run_prediction(subject_id, seg_nii_path)  # fallback
```

---

### T10. `.nii.gz` 확장자 보존 — nibabel 타입 감지 실패

**문제** `.nii.gz` 파일을 `.nii`로 저장하면 nibabel이 파일 타입을 잘못 인식.

**탐색** nibabel은 확장자로 압축 여부를 판단. `.nii.gz` → `.nii`로 변경하면 gzip 헤더 오류.

**해결** 업로드 파일의 원본 확장자를 보존해 저장.

```python
seg_ext = ".nii.gz" if seg_nii_path.name.endswith(".nii.gz") else ".nii"
dst = out_dir / f"{subject_id}{seg_ext}"
shutil.copy2(seg_nii_path, dst)
```

---

### T11. 케이스 전환 시 MDT 패널에 이전 케이스 보고서 잔류

**문제** #37 케이스 MDT 보고서를 본 뒤 #36 케이스로 전환했는데, MDT 패널이 여전히 "122.7 ml 크기의 단일 뇌 병변"(#37 데이터)을 표시함.

**탐색** MDTPanel이 `opinions`가 null이 아니면 SSE를 열지 않고 토글만 하는 로직 존재. `recordId`가 바뀌어도 `opinions` state가 초기화되지 않아 이전 케이스의 보고서가 그대로 유지됨.

**해결** `useEffect`로 `recordId` 변경 시 모든 state와 SSE 연결 초기화.

```javascript
useEffect(() => {
  setOpinions(null);
  setSynthesis(null);
  setMdtReport("");
  setLoading(false);
  setError(null);
  setOpen(false);
  if (esSrc.current) { esSrc.current.close(); esSrc.current = null; }
}, [recordId]);
```

---

## 설치 및 실행

### 사전 요구사항

- Docker Desktop (BraTS Docker 추론용)
- Node.js 18+
- LLM API 키 (Groq / Claude 사용 시)

### 1. 환경변수 설정

```bash
cp backend/.env.example backend/.env
# .env 편집 — LLM_BACKEND, API 키 등 설정
```

```env
DATABASE_URL=postgresql://btuser:btpass@db:5432/brain_tumor
LLM_BACKEND=ollama           # ollama | groq | claude
GROQ_API_KEY=                # Groq 사용 시
CLAUDE_API_KEY=              # Claude Haiku 사용 시
CORS_ORIGINS=http://localhost:3000
CLASSIFIER_TYPE=cnn          # cnn (기본) | rf | mlp
```

### 2. 전체 서비스 실행 (프로덕션)

```powershell
docker compose up --build
```

5개 서비스가 한 번에 실행됩니다: 프론트엔드(Nginx) + 백엔드(FastAPI) + PostgreSQL + Celery + Redis

- 프론트엔드: `http://localhost:3006`
- 백엔드 API: `http://localhost:8000`

### 3. 프론트엔드 개발 모드 (선택)

백엔드만 도커로 실행하고 프론트엔드는 Vite 개발 서버를 사용할 경우:

```powershell
# 백엔드만 실행
docker compose up backend db redis celery --build

# 별도 터미널에서 프론트엔드 개발 서버 실행
cd frontend
npm install
npm run dev
# http://localhost:3000 접속
```

### 4. 테스트 실행

```powershell
# Docker 컨테이너 내부에서 실행
docker compose exec backend python -m pytest tests/unit/ -v
# 168 passed, 1 skipped

docker compose exec backend python -m pytest tests/integration/test_api.py -v
# 31 passed, 1 skipped

# 전체 (199 passed, 2 skipped)
docker compose exec backend python -m pytest tests/ -v
```

### 5. ML 모델 검증 (선택)

Random Forest 분류기의 정량적 성능을 BraTS 데이터로 측정합니다.

**Kaggle API로 데이터 준비 (최초 1회):**

```powershell
pip install kaggle
# ~/.kaggle/kaggle.json 에 Kaggle API 토큰 저장 후:
cd backend
python validation/kaggle_data.py --task all --dest ./validation_data --max_per_class 20
```

> BraTS 2024 경쟁 데이터는 사전 동의 필요: [kaggle.com/competitions/brats-2024-seg-gli](https://www.kaggle.com/competitions/brats-2024-seg-gli)

**이미 BraTS 데이터를 보유한 경우 — 디렉토리 구조만 맞추면 바로 실행:**

```
validation_data/
├── GLI/subject_001/subject_001-seg.nii.gz
├── MEN/subject_001/subject_001-seg.nii.gz
└── MET/subject_001/subject_001-seg.nii.gz
```

**검증 실행:**

```powershell
python validation/validate_model.py --data_dir ./validation_data --output metrics.json --csv results.csv
```

출력 예시:
```
=======================================================
  ML 모델 검증 결과 (n=60)
=======================================================
  Accuracy           : 87.5%
  Macro Precision    : 88.3%
  Macro Recall       : 87.1%
  Macro F1           : 87.7%
  ROC-AUC (macro OvR): 0.9412
=======================================================
  클래스별 성능:
    GLI: P=92%  R=88%  F1=90%  (n=20)
    MEN: P=85%  R=83%  F1=84%  (n=20)
    MET: P=89%  R=91%  F1=90%  (n=20)
```

> 위 수치는 예시입니다. 실제 성능은 보유 데이터셋에 따라 달라집니다.

---

## 디렉토리 구조

```
brain-tumor-diagnosis/
├── backend/
│   ├── api/
│   │   ├── routes.py              # FastAPI 엔드포인트 (파일 업로드·Job·고급 분석)
│   │   └── rag_routes.py          # RAG 보고서 엔드포인트
│   ├── core/config.py             # pydantic-settings 환경변수
│   ├── db/
│   │   ├── models.py              # SQLAlchemy ORM (PredictionRecord·JobRecord)
│   │   ├── crud.py                # 비동기 래핑 CRUD
│   │   └── migrate_add_columns.py # DB 컬럼 마이그레이션 (lifespan 자동 실행)
│   ├── pipeline/
│   │   ├── predict.py             # seg·hybrid·no_seg 모드 분기
│   │   └── segresnet_infer.py     # MONAI SegResNet 추론
│   ├── rag/
│   │   ├── report_generator.py    # RAG 쿼리 조합 + LLM 보고서 생성
│   │   ├── vectorstore.py         # ChromaDB 임베딩·검색·증분 로드
│   │   └── builtin_docs.json      # WHO CNS 가이드라인 16개 문서
│   ├── services/
│   │   ├── radiogenomics.py       # 영상 특징 → 분자 마커 추정
│   │   ├── trial_matching.py      # ClinicalTrials.gov API 매칭
│   │   ├── mdt_agents.py          # MDT 2라운드 토론 + asyncio.Queue SSE 이벤트
│   │   └── longitudinal.py        # RANO 종단 추적 타임라인
│   ├── validation/
│   │   ├── validate_model.py      # RF 모델 검증 (Accuracy·F1·AUC·혼동행렬)
│   │   └── kaggle_data.py         # Kaggle BraTS 데이터 다운로드 헬퍼
│   ├── tests/
│   │   ├── unit/                  # 168개 단위 테스트 (MDT 스트리밍 17개 포함)
│   │   │   ├── conftest.py        # chromadb·vector_store 전역 모의
│   │   │   └── test_mdt_streaming.py  # SSE 이벤트 순서·구조 검증
│   │   └── integration/           # 31개 통합 테스트 (MDT Stream·Chat·PatientMode 포함)
│   └── main.py                    # FastAPI 앱·CORS·lifespan (auto-migration 포함)
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── NiiVueViewer.jsx       # 3D MRI 뷰어 (brats_seg LUT + 불투명도 슬라이더)
│   │   │   ├── ResultPanel.jsx        # 결과·보고서 패널
│   │   │   ├── FileUpload.jsx         # NIfTI 다중 파일 업로드
│   │   │   ├── RadiogenomicsPanel.jsx # 라디오제노믹스 추정 결과
│   │   │   ├── TrialsPanel.jsx        # 임상시험 매칭 목록
│   │   │   ├── MDTPanel.jsx           # SSE 스트리밍·What-if 채팅·환자 설명 모드
│   │   │   └── TimelinePanel.jsx      # RANO 종단 추적 타임라인
│   │   ├── utils/api.js               # openMDTStream·chatWithMDT·getPatientReport
│   │   └── App.jsx
│   ├── Dockerfile                 # Node 멀티스테이지 빌드 → Nginx 서빙
│   └── nginx.conf                 # /api/ 역방향 프록시 + SSE 버퍼링 비활성화
├── ml_pipeline/
│   ├── src/
│   │   ├── classifier/
│   │   │   ├── cnn3d_classifier.py   # T1c 패치 End-to-End 3D CNN (기본 분류기)
│   │   │   ├── feature_extractor.py  # 21개 특징 추출 (타입별 레이블 맵)
│   │   │   └── meta_classifier.py    # Random Forest 래퍼
│   │   └── inference/
│   │       └── brats_infer.py        # BraTS Docker 3종 추론
│   └── models/weights/
│       ├── cnn3d_classifier.pkl       # 학습된 3D CNN 분류기 (기본)
│       ├── meta_classifier.pkl        # 학습된 RF 분류기 (fallback)
│       └── best_ucsf_segresnet.pth   # MONAI SegResNet 가중치
├── docker-compose.yml
└── backend/.env.example
```

---

## ⚠️ 보안 주의사항 (개발 전용 설정)

이 프로젝트는 **로컬 개발 및 포트폴리오 데모** 목적입니다. 외부 배포 전 반드시 확인하세요.

| 항목 | 현재 상태 | 프로덕션 권장 사항 |
|------|----------|-----------------|
| **Docker 소켓 마운트** | `/var/run/docker.sock` 마운트 중 | Kubernetes Job 또는 Celery + Redis 큐로 대체 |
| **API 인증** | JWT 구현됨 (`/auth/register` · `/auth/login` · `/auth/me`) — 단, 예측·MDT 등 주요 엔드포인트는 현재 인증 미적용 | 모든 엔드포인트에 `Depends(get_current_user)` 적용 또는 nginx 역방향 프록시 |
| **CORS** | 기본값 `*` | `.env`에서 프론트 도메인으로 명시적 제한 |
| **파일 저장** | 로컬 `/app/uploads` | S3 등 오브젝트 스토리지 이전 권장 |

---

> **면책 고지** 본 시스템은 AI 보조 진단 도구입니다. AI가 생성한 모든 분류 결과 및 방사선 소견 보고서는 임상 진단을 대체하지 않습니다. 최종 의학적 판단은 반드시 신경방사선과 전문의의 판독이 필요합니다. **연구·학습 목적으로만 사용하세요.**
