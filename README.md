# Brain Tumor Diagnosis

GLI · MEN · MET 3종 뇌종양 분류 + NiiVue 3D MRI 뷰어 + RAG 방사선 소견 보고서 자동 생성

## 스택

| 레이어 | 기술 |
|--------|------|
| Frontend | React 19 + Vite · NiiVue · Tailwind CSS |
| Backend | FastAPI · SQLAlchemy · PostgreSQL |
| ML | scikit-learn Random Forest · MONAI SegResNet |
| RAG | ChromaDB · Claude Haiku / Groq / Ollama |
| 인프라 | Docker Compose |

## 빠른 시작

```bash
# .env 파일 생성 (backend/.env)
cp backend/.env.example backend/.env

# 컨테이너 빌드 & 실행
docker compose up --build

# 프론트엔드 개발 서버 (별도 터미널)
cd frontend && npm install && npm run dev
```

접속: http://localhost:3000

## 환경변수 (.env)

```env
DATABASE_URL=postgresql://btuser:btpass@db:5432/brain_tumor
LLM_BACKEND=ollama           # ollama | groq | claude
GROQ_API_KEY=                # Groq 사용 시
CLAUDE_API_KEY=              # Claude Haiku 사용 시

# 배포 시 CORS 오리진을 반드시 프론트 도메인으로 제한
CORS_ORIGINS=https://your-frontend-domain.com
```

## ⚠️ 보안 주의사항 (개발 전용 설정)

이 프로젝트는 **로컬 개발 및 포트폴리오 데모** 목적으로 설계되었습니다. 외부 배포 전에 반드시 아래 항목을 확인하세요.

### Docker 소켓 마운트

`docker-compose.yml`에 아래 설정이 포함되어 있습니다:

```yaml
volumes:
  - /var/run/docker.sock:/var/run/docker.sock
```

이 설정은 BraTS Docker 추론에 필요하지만, **백엔드 컨테이너가 호스트 Docker 데몬 전체에 접근 가능**하게 합니다. 프로덕션 환경에서는 Kubernetes Job 또는 별도 큐(Celery + Redis)로 대체하세요.

### 인증 없는 API

현재 모든 API 엔드포인트에 인증이 없습니다. 외부 배포 시 JWT 미들웨어를 추가하거나 역방향 프록시(nginx)에서 접근을 제한하세요.

### CORS

기본값은 `CORS_ORIGINS=*`(전체 허용)입니다. 배포 시 반드시 `.env`에서 프론트 도메인으로 제한하세요.

## 의료 면책

> **이 소프트웨어는 연구 목적으로 제작된 AI 보조 도구입니다.**  
> AI가 생성한 모든 분류 결과 및 방사선 소견 보고서는 임상 진단을 대체하지 않습니다.  
> 환자 치료 결정은 반드시 자격을 갖춘 의료 전문가의 판단에 따라야 합니다.

## 프로젝트 구조

```
brain-tumor-diagnosis/
├── backend/
│   ├── api/routes.py          # FastAPI 엔드포인트
│   ├── core/config.py         # 환경변수 설정
│   ├── db/                    # SQLAlchemy 모델·CRUD
│   ├── pipeline/predict.py    # RF 분류 · SegResNet · BraTS fallback
│   ├── rag/                   # ChromaDB + LLM 보고서 생성
│   └── tests/                 # 단위·통합 테스트 43개
├── frontend/
│   └── src/
│       ├── components/NiiVueViewer.jsx   # 3D MRI 뷰어
│       ├── components/ResultPanel.jsx    # 결과·보고서 패널
│       └── App.jsx
├── ml_pipeline/               # 모델 학습 코드 및 가중치
└── docker-compose.yml
```
