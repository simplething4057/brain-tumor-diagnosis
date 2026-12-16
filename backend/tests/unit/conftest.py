"""
단위 테스트용 conftest: 무거운 외부 의존성 모의(mock)

Docker 환경 없이 로컬에서 pytest를 실행할 수 있도록
pydantic_settings / chromadb / anthropic / groq 등을 가짜 모듈로 대체합니다.
실제 DB 연결 없이 SQLAlchemy 엔진도 SQLite in-memory로 대체합니다.
"""
import sys
import types
from unittest.mock import MagicMock, patch

# ── 1. pydantic_settings 모의 ─────────────────────────────────────────────────
# Settings(BaseSettings) 하위 클래스의 기본값(str = "...")이 클래스 속성으로
# 그대로 살아 있으므로 __init__을 빈 채로 두면 defaults가 자동으로 동작합니다.

class _FakeBaseSettings:
    """pydantic BaseSettings 최소 대체 — 기본값만 유지"""
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

    class Config:
        env_file = None
        extra = "ignore"


_ps_mod = types.ModuleType("pydantic_settings")
_ps_mod.BaseSettings = _FakeBaseSettings
sys.modules.setdefault("pydantic_settings", _ps_mod)

# ── 2. chromadb 모의 ──────────────────────────────────────────────────────────
if "chromadb" not in sys.modules:
    _chroma = MagicMock()
    sys.modules["chromadb"] = _chroma
    sys.modules["chromadb.config"] = MagicMock()

# ── 3. anthropic / groq / sentence_transformers / multipart 모의 ─────────────
# httpx는 starlette.testclient.TestClient가 직접 사용하는 패키지이므로
# 전역 mock에서 제외. trial_matching 등 개별 테스트에서 직접 patch한다.
for _mod_name in ("anthropic", "groq", "sentence_transformers"):
    sys.modules.setdefault(_mod_name, MagicMock())

# python-multipart는 venv에 설치된 실제 패키지(0.0.9)를 그대로 사용합니다.
# 과거에는 가짜 모듈을 주입했으나, 그로 인해 starlette의 multipart 파싱이
# 깨져 TestClient 파일 업로드가 422를 반환하는 문제가 있었습니다.

# ── 4. SQLAlchemy create_engine을 SQLite in-memory로 대체 ────────────────────
# db.database가 모듈 레벨에서 `create_engine(postgres_url)` 을 호출하는 것을
# SQLite로 돌려주면 실제 DB 없이 모델/CRUD 임포트가 가능합니다.

import sqlalchemy as _sa
_orig_create_engine = _sa.create_engine

def _patched_create_engine(url, **kwargs):
    if str(url).startswith("postgresql"):
        return _orig_create_engine("sqlite:///:memory:", **{
            k: v for k, v in kwargs.items()
            if k not in ("pool_pre_ping",)
        })
    return _orig_create_engine(url, **kwargs)

_sa.create_engine = _patched_create_engine

# ── 5. services.mdt_agents 의 vector_store 인스턴스 모의 ───────────────────────
# RAG VectorStore 인스턴스(services.mdt_agents.vector_store)가 chromadb MagicMock을
# 감싸고 있으므로, 세션 범위로 패치하여 test_rag_documents.py 등 RAG 직접 테스트에는
# 영향을 주지 않고 mdt_agents 테스트만 격리합니다.
_vs_mock = MagicMock()
_vs_mock.query_specialty.return_value = "RAG 컨텍스트 없음 (테스트 환경)"
_vs_mock.query.return_value = "RAG 컨텍스트 없음 (테스트 환경)"

from unittest.mock import patch as _patch
# services.mdt_agents 모듈이 임포트되어 있으면 거기 있는 vector_store 인스턴스만 교체
try:
    _vs_patcher = _patch("services.mdt_agents.vector_store", _vs_mock)
    _vs_patcher.start()
except Exception:
    pass  # 임포트 실패 시 무시 (다른 테스트에서 직접 patch)
