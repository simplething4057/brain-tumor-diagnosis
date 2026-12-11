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
for _mod_name in ("anthropic", "groq", "httpx", "sentence_transformers"):
    sys.modules.setdefault(_mod_name, MagicMock())

# FastAPI는 UploadFile 라우트 등록 시 python-multipart 여부를 확인합니다.
# 가짜 버전을 주입해 RuntimeError를 방지합니다.
_mp_ver_mod = types.ModuleType("python_multipart")
_mp_ver_mod.__version__ = "0.0.20"
sys.modules.setdefault("python_multipart", _mp_ver_mod)

_mp_mod = types.ModuleType("multipart")
_mp_mod.__version__ = "0.0.20"
_mp_inner = types.ModuleType("multipart.multipart")
_mp_inner.parse_options_header = MagicMock(return_value=(b"", {}))
_mp_mod.multipart = _mp_inner
sys.modules.setdefault("multipart", _mp_mod)
sys.modules.setdefault("multipart.multipart", _mp_inner)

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
