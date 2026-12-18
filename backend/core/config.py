from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # DB
    database_url: str = "postgresql+asyncpg://btuser:btpass@localhost:5432/brain_tumor"

    # ML pipeline (mounted from host)
    ml_pipeline_path: str = "/ml_pipeline"

    # File storage
    upload_dir: str = "/app/uploads"
    chroma_dir: str = "/app/chroma_db"

    # CORS — 배포 시 프론트 도메인으로 변경 (콤마 구분 복수 허용)
    # 예: CORS_ORIGINS=https://myapp.com,https://www.myapp.com
    cors_origins: str = "*"

    # LLM
    llm_backend: str = "ollama"  # "ollama" | "groq" | "claude"
    ollama_base_url: str = "http://host.docker.internal:11434"
    ollama_model: str = "llama3:8b"
    groq_api_key: str = ""
    claude_api_key: str = ""

    class Config:
        env_file = ".env"
        extra = "ignore"

    @property
    def ml_path(self) -> Path:
        return Path(self.ml_pipeline_path)

    @property
    def model_path(self) -> Path:
        return self.ml_path / "models" / "weights" / "meta_classifier.pkl"

    @property
    def segresnet_model_path(self) -> Path:
        return self.ml_path / "models" / "weights" / "best_ucsf_segresnet.pth"

    @property
    def cnn_model_path(self) -> Path:
        return self.ml_path / "models" / "weights" / "cnn3d_classifier.pkl"

    @property
    def classifier_type(self) -> str:
        """CLASSIFIER_TYPE 환경변수: 'rf' | 'mlp' | 'cnn'  (기본: 'rf')"""
        import os
        return os.environ.get("CLASSIFIER_TYPE", "rf").lower()

    @property
    def seg_output_path(self) -> Path:
        # /ml_pipeline은 :ro 마운트이므로 쓰기 가능한 /app/outputs 사용
        p = Path(self.upload_dir).parent / "outputs" / "segmentation"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def upload_path(self) -> Path:
        p = Path(self.upload_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def chroma_path(self) -> Path:
        p = Path(self.chroma_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p


settings = Settings()
