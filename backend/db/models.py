from datetime import datetime, timezone
from sqlalchemy import String, Float, DateTime, Text, JSON, Integer, Boolean, Index
from sqlalchemy.orm import Mapped, mapped_column
from db.database import Base


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    email: Mapped[str] = mapped_column(String(200), unique=True, index=True)
    hashed_password: Mapped[str] = mapped_column(String(200))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    role: Mapped[str] = mapped_column(String(20), default="user")  # user | admin
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )


class PredictionRecord(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    subject_id: Mapped[str] = mapped_column(String(100), index=True)
    prediction: Mapped[str] = mapped_column(String(10))  # GLI | MEN | MET
    confidence: Mapped[float] = mapped_column(Float)
    gli_prob: Mapped[float] = mapped_column(Float)
    men_prob: Mapped[float] = mapped_column(Float)
    met_prob: Mapped[float] = mapped_column(Float)
    features: Mapped[dict] = mapped_column(JSON, nullable=True)
    report: Mapped[str | None] = mapped_column(Text, nullable=True)
    # ── MDT 다학제 협진 보고서 ────────────────────────────────────────────────
    mdt_report: Mapped[str | None] = mapped_column(Text, nullable=True)
    mdt_opinions: Mapped[dict | None] = mapped_column(JSON, nullable=True)  # Round1 전공별 소견
    # ── Radiogenomics 추정 결과 ───────────────────────────────────────────────
    radiogenomics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # ── 종단 추적 (Longitudinal Tracking) ────────────────────────────────────
    patient_id: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    scan_date: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    scan_label: Mapped[str | None] = mapped_column(String(100), nullable=True)  # e.g. "Baseline", "Post-op week 4"
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc), index=True
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "subject_id": self.subject_id,
            "prediction": self.prediction,
            "confidence": self.confidence,
            "gli_prob": self.gli_prob,
            "men_prob": self.men_prob,
            "met_prob": self.met_prob,
            "features": self.features,
            "report": self.report,
            "mdt_report": self.mdt_report,
            "mdt_opinions": self.mdt_opinions,
            "radiogenomics": self.radiogenomics,
            "patient_id": self.patient_id,
            "scan_date": self.scan_date.isoformat() if self.scan_date else None,
            "scan_label": self.scan_label,
            "created_at": self.created_at.isoformat(),
        }


class JobRecord(Base):
    __tablename__ = "jobs"

    job_id: Mapped[str] = mapped_column(String(100), primary_key=True)
    subject_id: Mapped[str] = mapped_column(String(100), index=True)
    status: Mapped[str] = mapped_column(String(20), default="running")  # running | done | failed
    mode: Mapped[str | None] = mapped_column(String(20), nullable=True)
    file_exts: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    prediction_record_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))
