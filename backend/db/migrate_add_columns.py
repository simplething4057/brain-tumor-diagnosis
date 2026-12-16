"""
DB 마이그레이션: predictions 테이블에 신규 컬럼 추가
실행: cd backend && python -m db.migrate_add_columns

새로 추가되는 컬럼:
  mdt_report    TEXT NULL   — MDT 다학제 협진 보고서
  mdt_opinions  JSON NULL   — MDT Round1 전공별 소견 (캐시용)
  radiogenomics JSON NULL   — Radiogenomics 추정 결과
  patient_id    VARCHAR NULL — 종단 추적용 환자 ID
  scan_date     DATETIME NULL — 스캔 날짜
  scan_label    VARCHAR NULL  — 스캔 라벨 (예: Baseline, Post-op 4w)
"""
import sys
import sqlite3
from pathlib import Path


def _sqlite_migrate(db_path: str) -> None:
    """SQLite 직접 마이그레이션"""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute("PRAGMA table_info(predictions)")
    existing_cols = {row[1] for row in cur.fetchall()}

    additions = [
        ("mdt_report",    "TEXT"),
        ("mdt_opinions",  "TEXT"),   # SQLite는 JSON → TEXT로 저장
        ("radiogenomics", "TEXT"),   # SQLite는 JSON → TEXT로 저장
        ("patient_id",    "VARCHAR(100)"),
        ("scan_date",     "DATETIME"),
        ("scan_label",    "VARCHAR(100)"),
    ]

    for col_name, col_type in additions:
        if col_name not in existing_cols:
            cur.execute(f"ALTER TABLE predictions ADD COLUMN {col_name} {col_type}")
            print(f"  + 추가: {col_name} {col_type}")
        else:
            print(f"  = 이미 존재: {col_name}")

    conn.commit()
    conn.close()


def _postgres_migrate(database_url: str) -> None:
    """PostgreSQL 마이그레이션 (psycopg2 필요)"""
    import psycopg2

    # asyncpg URL → psycopg2 형식 변환
    url = database_url.replace("postgresql+asyncpg://", "postgresql://")
    conn = psycopg2.connect(url)
    conn.autocommit = True
    cur = conn.cursor()

    cur.execute("""
        SELECT column_name FROM information_schema.columns
        WHERE table_name = 'predictions'
    """)
    existing_cols = {row[0] for row in cur.fetchall()}

    additions = [
        ("mdt_report",    "TEXT"),
        ("mdt_opinions",  "JSONB"),
        ("radiogenomics", "JSONB"),
        ("patient_id",    "VARCHAR(100)"),
        ("scan_date",     "TIMESTAMP"),
        ("scan_label",    "VARCHAR(100)"),
    ]

    for col_name, col_type in additions:
        if col_name not in existing_cols:
            cur.execute(f"ALTER TABLE predictions ADD COLUMN {col_name} {col_type}")
            print(f"  + 추가: {col_name} {col_type}")
        else:
            print(f"  = 이미 존재: {col_name}")

    cur.close()
    conn.close()


def run_migrations(database_url: str) -> None:
    """lifespan 또는 CLI에서 호출 가능한 진입점."""
    if not database_url:
        return
    if "sqlite" in database_url:
        db_path = database_url.replace("sqlite:///", "").replace("sqlite://", "")
        _sqlite_migrate(db_path)
    elif "postgresql" in database_url:
        _postgres_migrate(database_url)
    else:
        print(f"[migrate] 지원하지 않는 DB 형식: {database_url}")
        return
    print("마이그레이션 완료.")


if __name__ == "__main__":
    # 환경 변수에서 DATABASE_URL 읽기
    import os
    sys.path.insert(0, str(Path(__file__).parent.parent))

    db_url = os.getenv("DATABASE_URL", "")

    if not db_url:
        try:
            from core.config import settings
            db_url = settings.database_url
        except Exception as e:
            print(f"설정 로드 실패: {e}")
            db_url = ""

    if not db_url:
        print("DATABASE_URL 환경 변수가 없습니다. SQLite 로컬 테스트용 DB를 찾습니다.")
        sqlite_path = Path(__file__).parent.parent / "brain_tumor.db"
        if sqlite_path.exists():
            print(f"SQLite DB 발견: {sqlite_path}")
            _sqlite_migrate(str(sqlite_path))
        else:
            print(f"SQLite DB 없음: {sqlite_path}")
            print("PostgreSQL DATABASE_URL을 환경 변수로 설정하거나 Docker Compose를 실행하세요.")
        sys.exit(0)

    if "sqlite" in db_url:
        db_path = db_url.replace("sqlite:///", "").replace("sqlite://", "")
        _sqlite_migrate(db_path)
    elif "postgresql" in db_url:
        _postgres_migrate(db_url)
    else:
        print(f"지원하지 않는 DB 형식: {db_url}")
        sys.exit(1)

    print("마이그레이션 완료.")
