import asyncio
import functools
from sqlalchemy import select, desc
from db.models import PredictionRecord, JobRecord
from db.database import SessionLocal


def _create_prediction_sync(data: dict) -> PredictionRecord:
    with SessionLocal() as s:
        record = PredictionRecord(**data)
        s.add(record)
        s.commit()
        s.refresh(record)
        return record


def _get_history_sync(skip: int, limit: int) -> list[PredictionRecord]:
    with SessionLocal() as s:
        return s.execute(
            select(PredictionRecord)
            .order_by(desc(PredictionRecord.created_at))
            .offset(skip).limit(limit)
        ).scalars().all()


def _get_by_id_sync(record_id: int) -> PredictionRecord | None:
    with SessionLocal() as s:
        return s.get(PredictionRecord, record_id)


def _get_by_subject_id_sync(subject_id: str) -> PredictionRecord | None:
    with SessionLocal() as s:
        return s.execute(
            select(PredictionRecord)
            .where(PredictionRecord.subject_id == subject_id)
            .order_by(desc(PredictionRecord.created_at))
            .limit(1)
        ).scalars().first()


def _update_report_sync(record_id: int, report: str) -> PredictionRecord | None:
    with SessionLocal() as s:
        record = s.get(PredictionRecord, record_id)
        if record:
            record.report = report
            s.commit()
            s.refresh(record)
        return record


# ── async 인터페이스 (FastAPI 라우터에서 await 가능) ─────────────────────────

async def create_prediction(db, data: dict) -> PredictionRecord:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _create_prediction_sync, data)


async def get_history(db, skip: int = 0, limit: int = 50) -> list[PredictionRecord]:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _get_history_sync, skip, limit)


async def get_prediction_by_id(db, record_id: int) -> PredictionRecord | None:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _get_by_id_sync, record_id)


async def get_prediction_by_subject_id(subject_id: str) -> PredictionRecord | None:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _get_by_subject_id_sync, subject_id)


async def update_report(db, record_id: int, report: str) -> PredictionRecord | None:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None, _update_report_sync, record_id, report
    )


# ── MDT / Radiogenomics / Longitudinal ───────────────────────────────────────

def _update_fields_sync(record_id: int, **kwargs) -> PredictionRecord | None:
    with SessionLocal() as s:
        record = s.get(PredictionRecord, record_id)
        if record:
            for k, v in kwargs.items():
                if hasattr(record, k):
                    setattr(record, k, v)
            s.commit()
            s.refresh(record)
        return record


async def update_record_fields(record_id: int, **kwargs) -> PredictionRecord | None:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None, functools.partial(_update_fields_sync, record_id, **kwargs)
    )


def _get_patient_timeline_sync(patient_id: str) -> list[PredictionRecord]:
    with SessionLocal() as s:
        from sqlalchemy import asc, nullsfirst
        rows = s.execute(
            select(PredictionRecord)
            .where(PredictionRecord.patient_id == patient_id)
            .order_by(
                nullsfirst(asc(PredictionRecord.scan_date)),
                asc(PredictionRecord.created_at),
            )
        ).scalars().all()
        return list(rows)


async def get_patient_timeline(patient_id: str) -> list[PredictionRecord]:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _get_patient_timeline_sync, patient_id)


# ── JobRecord CRUD ────────────────────────────────────────────────────────────

def _create_job_sync(job_id: str, subject_id: str, mode: str, file_exts: dict) -> JobRecord:
    with SessionLocal() as s:
        job = JobRecord(
            job_id=job_id,
            subject_id=subject_id,
            status="running",
            mode=mode,
            file_exts=file_exts,
        )
        s.add(job)
        s.commit()
        return job


def _update_job_sync(job_id: str, **kwargs) -> None:
    with SessionLocal() as s:
        job = s.get(JobRecord, job_id)
        if job:
            for k, v in kwargs.items():
                setattr(job, k, v)
            s.commit()


def _get_job_sync(job_id: str) -> JobRecord | None:
    with SessionLocal() as s:
        return s.get(JobRecord, job_id)


async def create_job(job_id: str, subject_id: str, mode: str, file_exts: dict) -> None:
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, _create_job_sync, job_id, subject_id, mode, file_exts)


async def update_job(job_id: str, **kwargs) -> None:
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, functools.partial(_update_job_sync, job_id, **kwargs))


async def get_job(job_id: str) -> JobRecord | None:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _get_job_sync, job_id)
