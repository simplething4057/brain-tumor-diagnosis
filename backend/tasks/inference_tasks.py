"""
Celery 추론 태스크.

CELERY_ENABLED=True 일 때 ML 추론을 별도 Celery 워커에서 실행한다.
Redis가 없는 개발 환경에서는 asyncio 폴백 모드로 동작한다.
"""
from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger

# backend root를 sys.path에 추가 (Celery 워커 프로세스 실행 시 필요)
_root = str(Path(__file__).resolve().parents[1])
if _root not in sys.path:
    sys.path.insert(0, _root)

from tasks.celery_app import celery_app, CELERY_ENABLED


def run_inference_celery(job_id: str, subject_id: str, seg_path: str, mri_paths: dict) -> dict:
    """
    Celery 태스크로 ML 추론을 실행한다.
    CELERY_ENABLED가 False이면 동기적으로 직접 실행한다 (개발·테스트 환경).
    """
    if CELERY_ENABLED:
        result = _celery_inference_task.delay(job_id, subject_id, seg_path, mri_paths)
        return {"task_id": result.id, "status": "queued"}
    else:
        return _run_inference_sync(job_id, subject_id, seg_path, mri_paths)


def _run_inference_sync(job_id: str, subject_id: str, seg_path: str, mri_paths: dict) -> dict:
    """동기 직접 실행 (Celery 없는 환경용)."""
    from pipeline.predict import run_prediction, run_prediction_hybrid, run_prediction_no_seg

    seg = Path(seg_path) if seg_path else None
    mri = {k: Path(v) for k, v in mri_paths.items()} if mri_paths else {}

    if seg is not None and mri:
        return run_prediction_hybrid(subject_id, seg, mri)
    elif seg is not None:
        return run_prediction(subject_id, seg)
    else:
        return run_prediction_no_seg(subject_id, mri)


if CELERY_ENABLED:
    @celery_app.task(
        name="tasks.inference_tasks.celery_inference_task",
        bind=True,
        max_retries=2,
        default_retry_delay=10,
    )
    def _celery_inference_task(self, job_id: str, subject_id: str,
                                seg_path: str, mri_paths: dict) -> dict:
        """
        Celery 워커에서 실행되는 추론 태스크.
        결과를 DB에 직접 기록하고 job 상태를 업데이트한다.
        """
        from db.database import SessionLocal
        from db import crud

        db = SessionLocal()
        try:
            logger.info(f"[Celery] 추론 시작: job={job_id}, subject={subject_id}")

            # DB job 상태 → running
            crud.update_job_status(db, job_id, "running")
            db.commit()

            result = _run_inference_sync(job_id, subject_id, seg_path, mri_paths)

            # DB job 상태 → done
            crud.save_prediction(db, result)
            crud.update_job_status(db, job_id, "done", prediction_id=result.get("id"))
            db.commit()

            logger.info(f"[Celery] 추론 완료: job={job_id}, pred={result.get('prediction')}")
            return result

        except Exception as e:
            logger.error(f"[Celery] 추론 실패: job={job_id}, error={e}")
            crud.update_job_status(db, job_id, "failed", error=str(e))
            db.commit()
            raise self.retry(exc=e)
        finally:
            db.close()
else:
    def _celery_inference_task(*args, **kwargs):  # type: ignore[misc]
        raise RuntimeError("Celery가 활성화되지 않았습니다. REDIS_URL을 설정하세요.")
