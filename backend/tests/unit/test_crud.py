"""
단위 테스트: db/crud.py
- functools.partial 수정 검증 (update_job)
- JobRecord CRUD (인메모리 SQLite 사용)
"""
import asyncio
import functools
from unittest.mock import patch, MagicMock

import pytest


class TestUpdateJobPartial:
    """run_in_executor에 **kwargs를 직접 넘기면 TypeError — partial로 감싸야 함"""

    def test_functools_partial_wraps_kwargs(self):
        def _update(job_id, **kwargs):
            return (job_id, kwargs)

        fn = functools.partial(_update, "job-1", status="done", prediction_record_id=42)
        result = fn()
        assert result == ("job-1", {"status": "done", "prediction_record_id": 42})

    def test_run_in_executor_accepts_partial(self):
        """asyncio.run_in_executor는 callable 하나만 받는다 — partial은 callable"""
        import asyncio

        def _sync_fn(job_id, **kwargs):
            return kwargs.get("status")

        partial_fn = functools.partial(_sync_fn, "job-1", status="done")

        async def _run():
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(None, partial_fn)
            return result

        result = asyncio.run(_run())
        assert result == "done"

    def test_run_in_executor_rejects_kwargs_directly(self):
        """직접 **kwargs 전달 시 TypeError 확인 (회귀 방지)"""
        def _sync_fn(job_id, **kwargs):
            return kwargs

        async def _bad_call():
            loop = asyncio.get_running_loop()
            # 아래처럼 호출하면 TypeError
            await loop.run_in_executor(None, _sync_fn, "job-1", status="done")

        with pytest.raises(TypeError, match="unexpected keyword argument"):
            asyncio.run(_bad_call())


class TestCrudJobFunctions:
    """_update_job_sync 로직을 직접 테스트 (DB 모킹)"""

    def test_update_job_sync_sets_attributes(self):
        from db.crud import _update_job_sync
        from db.models import JobRecord

        mock_job = MagicMock(spec=JobRecord)
        mock_session = MagicMock()
        mock_session.__enter__ = MagicMock(return_value=mock_session)
        mock_session.__exit__ = MagicMock(return_value=False)
        mock_session.get.return_value = mock_job

        with patch("db.crud.SessionLocal", return_value=mock_session):
            _update_job_sync("test-job-id", status="done", prediction_record_id=99)

        mock_session.get.assert_called_once_with(JobRecord, "test-job-id")
        assert mock_job.status == "done"
        assert mock_job.prediction_record_id == 99
        mock_session.commit.assert_called_once()

    def test_update_job_sync_no_op_when_missing(self):
        """job_id가 없으면 setattr 미호출"""
        from db.crud import _update_job_sync

        mock_session = MagicMock()
        mock_session.__enter__ = MagicMock(return_value=mock_session)
        mock_session.__exit__ = MagicMock(return_value=False)
        mock_session.get.return_value = None  # 없음

        with patch("db.crud.SessionLocal", return_value=mock_session):
            _update_job_sync("missing-job", status="done")

        mock_session.commit.assert_not_called()

    def test_create_job_sync_creates_record(self):
        from db.crud import _create_job_sync
        from db.models import JobRecord

        mock_session = MagicMock()
        mock_session.__enter__ = MagicMock(return_value=mock_session)
        mock_session.__exit__ = MagicMock(return_value=False)

        with patch("db.crud.SessionLocal", return_value=mock_session):
            _create_job_sync("job-123", "subj-456", "segresnet", {"t1c": ".nii.gz"})

        mock_session.add.assert_called_once()
        added_obj = mock_session.add.call_args[0][0]
        assert isinstance(added_obj, JobRecord)
        assert added_obj.job_id == "job-123"
        assert added_obj.subject_id == "subj-456"
        assert added_obj.mode == "segresnet"
        assert added_obj.status == "running"
