"""
Celery 애플리케이션 설정.

REDIS_URL 환경변수가 설정된 경우 Celery를 활성화한다.
설정되지 않은 경우 None을 반환해 asyncio 폴백 모드로 동작한다.
"""
from __future__ import annotations

import os
from typing import Optional

_REDIS_URL = os.environ.get("REDIS_URL", "")


def get_celery_app():
    """Celery 앱 반환. REDIS_URL이 없으면 None."""
    if not _REDIS_URL:
        return None

    try:
        from celery import Celery

        app = Celery(
            "brain_tumor",
            broker=_REDIS_URL,
            backend=_REDIS_URL,
        )
        app.conf.update(
            task_serializer="json",
            accept_content=["json"],
            result_serializer="json",
            timezone="Asia/Seoul",
            enable_utc=True,
            task_track_started=True,
            worker_prefetch_multiplier=1,  # ML 작업은 긴 작업이므로 1개씩 처리
            task_acks_late=True,           # 작업 완료 후 ACK → 실패 시 재시도 가능
        )
        return app
    except ImportError:
        return None


celery_app = get_celery_app()
CELERY_ENABLED = celery_app is not None
