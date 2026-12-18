"""Celery application: Redis broker, acks_late, reports + reports.dlq queues.

Only imported by worker processes / dispatch in celery mode; inline mode
(local dev, pytest) never touches it (see app.worker.tasks).
"""
from celery import Celery
from kombu import Queue

from app.core.config import settings

celery_app = Celery(
    "medreport",
    broker=settings.CELERY_BROKER_URL or settings.REDIS_URL,
    backend=settings.CELERY_RESULT_BACKEND or settings.REDIS_URL,
    include=["app.worker.tasks"],
)
celery_app.conf.update(
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    task_default_queue="reports",
    task_queues=(Queue("reports"), Queue("reports.dlq")),
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    task_track_started=True,
)
