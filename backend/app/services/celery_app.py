from celery import Celery
from app.core.config import settings

# Create Celery instance
celery_app = Celery(
    "remote-sensing-ml",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["app.services.ml_tasks"]
)

# Configure Celery
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    worker_max_tasks_per_child=1000,
)

# Task routing
celery_app.conf.task_routes = {
    "app.services.ml_tasks.train_model": {"queue": "training"},
    "app.services.ml_tasks.predict_mask": {"queue": "prediction"},
}