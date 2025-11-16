import os
import sys
import uuid
from datetime import datetime
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Add backend app to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'backend'))

from app.models import TrainingJob, PredictionJob
from app.core.config import settings
from worker import train_model, predict_mask, celery_app

# Database setup for worker
engine = create_engine(settings.database_url)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


@celery_app.task(bind=True)
def update_training_job_status(self, job_id: str, status: str, **kwargs):
    """Update training job status in database."""
    db = SessionLocal()
    try:
        job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
        if job:
            job.status = status
            
            if "progress" in kwargs:
                job.progress = kwargs["progress"]
            
            if "logs" in kwargs:
                job.logs = kwargs["logs"]
            
            if "metrics" in kwargs:
                job.metrics = kwargs["metrics"]
            
            if "model_path" in kwargs:
                job.model_path = kwargs["model_path"]
            
            if status == "running" and not job.started_at:
                job.started_at = datetime.utcnow()
            
            if status in ["completed", "failed"]:
                job.completed_at = datetime.utcnow()
            
            db.commit()
            
    except Exception as e:
        db.rollback()
        raise e
    finally:
        db.close()


@celery_app.task(bind=True) 
def update_prediction_job_status(self, job_id: str, status: str, **kwargs):
    """Update prediction job status in database."""
    db = SessionLocal()
    try:
        job = db.query(PredictionJob).filter(PredictionJob.id == job_id).first()
        if job:
            job.status = status
            
            if "result_mask_id" in kwargs:
                job.result_mask_id = kwargs["result_mask_id"]
            
            db.commit()
            
    except Exception as e:
        db.rollback()
        raise e
    finally:
        db.close()


# Task routing and monitoring
celery_app.conf.task_routes = {
    "worker.train_model": {"queue": "training"},
    "worker.predict_mask": {"queue": "prediction"},
    "ml_tasks.update_training_job_status": {"queue": "database"},
    "ml_tasks.update_prediction_job_status": {"queue": "database"},
}

# Result backend settings
celery_app.conf.result_expires = 3600  # 1 hour
celery_app.conf.task_result_expires = 3600

# Worker settings for ML tasks
celery_app.conf.worker_prefetch_multiplier = 1  # Process one ML task at a time
celery_app.conf.task_acks_late = True
celery_app.conf.worker_max_tasks_per_child = 1  # Restart worker after each ML task