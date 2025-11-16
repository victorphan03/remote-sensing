from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    # Database
    database_url: str = "postgresql://username:password@localhost:5432/remote_sensing"
    
    # Redis
    redis_url: str = "redis://localhost:6379/0"
    
    # Google Cloud
    google_cloud_project: str
    google_application_credentials: Optional[str] = None
    gcs_bucket_name: str
    
    # JWT
    jwt_secret_key: str
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    
    # FastAPI
    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    debug: bool = True
    
    # Celery
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/0"
    
    # Training
    model_checkpoint_path: str = "/app/models/checkpoints"
    training_data_path: str = "/app/data/training"
    max_training_jobs: int = 2
    
    # CORS
    allowed_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]
    
    class Config:
        env_file = ".env"


settings = Settings()