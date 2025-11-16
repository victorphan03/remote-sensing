from fastapi import FastAPI, HTTPException, Depends, status, UploadFile, File
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from typing import List, Optional
import uuid

from app.core.config import settings
from app.core.database import get_db, engine
from app.core.security import create_access_token, verify_token, verify_password, get_password_hash
from app.models import User, Project, RemoteSensingImage, UrbanMask, TrainingJob, Model, PredictionJob, Base
from app.schemas import (
    UserCreate, UserResponse, LoginRequest, Token,
    ProjectCreate, ProjectResponse, ProjectUpdate,
    RemoteSensingImageResponse, RemoteSensingImageCreate,
    UrbanMaskResponse, UrbanMaskCreate,
    TrainingJobCreate, TrainingJobResponse,
    ModelResponse, ModelCreate,
    PredictionJobCreate, PredictionJobResponse
)
from app.services.gcs import gcs_service
from app.services.celery_app import celery_app

# Create tables
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="Remote Sensing Urban Segmentation API",
    description="API for remote sensing image analysis and urban segmentation",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer()

def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db)
):
    """Get current authenticated user."""
    payload = verify_token(credentials.credentials)
    email = payload.get("sub")
    
    if not email:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials"
        )
    
    user = db.query(User).filter(User.email == email).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found"
        )
    
    return user


# Authentication endpoints
@app.post("/auth/register", response_model=UserResponse)
def register(user_data: UserCreate, db: Session = Depends(get_db)):
    """Register a new user."""
    # Check if user already exists
    if db.query(User).filter(User.email == user_data.email).first():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered"
        )
    
    # Create new user
    hashed_password = get_password_hash(user_data.password)
    user = User(
        email=user_data.email,
        name=user_data.name,
        hashed_password=hashed_password
    )
    
    db.add(user)
    db.commit()
    db.refresh(user)
    
    return user


@app.post("/auth/login", response_model=Token)
def login(login_data: LoginRequest, db: Session = Depends(get_db)):
    """Login user and return access token."""
    user = db.query(User).filter(User.email == login_data.email).first()
    
    if not user or not verify_password(login_data.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password"
        )
    
    access_token = create_access_token(data={"sub": user.email})
    return {"access_token": access_token, "token_type": "bearer"}


# Project endpoints
@app.get("/api/projects", response_model=List[ProjectResponse])
def get_projects(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get all projects for the current user."""
    projects = db.query(Project).filter(Project.user_id == current_user.id).all()
    return projects


@app.post("/api/projects", response_model=ProjectResponse)
def create_project(
    project_data: ProjectCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Create a new project."""
    project = Project(
        name=project_data.name,
        description=project_data.description,
        user_id=current_user.id
    )
    
    db.add(project)
    db.commit()
    db.refresh(project)
    
    return project


@app.get("/api/projects/{project_id}", response_model=ProjectResponse)
def get_project(
    project_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get a specific project."""
    project = db.query(Project).filter(
        Project.id == project_id,
        Project.user_id == current_user.id
    ).first()
    
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    
    return project


# Image endpoints
@app.get("/api/projects/{project_id}/images", response_model=List[RemoteSensingImageResponse])
def get_project_images(
    project_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get all images for a project."""
    # Verify project ownership
    project = db.query(Project).filter(
        Project.id == project_id,
        Project.user_id == current_user.id
    ).first()
    
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    
    images = db.query(RemoteSensingImage).filter(
        RemoteSensingImage.project_id == project_id
    ).all()
    
    # Generate signed URLs for each image
    for image in images:
        blob_name = image.gcs_path.replace(f"gs://{gcs_service.bucket_name}/", "")
        image.signed_url = gcs_service.generate_signed_url(blob_name)
    
    return images


@app.post("/api/projects/{project_id}/images/upload")
async def upload_image(
    project_id: uuid.UUID,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Upload a remote sensing image to a project."""
    # Verify project ownership
    project = db.query(Project).filter(
        Project.id == project_id,
        Project.user_id == current_user.id
    ).first()
    
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    
    # Generate unique filename
    file_extension = file.filename.split('.')[-1]
    blob_name = f"projects/{project_id}/images/{uuid.uuid4()}.{file_extension}"
    
    # Upload to GCS
    gcs_path = gcs_service.upload_file_object(file.file, blob_name)
    
    # Save image metadata to database
    image = RemoteSensingImage(
        project_id=project_id,
        filename=file.filename,
        gcs_path=gcs_path
    )
    
    db.add(image)
    db.commit()
    db.refresh(image)
    
    return {"message": "Image uploaded successfully", "image_id": image.id}


# Training endpoints
@app.post("/api/projects/{project_id}/train", response_model=TrainingJobResponse)
def start_training(
    project_id: uuid.UUID,
    training_config: TrainingJobCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Start model training for a project."""
    # Verify project ownership
    project = db.query(Project).filter(
        Project.id == project_id,
        Project.user_id == current_user.id
    ).first()
    
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    
    # Check if there are images and masks for training
    images = db.query(RemoteSensingImage).filter(
        RemoteSensingImage.project_id == project_id
    ).all()
    
    if not images:
        raise HTTPException(
            status_code=400, 
            detail="No images found for training"
        )
    
    # Create training job
    job = TrainingJob(
        project_id=project_id,
        model_type=training_config.model_type,
        hyperparameters=training_config.hyperparameters
    )
    
    db.add(job)
    db.commit()
    db.refresh(job)
    
    # Start training task
    celery_app.send_task(
        "app.services.ml_tasks.train_model",
        args=[str(job.id)],
        queue="training"
    )
    
    return job


@app.get("/api/projects/{project_id}/training-jobs", response_model=List[TrainingJobResponse])
def get_training_jobs(
    project_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get all training jobs for a project."""
    # Verify project ownership
    project = db.query(Project).filter(
        Project.id == project_id,
        Project.user_id == current_user.id
    ).first()
    
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    
    jobs = db.query(TrainingJob).filter(
        TrainingJob.project_id == project_id
    ).order_by(TrainingJob.created_at.desc()).all()
    
    return jobs


# Health check
@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "remote-sensing-api"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.backend_host,
        port=settings.backend_port,
        reload=settings.debug
    )