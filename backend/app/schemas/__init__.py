from datetime import datetime
from pydantic import BaseModel, EmailStr
from typing import Optional, List, Dict, Any
from uuid import UUID


# User schemas
class UserBase(BaseModel):
    email: EmailStr
    name: str

class UserCreate(UserBase):
    password: str

class UserResponse(UserBase):
    id: UUID
    is_active: bool
    created_at: datetime

    class Config:
        from_attributes = True


# Project schemas
class ProjectBase(BaseModel):
    name: str
    description: Optional[str] = None

class ProjectCreate(ProjectBase):
    pass

class ProjectUpdate(ProjectBase):
    status: Optional[str] = None

class ProjectResponse(ProjectBase):
    id: UUID
    user_id: UUID
    status: str
    created_at: datetime
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True


# Remote Sensing Image schemas
class RemoteSensingImageBase(BaseModel):
    filename: str
    width: Optional[int] = None
    height: Optional[int] = None
    bands: Optional[int] = None
    acquisition_date: Optional[datetime] = None

class RemoteSensingImageCreate(RemoteSensingImageBase):
    project_id: UUID
    gcs_path: str

class RemoteSensingImageResponse(RemoteSensingImageBase):
    id: UUID
    project_id: UUID
    gcs_path: str
    signed_url: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True


# Urban Mask schemas
class UrbanMaskBase(BaseModel):
    filename: str
    mask_type: str
    confidence_score: Optional[float] = None

class UrbanMaskCreate(UrbanMaskBase):
    image_id: UUID
    gcs_path: str

class UrbanMaskResponse(UrbanMaskBase):
    id: UUID
    image_id: UUID
    gcs_path: str
    signed_url: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True


# Training Job schemas
class TrainingJobBase(BaseModel):
    model_type: str
    hyperparameters: Dict[str, Any]

class TrainingJobCreate(TrainingJobBase):
    project_id: UUID

class TrainingJobResponse(TrainingJobBase):
    id: UUID
    project_id: UUID
    status: str
    progress: int
    logs: Optional[str] = None
    model_path: Optional[str] = None
    metrics: Optional[Dict[str, float]] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    created_at: datetime

    class Config:
        from_attributes = True


# Model schemas
class ModelBase(BaseModel):
    name: str
    model_type: str
    metrics: Dict[str, float]
    hyperparameters: Dict[str, Any]

class ModelCreate(ModelBase):
    project_id: UUID
    gcs_path: str

class ModelResponse(ModelBase):
    id: UUID
    project_id: UUID
    gcs_path: str
    is_active: bool
    created_at: datetime

    class Config:
        from_attributes = True


# Prediction Job schemas
class PredictionJobBase(BaseModel):
    confidence_threshold: float = 0.5

class PredictionJobCreate(PredictionJobBase):
    project_id: UUID
    model_id: UUID
    image_id: UUID

class PredictionJobResponse(PredictionJobBase):
    id: UUID
    project_id: UUID
    model_id: UUID
    image_id: UUID
    status: str
    result_mask_id: Optional[UUID] = None
    created_at: datetime

    class Config:
        from_attributes = True


# Authentication schemas
class Token(BaseModel):
    access_token: str
    token_type: str

class TokenData(BaseModel):
    email: Optional[str] = None

class LoginRequest(BaseModel):
    email: EmailStr
    password: str