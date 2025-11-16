from sqlalchemy import Column, String, DateTime, Boolean, Text, Integer, Float, ForeignKey, JSON
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
import uuid
from app.core.database import Base


class User(Base):
    __tablename__ = "users"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email = Column(String, unique=True, index=True, nullable=False)
    name = Column(String, nullable=False)
    hashed_password = Column(String, nullable=False)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # Relationships
    projects = relationship("Project", back_populates="user")


class Project(Base):
    __tablename__ = "projects"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name = Column(String, nullable=False)
    description = Column(Text)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False)
    status = Column(String, default="active")  # active, archived
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # Relationships
    user = relationship("User", back_populates="projects")
    images = relationship("RemoteSensingImage", back_populates="project")
    training_jobs = relationship("TrainingJob", back_populates="project")
    models = relationship("Model", back_populates="project")
    prediction_jobs = relationship("PredictionJob", back_populates="project")


class RemoteSensingImage(Base):
    __tablename__ = "remote_sensing_images"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    project_id = Column(UUID(as_uuid=True), ForeignKey("projects.id"), nullable=False)
    filename = Column(String, nullable=False)
    gcs_path = Column(String, nullable=False)
    width = Column(Integer)
    height = Column(Integer)
    bands = Column(Integer)
    acquisition_date = Column(DateTime(timezone=True))
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # Relationships
    project = relationship("Project", back_populates="images")
    masks = relationship("UrbanMask", back_populates="image")
    prediction_jobs = relationship("PredictionJob", back_populates="image")


class UrbanMask(Base):
    __tablename__ = "urban_masks"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    image_id = Column(UUID(as_uuid=True), ForeignKey("remote_sensing_images.id"), nullable=False)
    filename = Column(String, nullable=False)
    gcs_path = Column(String, nullable=False)
    mask_type = Column(String, nullable=False)  # ground_truth, prediction
    confidence_score = Column(Float)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # Relationships
    image = relationship("RemoteSensingImage", back_populates="masks")


class TrainingJob(Base):
    __tablename__ = "training_jobs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    project_id = Column(UUID(as_uuid=True), ForeignKey("projects.id"), nullable=False)
    status = Column(String, default="pending")  # pending, running, completed, failed
    model_type = Column(String, nullable=False)
    hyperparameters = Column(JSON)
    progress = Column(Integer, default=0)
    logs = Column(Text)
    model_path = Column(String)
    metrics = Column(JSON)
    started_at = Column(DateTime(timezone=True))
    completed_at = Column(DateTime(timezone=True))
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # Relationships
    project = relationship("Project", back_populates="training_jobs")


class Model(Base):
    __tablename__ = "models"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    project_id = Column(UUID(as_uuid=True), ForeignKey("projects.id"), nullable=False)
    name = Column(String, nullable=False)
    model_type = Column(String, nullable=False)
    gcs_path = Column(String, nullable=False)
    metrics = Column(JSON)
    hyperparameters = Column(JSON)
    is_active = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # Relationships
    project = relationship("Project", back_populates="models")
    prediction_jobs = relationship("PredictionJob", back_populates="model")


class PredictionJob(Base):
    __tablename__ = "prediction_jobs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    project_id = Column(UUID(as_uuid=True), ForeignKey("projects.id"), nullable=False)
    model_id = Column(UUID(as_uuid=True), ForeignKey("models.id"), nullable=False)
    image_id = Column(UUID(as_uuid=True), ForeignKey("remote_sensing_images.id"), nullable=False)
    status = Column(String, default="pending")  # pending, running, completed, failed
    result_mask_id = Column(UUID(as_uuid=True), ForeignKey("urban_masks.id"))
    confidence_threshold = Column(Float, default=0.5)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # Relationships
    project = relationship("Project", back_populates="prediction_jobs")
    model = relationship("Model", back_populates="prediction_jobs")
    image = relationship("RemoteSensingImage", back_populates="prediction_jobs")
    result_mask = relationship("UrbanMask")