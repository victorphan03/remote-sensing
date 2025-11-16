from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import uuid
from datetime import datetime

app = FastAPI(title="Mock Remote Sensing API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mock data
mock_user = {
    "id": str(uuid.uuid4()),
    "email": "admin@example.com",
    "name": "Admin User",
    "created_at": datetime.now().isoformat()
}

mock_projects = [
    {
        "id": str(uuid.uuid4()),
        "name": "Urban Growth Analysis - Ho Chi Minh City",
        "description": "Analyzing urban expansion patterns in HCMC using Landsat imagery",
        "user_id": mock_user["id"],
        "status": "active",
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat()
    },
    {
        "id": str(uuid.uuid4()),
        "name": "Coastal Development Monitoring",
        "description": "Monitoring coastal urban development using Sentinel-2 data",
        "user_id": mock_user["id"],
        "status": "active",
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat()
    }
]

mock_images = [
    {
        "id": str(uuid.uuid4()),
        "project_id": mock_projects[0]["id"],
        "filename": "landsat_hcmc_2023.tif",
        "gcs_path": "gs://demo-bucket/images/landsat_hcmc_2023.tif",
        "signed_url": "https://via.placeholder.com/800x600/4CAF50/FFFFFF?text=Landsat+Image",
        "width": 1024,
        "height": 1024,
        "bands": 3,
        "acquisition_date": "2023-06-15T10:30:00Z",
        "created_at": datetime.now().isoformat()
    }
]

mock_masks = [
    {
        "id": str(uuid.uuid4()),
        "image_id": mock_images[0]["id"],
        "filename": "urban_mask_hcmc_2023.png",
        "gcs_path": "gs://demo-bucket/masks/urban_mask_hcmc_2023.png",
        "signed_url": "https://via.placeholder.com/800x600/FF5722/FFFFFF?text=Urban+Mask",
        "mask_type": "ground_truth",
        "confidence_score": 0.95,
        "created_at": datetime.now().isoformat()
    }
]

# Models
class LoginRequest(BaseModel):
    email: str
    password: str

class Token(BaseModel):
    access_token: str
    token_type: str

class ProjectCreate(BaseModel):
    name: str
    description: Optional[str] = None

# Auth endpoints
@app.post("/auth/login")
def login(login_data: LoginRequest):
    if login_data.email == "admin@example.com" and login_data.password == "password":
        return {
            "access_token": "mock-jwt-token",
            "token_type": "bearer",
            "user": mock_user
        }
    raise HTTPException(status_code=401, detail="Invalid credentials")

@app.post("/auth/register")
def register():
    return mock_user

# Project endpoints
@app.get("/api/projects")
def get_projects():
    return mock_projects

@app.post("/api/projects")
def create_project(project: ProjectCreate):
    new_project = {
        "id": str(uuid.uuid4()),
        "name": project.name,
        "description": project.description,
        "user_id": mock_user["id"],
        "status": "active",
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat()
    }
    mock_projects.append(new_project)
    return new_project

@app.get("/api/projects/{project_id}")
def get_project(project_id: str):
    project = next((p for p in mock_projects if p["id"] == project_id), None)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    return project

@app.get("/api/projects/{project_id}/images")
def get_project_images(project_id: str):
    return [img for img in mock_images if img["project_id"] == project_id]

@app.get("/api/projects/{project_id}/masks")
def get_project_masks(project_id: str):
    project_images = [img["id"] for img in mock_images if img["project_id"] == project_id]
    return [mask for mask in mock_masks if mask["image_id"] in project_images]

@app.post("/api/projects/{project_id}/train")
def start_training(project_id: str):
    training_job = {
        "id": str(uuid.uuid4()),
        "project_id": project_id,
        "status": "running",
        "model_type": "unet",
        "hyperparameters": {
            "batch_size": 8,
            "learning_rate": 0.001,
            "epochs": 50
        },
        "progress": 25,
        "created_at": datetime.now().isoformat()
    }
    return training_job

@app.get("/api/projects/{project_id}/training-jobs")
def get_training_jobs(project_id: str):
    return [
        {
            "id": str(uuid.uuid4()),
            "project_id": project_id,
            "status": "completed",
            "model_type": "unet",
            "hyperparameters": {"batch_size": 8, "learning_rate": 0.001, "epochs": 50},
            "progress": 100,
            "metrics": {"val_iou": 0.85, "val_f1": 0.89},
            "created_at": "2023-11-15T10:00:00Z",
            "completed_at": "2023-11-15T12:30:00Z"
        },
        {
            "id": str(uuid.uuid4()),
            "project_id": project_id,
            "status": "running",
            "model_type": "deeplabv3",
            "hyperparameters": {"batch_size": 16, "learning_rate": 0.0005, "epochs": 30},
            "progress": 60,
            "created_at": datetime.now().isoformat()
        }
    ]

@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "mock-remote-sensing-api"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)