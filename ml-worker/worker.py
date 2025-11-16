from celery import Celery
import os
import sys
import torch
import traceback
import uuid
from datetime import datetime
from typing import Dict, Any, List, Optional
import logging
from pathlib import Path

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.models.segmentation import create_model
from src.data.dataset import create_dataloaders
from src.training.trainer import create_trainer

# Celery configuration
celery_app = Celery(
    "ml-worker",
    broker=os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0"),
    backend=os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/0"),
)

# Configure Celery
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@celery_app.task(bind=True)
def train_model(self, job_id: str, config: Optional[Dict[str, Any]] = None):
    """
    Celery task for training segmentation models.
    
    Args:
        job_id: Training job ID from database
        config: Training configuration containing:
            - model_type: str (unet, deeplabv3, segnet)
            - hyperparameters: dict
            - project_id: str
            - data_paths: dict with train/val image and mask paths
    """
    try:
        logger.info(f"Starting training job {job_id}")
        
        # Update task status
        self.update_state(
            state="PROGRESS",
            meta={"message": "Initializing training...", "progress": 0}
        )
        
        # Default configuration
        if config is None:
            config = get_default_config()
        
        # Extract configuration
        model_type = config.get("model_type", "unet")
        hyperparameters = config.get("hyperparameters", {})
        project_id = config.get("project_id")
        data_paths = config.get("data_paths", {})
        
        # Validate required parameters
        if not all([project_id, data_paths]):
            raise ValueError("Missing required parameters: project_id and data_paths")
        
        # Setup paths
        checkpoint_dir = Path(f"/tmp/models/{job_id}")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Progress callback
        def progress_callback(progress: int, metric_value: float):
            self.update_state(
                state="PROGRESS",
                meta={
                    "message": f"Training epoch in progress...",
                    "progress": progress,
                    "current_metric": metric_value
                }
            )
        
        # Create model
        logger.info(f"Creating {model_type} model...")
        model = create_model(
            model_type=model_type,
            **hyperparameters.get("model_params", {})
        )
        
        # Create data loaders
        logger.info("Creating data loaders...")
        train_loader, val_loader = create_dataloaders(
            train_image_paths=data_paths["train_images"],
            train_mask_paths=data_paths["train_masks"],
            val_image_paths=data_paths["val_images"],
            val_mask_paths=data_paths["val_masks"],
            batch_size=hyperparameters.get("batch_size", 8),
            num_workers=hyperparameters.get("num_workers", 4),
            image_size=tuple(hyperparameters.get("image_size", [512, 512])),
        )
        
        self.update_state(
            state="PROGRESS",
            meta={"message": "Data loaders created, starting training...", "progress": 10}
        )
        
        # Create trainer
        trainer = create_trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            learning_rate=hyperparameters.get("learning_rate", 1e-3),
            weight_decay=hyperparameters.get("weight_decay", 1e-4),
            checkpoint_dir=str(checkpoint_dir),
        )
        
        # Start training
        epochs = hyperparameters.get("epochs", 50)
        trainer.train(
            epochs=epochs,
            save_best=True,
            save_last=True,
            early_stopping_patience=hyperparameters.get("early_stopping_patience"),
            progress_callback=progress_callback,
        )
        
        # Get final metrics
        final_metrics = {
            "best_val_score": trainer.best_val_score,
            "final_train_loss": trainer.training_history["train_loss"][-1],
            "final_val_loss": trainer.training_history["val_loss"][-1],
            "final_val_iou": trainer.training_history["val_iou"][-1],
            "final_val_f1": trainer.training_history["val_f1"][-1],
        }
        
        # Save model to storage (would upload to GCS in production)
        model_path = str(checkpoint_dir / "best_model.pth")
        
        logger.info(f"Training completed successfully for job {job_id}")
        
        return {
            "status": "completed",
            "message": "Training completed successfully",
            "metrics": final_metrics,
            "model_path": model_path,
            "progress": 100,
        }
        
    except Exception as e:
        logger.error(f"Training failed for job {job_id}: {str(e)}")
        logger.error(traceback.format_exc())
        
        return {
            "status": "failed",
            "message": f"Training failed: {str(e)}",
            "progress": 0,
        }


@celery_app.task(bind=True)
def predict_mask(self, job_id: str, config: Dict[str, Any]):
    """
    Celery task for running inference on remote sensing images.
    
    Args:
        job_id: Prediction job ID
        config: Prediction configuration containing:
            - model_path: str - path to trained model
            - image_path: str - path to input image
            - output_path: str - path to save prediction
            - confidence_threshold: float
    """
    try:
        logger.info(f"Starting prediction job {job_id}")
        
        self.update_state(
            state="PROGRESS",
            meta={"message": "Loading model...", "progress": 10}
        )
        
        model_path = config["model_path"]
        image_path = config["image_path"]
        output_path = config["output_path"]
        confidence_threshold = config.get("confidence_threshold", 0.5)
        
        # Load model
        checkpoint = torch.load(model_path, map_location="cpu")
        model_type = config.get("model_type", "unet")
        
        model = create_model(model_type)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        
        self.update_state(
            state="PROGRESS",
            meta={"message": "Running inference...", "progress": 50}
        )
        
        # Load and preprocess image
        from src.data.dataset import get_validation_transforms
        import cv2
        import numpy as np
        
        # Load image
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        transform = get_validation_transforms()
        transformed = transform(image=image)
        input_tensor = transformed["image"].unsqueeze(0)
        
        # Run inference
        with torch.no_grad():
            output = model(input_tensor)
            prediction = torch.sigmoid(output) > confidence_threshold
            prediction = prediction.squeeze().cpu().numpy().astype(np.uint8) * 255
        
        # Save prediction
        cv2.imwrite(output_path, prediction)
        
        self.update_state(
            state="PROGRESS",
            meta={"message": "Prediction completed", "progress": 100}
        )
        
        logger.info(f"Prediction completed successfully for job {job_id}")
        
        return {
            "status": "completed",
            "message": "Prediction completed successfully",
            "output_path": output_path,
            "progress": 100,
        }
        
    except Exception as e:
        logger.error(f"Prediction failed for job {job_id}: {str(e)}")
        logger.error(traceback.format_exc())
        
        return {
            "status": "failed",
            "message": f"Prediction failed: {str(e)}",
            "progress": 0,
        }


def get_default_config() -> Dict[str, Any]:
    """Get default training configuration."""
    return {
        "model_type": "unet",
        "hyperparameters": {
            "batch_size": 8,
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "epochs": 50,
            "image_size": [512, 512],
            "num_workers": 4,
            "early_stopping_patience": 10,
            "model_params": {
                "encoder_name": "resnet34",
                "encoder_weights": "imagenet",
                "in_channels": 3,
                "classes": 1,
            }
        }
    }


if __name__ == "__main__":
    # Start Celery worker
    celery_app.start()