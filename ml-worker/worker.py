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
import json

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import from updated model registry system
from src.models.registry import (
    ModelConfig, ModelType, create_model, list_available_models,
    get_model_registry
)
from src.models.registry.loader import model_loader, validate_model_file, register_model_file
from src.data.dataset import create_dataloaders
from src.training.trainer import create_model_trainer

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
    Celery task for training segmentation models with flexible model selection.
    
    Args:
        job_id: Training job ID from database
        config: Training configuration containing:
            - model_type: str (unet, deeplabv3_plus, attention_unet, custom_cnn, pretrained)
            - model_config: dict with model-specific parameters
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
        model_config = config.get("model_config", {})
        hyperparameters = config.get("hyperparameters", {})
        project_id = config.get("project_id")
        data_paths = config.get("data_paths", {})
        
        # Validate required parameters
        if not all([project_id, data_paths]):
            raise ValueError("Missing required parameters: project_id and data_paths")
        
        # Setup paths
        checkpoint_dir = Path(f"/tmp/models/{job_id}")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Log available models
        available_models = list_available_models()
        logger.info(f"Available models: {available_models}")
        
        # Validate model type
        if model_type not in available_models:
            # Check if it's a pretrained model path
            if model_type == "pretrained" or model_config.get("model_path"):
                logger.info("Using custom pretrained model")
            else:
                raise ValueError(f"Unknown model type: {model_type}. Available: {available_models}")
        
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
        
        # Create data loaders first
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
            meta={"message": "Creating model...", "progress": 10}
        )
        
        # Create trainer with model type and configuration
        logger.info(f"Creating trainer for {model_type} model...")
        trainer = create_model_trainer(
            model_type=model_type,
            train_loader=train_loader,
            val_loader=val_loader,
            model_config=model_config,
            training_config=hyperparameters,
            checkpoint_dir=str(checkpoint_dir),
        )
        
        self.update_state(
            state="PROGRESS",
            meta={"message": "Model created, starting training...", "progress": 15}
        )
        
        # Log model information
        model_summary = trainer.get_model_summary()
        logger.info(f"Model summary: {json.dumps(model_summary, indent=2)}")
        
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
            "final_train_loss": trainer.training_history["train_loss"][-1] if trainer.training_history["train_loss"] else 0,
            "final_val_loss": trainer.training_history["val_loss"][-1] if trainer.training_history["val_loss"] else 0,
            "final_val_iou": trainer.training_history["val_iou"][-1] if trainer.training_history["val_iou"] else 0,
            "final_val_f1": trainer.training_history["val_f1"][-1] if trainer.training_history["val_f1"] else 0,
        }
        
        # Save model to storage (would upload to GCS in production)
        model_path = str(checkpoint_dir / "best_model.pth")
        
        logger.info(f"Training completed successfully for job {job_id}")
        
        return {
            "status": "completed",
            "message": "Training completed successfully",
            "metrics": final_metrics,
            "model_path": model_path,
            "model_summary": model_summary,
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
    """Get default training configuration with model registry support."""
    return {
        "model_type": "unet",
        "model_config": {
            "input_channels": 3,
            "num_classes": 5,  # Urban segmentation classes
            "input_size": [512, 512],
            "pretrained": True,
            "architecture_params": {
                "encoder_name": "resnet34",
                "encoder_weights": "imagenet",
                "decoder_channels": [256, 128, 64, 32, 16]
            }
        },
        "hyperparameters": {
            "batch_size": 8,
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "epochs": 50,
            "image_size": [512, 512],
            "num_workers": 4,
            "early_stopping_patience": 10,
        }
    }


@celery_app.task
def get_available_models():
    """Get list of available models from registry."""
    try:
        registry_models = list_available_models()
        pretrained_models = model_loader.get_available_models()
        
        return {
            "status": "success",
            "registry_models": registry_models,
            "pretrained_models": pretrained_models["pretrained_models"],
            "total_models": len(registry_models) + len(pretrained_models["pretrained_models"])
        }
    except Exception as e:
        logger.error(f"Failed to get available models: {e}")
        return {
            "status": "error",
            "message": str(e)
        }


@celery_app.task(bind=True)
def validate_user_model(self, model_path: str, model_name: str = None):
    """
    Validate a user-provided model file.
    
    Args:
        model_path: Path to the model file
        model_name: Optional name for the model
    """
    try:
        logger.info(f"Validating user model: {model_path}")
        
        self.update_state(
            state="PROGRESS",
            meta={"message": "Validating model file...", "progress": 20}
        )
        
        # Validate the model
        validation = validate_model_file(model_path)
        
        if validation["valid"]:
            self.update_state(
                state="PROGRESS", 
                meta={"message": "Registering model...", "progress": 60}
            )
            
            # Register the model if validation successful
            if model_name:
                registered_path = register_model_file(
                    model_path,
                    model_name,
                    metadata={
                        "validation_date": str(datetime.now()),
                        "validation_result": validation,
                        "source": "user_upload"
                    }
                )
                
                self.update_state(
                    state="PROGRESS",
                    meta={"message": "Model registered successfully", "progress": 100}
                )
                
                return {
                    "status": "completed",
                    "message": "Model validated and registered successfully",
                    "validation": validation,
                    "registered_path": registered_path,
                    "progress": 100
                }
            else:
                return {
                    "status": "completed",
                    "message": "Model validated successfully",
                    "validation": validation,
                    "progress": 100
                }
        else:
            return {
                "status": "failed",
                "message": f"Model validation failed: {validation['error']}",
                "validation": validation,
                "progress": 100
            }
            
    except Exception as e:
        logger.error(f"Model validation failed: {e}")
        return {
            "status": "failed",
            "message": f"Model validation failed: {str(e)}",
            "progress": 0
        }


if __name__ == "__main__":
    # Start Celery worker
    celery_app.start()