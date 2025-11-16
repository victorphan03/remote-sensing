import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import jaccard_score, f1_score
from typing import Dict, Any, Optional, Callable, Union
import os
import logging
from datetime import datetime
import json

# Import model registry
from models.registry import (
    ModelConfig, ModelType, BaseModel, create_model, 
    list_available_models, get_model_registry
)
from models.registry.loader import model_loader


class SegmentationTrainer:
    """Trainer class for segmentation models with flexible model selection."""
    
    def __init__(
        self,
        model: Union[nn.Module, BaseModel, str],
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        checkpoint_dir: str = "checkpoints",
        log_dir: str = "logs",
        model_config: Optional[Dict[str, Any]] = None,
    ):
        # Handle different model input types
        if isinstance(model, str):
            # Model type string - create from registry
            self.model_wrapper = self._create_model_from_type(model, model_config or {})
            self.model = self.model_wrapper.model.to(device)
        elif isinstance(model, BaseModel):
            # BaseModel instance
            self.model_wrapper = model
            if not hasattr(model, 'model') or model.model is None:
                model.build_model()
            self.model = model.model.to(device)
        else:
            # Direct PyTorch model
            self.model = model.to(device)
            self.model_wrapper = None
        
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.log_dir = log_dir
        
        # Create directories
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        
        # Setup logging
        self.logger = self._setup_logger()
        
        # Log model information
        self._log_model_info()
        
        # Training state
        self.current_epoch = 0
        self.best_val_score = 0.0
        self.training_history = {
            "train_loss": [],
            "val_loss": [],
            "val_iou": [],
            "val_f1": [],
            "learning_rates": []
        }
    
    def _create_model_from_type(self, model_type: str, config: Dict[str, Any]) -> BaseModel:
        """Create model from type string using registry"""
        model_config = ModelConfig(
            model_type=model_type,
            input_channels=config.get('input_channels', 3),
            num_classes=config.get('num_classes', 1),
            input_size=config.get('input_size', (256, 256)),
            pretrained=config.get('pretrained', True),
            architecture_params=config.get('architecture_params', {})
        )
        
        # Handle pretrained models specially
        if model_type == ModelType.PRETRAINED.value:
            model_path = config.get('model_path')
            if not model_path:
                raise ValueError("model_path is required for pretrained models")
            return model_loader.load_user_model(
                model_path,
                input_channels=model_config.input_channels,
                num_classes=model_config.num_classes,
                input_size=model_config.input_size
            )
        
        return create_model(model_type, model_config)
    
    def _log_model_info(self):
        """Log information about the model being trained"""
        if self.model_wrapper:
            model_info = self.model_wrapper.get_model_info()
            self.logger.info("Model Information:")
            for key, value in model_info.items():
                self.logger.info(f"  {key}: {value}")
        else:
            total_params = sum(p.numel() for p in self.model.parameters())
            self.logger.info(f"Model: {type(self.model).__name__}")
            self.logger.info(f"Total parameters: {total_params:,}")
        
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.logger.info(f"Trainable parameters: {trainable_params:,}")
    
    def get_model_summary(self) -> Dict[str, Any]:
        """Get comprehensive model summary"""
        summary = {
            "model_class": type(self.model).__name__,
            "total_parameters": sum(p.numel() for p in self.model.parameters()),
            "trainable_parameters": sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            "device": str(self.device),
            "current_epoch": self.current_epoch,
            "best_val_score": self.best_val_score
        }
        
        if self.model_wrapper:
            summary["model_info"] = self.model_wrapper.get_model_info()
            summary["model_type"] = self.model_wrapper.config.model_type
        
        return summary
    
    def _setup_logger(self) -> logging.Logger:
        """Setup training logger."""
        logger = logging.getLogger("trainer")
        logger.setLevel(logging.INFO)
        
        # File handler
        log_file = os.path.join(self.log_dir, f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        return logger
    
    def train_epoch(self) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)
        
        for batch_idx, (images, masks) in enumerate(self.train_loader):
            images = images.to(self.device)
            masks = masks.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            
            # Calculate loss
            loss = self.criterion(outputs, masks)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
            # Log progress
            if batch_idx % 10 == 0:
                self.logger.info(
                    f"Epoch {self.current_epoch}, Batch {batch_idx}/{num_batches}, "
                    f"Loss: {loss.item():.4f}"
                )
        
        return total_loss / num_batches
    
    def validate(self) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for images, masks in self.val_loader:
                images = images.to(self.device)
                masks = masks.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                
                # Calculate loss
                loss = self.criterion(outputs, masks)
                total_loss += loss.item()
                
                # Get predictions
                predictions = torch.sigmoid(outputs) > 0.5
                
                # Collect for metrics calculation
                all_predictions.extend(predictions.cpu().numpy().flatten())
                all_targets.extend(masks.cpu().numpy().flatten())
        
        # Calculate metrics
        all_predictions = np.array(all_predictions, dtype=bool)
        all_targets = np.array(all_targets, dtype=bool)
        
        iou = jaccard_score(all_targets, all_predictions, zero_division=0)
        f1 = f1_score(all_targets, all_predictions, zero_division=0)
        avg_loss = total_loss / len(self.val_loader)
        
        return {
            "val_loss": avg_loss,
            "val_iou": iou,
            "val_f1": f1
        }
    
    def train(
        self,
        epochs: int,
        save_best: bool = True,
        save_last: bool = True,
        early_stopping_patience: Optional[int] = None,
        progress_callback: Optional[Callable[[int, float], None]] = None
    ):
        """Train the model for specified number of epochs."""
        self.logger.info(f"Starting training for {epochs} epochs")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Model: {type(self.model).__name__}")
        
        best_val_score = self.best_val_score
        patience_counter = 0
        
        for epoch in range(epochs):
            self.current_epoch = epoch + 1
            
            # Train one epoch
            train_loss = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Update scheduler
            if self.scheduler:
                self.scheduler.step()
                current_lr = self.scheduler.get_last_lr()[0]
            else:
                current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.training_history["train_loss"].append(train_loss)
            self.training_history["val_loss"].append(val_metrics["val_loss"])
            self.training_history["val_iou"].append(val_metrics["val_iou"])
            self.training_history["val_f1"].append(val_metrics["val_f1"])
            self.training_history["learning_rates"].append(current_lr)
            
            # Log epoch results
            self.logger.info(
                f"Epoch {self.current_epoch}/{epochs} - "
                f"Train Loss: {train_loss:.4f}, "
                f"Val Loss: {val_metrics['val_loss']:.4f}, "
                f"Val IoU: {val_metrics['val_iou']:.4f}, "
                f"Val F1: {val_metrics['val_f1']:.4f}, "
                f"LR: {current_lr:.6f}"
            )
            
            # Save best model
            current_val_score = val_metrics["val_iou"]  # Use IoU as main metric
            if save_best and current_val_score > best_val_score:
                best_val_score = current_val_score
                self.best_val_score = best_val_score
                self.save_checkpoint("best_model.pth")
                self.logger.info(f"New best model saved with IoU: {best_val_score:.4f}")
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Save last model
            if save_last:
                self.save_checkpoint("last_model.pth")
            
            # Progress callback
            if progress_callback:
                progress = (epoch + 1) / epochs * 100
                progress_callback(int(progress), current_val_score)
            
            # Early stopping
            if early_stopping_patience and patience_counter >= early_stopping_patience:
                self.logger.info(
                    f"Early stopping triggered after {early_stopping_patience} epochs "
                    f"without improvement"
                )
                break
        
        # Save training history
        self.save_training_history()
        self.logger.info("Training completed!")
    
    def save_checkpoint(self, filename: str):
        """Save model checkpoint with model registry support."""
        checkpoint_path = os.path.join(self.checkpoint_dir, filename)
        
        checkpoint = {
            "epoch": self.current_epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_score": self.best_val_score,
            "training_history": self.training_history,
            "model_summary": self.get_model_summary(),
        }
        
        # Add model wrapper information
        if self.model_wrapper:
            checkpoint["model_config"] = {
                "model_type": self.model_wrapper.config.model_type,
                "input_channels": self.model_wrapper.config.input_channels,
                "num_classes": self.model_wrapper.config.num_classes,
                "input_size": self.model_wrapper.config.input_size,
                "architecture_params": self.model_wrapper.config.architecture_params,
                "pretrained": self.model_wrapper.config.pretrained
            }
            checkpoint["model_info"] = self.model_wrapper.get_model_info()
        
        if self.scheduler:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()
        
        torch.save(checkpoint, checkpoint_path)
        self.logger.info(f"Checkpoint saved: {checkpoint_path}")
        
        # Use model wrapper's save method if available
        if self.model_wrapper and hasattr(self.model_wrapper, 'save_checkpoint'):
            wrapper_path = checkpoint_path.replace('.pth', '_wrapper.pth')
            try:
                metrics = {
                    'val_iou': self.training_history["val_iou"][-1] if self.training_history["val_iou"] else 0,
                    'val_f1': self.training_history["val_f1"][-1] if self.training_history["val_f1"] else 0
                }
                self.model_wrapper.save_checkpoint(
                    wrapper_path, 
                    self.current_epoch,
                    self.optimizer,
                    self.training_history["val_loss"][-1] if self.training_history["val_loss"] else 0,
                    metrics
                )
                self.logger.info(f"Model wrapper checkpoint saved: {wrapper_path}")
            except Exception as e:
                self.logger.warning(f"Failed to save model wrapper checkpoint: {e}")
    
    def load_checkpoint(self, checkpoint_path: str, load_optimizer: bool = True):
        """Load model checkpoint with model registry support."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        
        if load_optimizer:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        self.current_epoch = checkpoint["epoch"]
        self.best_val_score = checkpoint["best_val_score"]
        self.training_history = checkpoint["training_history"]
        
        if self.scheduler and "scheduler_state_dict" in checkpoint and load_optimizer:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        # Log model information from checkpoint
        if "model_info" in checkpoint:
            self.logger.info("Loaded model information:")
            for key, value in checkpoint["model_info"].items():
                self.logger.info(f"  {key}: {value}")
        
        self.logger.info(f"Checkpoint loaded: {checkpoint_path}")
        
        return checkpoint
    
    def save_training_history(self):
        """Save training history to JSON file."""
        history_path = os.path.join(self.log_dir, "training_history.json")
        
        with open(history_path, 'w') as f:
            json.dump(self.training_history, f, indent=2)
        
        self.logger.info(f"Training history saved: {history_path}")


def create_trainer(
    model: Union[nn.Module, BaseModel, str],
    train_loader: DataLoader,
    val_loader: DataLoader,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    model_config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> SegmentationTrainer:
    """Factory function to create trainer with flexible model support."""
    
    # Handle model creation if string provided
    if isinstance(model, str):
        # Will be handled in SegmentationTrainer.__init__
        pass
    elif isinstance(model, BaseModel):
        if not hasattr(model, 'model') or model.model is None:
            model.build_model()
        optimizer_model = model.model
    else:
        optimizer_model = model
    
    # Loss function (Binary Cross Entropy with Logits + Dice Loss)
    criterion = CombinedLoss()
    
    # Create optimizer - handle case where model is string
    if isinstance(model, str):
        # Optimizer will be created after model is built in trainer
        optimizer = None
    else:
        optimizer = optim.AdamW(
            optimizer_model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
    
    # Learning rate scheduler
    scheduler = None
    if optimizer is not None:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=0.5,
            patience=5,
            verbose=True
        )
    
    trainer = SegmentationTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        model_config=model_config,
        **kwargs
    )
    
    # Create optimizer and scheduler if model was string
    if isinstance(model, str):
        trainer.optimizer = optim.AdamW(
            trainer.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        trainer.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            trainer.optimizer,
            mode='max',
            factor=0.5,
            patience=5,
            verbose=True
        )
    
    return trainer


def create_model_trainer(
    model_type: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    model_config: Dict[str, Any],
    training_config: Dict[str, Any] = None,
    **kwargs
) -> SegmentationTrainer:
    """Factory function to create trainer with model type and configuration."""
    
    if training_config is None:
        training_config = {}
    
    return create_trainer(
        model=model_type,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=training_config.get('learning_rate', 1e-3),
        weight_decay=training_config.get('weight_decay', 1e-4),
        model_config=model_config,
        **kwargs
    )


class DiceLoss(nn.Module):
    """Dice Loss for segmentation."""
    
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        predictions = torch.sigmoid(predictions)
        
        # Flatten tensors
        predictions = predictions.view(-1)
        targets = targets.view(-1)
        
        # Calculate intersection and union
        intersection = (predictions * targets).sum()
        dice = (2. * intersection + self.smooth) / (predictions.sum() + targets.sum() + self.smooth)
        
        return 1 - dice


class CombinedLoss(nn.Module):
    """Combined BCE and Dice Loss."""
    
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(predictions, targets)
        dice_loss = self.dice(predictions, targets)
        
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss