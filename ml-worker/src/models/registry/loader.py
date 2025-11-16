"""
Model loader and utilities for handling user-provided models
"""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
import logging
import json

from .registry import ModelConfig, ModelType, create_model, PretrainedModel

logger = logging.getLogger(__name__)

class ModelLoader:
    """Utility class for loading and managing models"""
    
    def __init__(self, pretrained_models_dir: str = "/app/models/pretrained"):
        self.pretrained_dir = Path(pretrained_models_dir)
        self.pretrained_dir.mkdir(parents=True, exist_ok=True)
        self._available_models = {}
        self._scan_pretrained_models()
    
    def _scan_pretrained_models(self):
        """Scan the pretrained models directory"""
        if not self.pretrained_dir.exists():
            return
        
        for model_file in self.pretrained_dir.glob("*.pth"):
            try:
                model_info = self._analyze_model_file(model_file)
                self._available_models[model_file.stem] = {
                    "path": str(model_file),
                    "info": model_info,
                    "type": "pretrained"
                }
                logger.info(f"Found pretrained model: {model_file.stem}")
            except Exception as e:
                logger.warning(f"Failed to analyze model {model_file}: {e}")
    
    def _analyze_model_file(self, model_path: Path) -> Dict[str, Any]:
        """Analyze a model file to extract information"""
        try:
            checkpoint = torch.load(model_path, map_location='cpu')
            
            info = {
                "file_size_mb": model_path.stat().st_size / (1024 * 1024),
                "format": "unknown"
            }
            
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                    info.update({
                        "format": "checkpoint_with_metadata",
                        "epoch": checkpoint.get('epoch', 'unknown'),
                        "loss": checkpoint.get('loss', 'unknown'),
                        "model_config": checkpoint.get('model_config', {}),
                        "has_optimizer": 'optimizer_state_dict' in checkpoint
                    })
                elif 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                    info["format"] = "state_dict"
                else:
                    state_dict = checkpoint
                    info["format"] = "raw_state_dict"
            else:
                # Try to get state dict from model object
                if hasattr(checkpoint, 'state_dict'):
                    state_dict = checkpoint.state_dict()
                    info["format"] = "model_object"
                else:
                    raise ValueError("Unknown checkpoint format")
            
            # Analyze state dict
            model_analysis = self._analyze_state_dict(state_dict)
            info.update(model_analysis)
            
            return info
            
        except Exception as e:
            logger.error(f"Error analyzing model {model_path}: {e}")
            return {"error": str(e)}
    
    def _analyze_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Analyze state dict to infer model properties"""
        analysis = {
            "total_parameters": sum(p.numel() for p in state_dict.values()),
            "num_layers": len(state_dict),
            "layer_types": [],
            "input_channels": None,
            "output_channels": None,
            "architecture_hints": []
        }
        
        conv_layers = []
        linear_layers = []
        bn_layers = []
        
        for name, tensor in state_dict.items():
            if 'weight' in name:
                if len(tensor.shape) == 4:  # Conv2d
                    conv_layers.append((name, tensor.shape))
                    if analysis["input_channels"] is None:
                        analysis["input_channels"] = tensor.shape[1]
                elif len(tensor.shape) == 2:  # Linear
                    linear_layers.append((name, tensor.shape))
            elif 'running_mean' in name or 'running_var' in name:
                bn_layers.append(name)
        
        analysis["layer_types"] = {
            "conv_layers": len(conv_layers),
            "linear_layers": len(linear_layers), 
            "batch_norm_layers": len(bn_layers) // 2  # mean and var counted separately
        }
        
        # Detect architecture patterns
        layer_names = list(state_dict.keys())
        
        if any('encoder' in name and 'decoder' in name for name in layer_names):
            analysis["architecture_hints"].append("encoder_decoder")
        
        if any('unet' in name.lower() for name in layer_names):
            analysis["architecture_hints"].append("unet")
        
        if any('deeplab' in name.lower() for name in layer_names):
            analysis["architecture_hints"].append("deeplab")
        
        if any('attention' in name.lower() for name in layer_names):
            analysis["architecture_hints"].append("attention")
        
        # Try to infer output channels from last layer
        if conv_layers:
            last_conv = max(conv_layers, key=lambda x: x[0])
            analysis["output_channels"] = last_conv[1][0]
        
        return analysis
    
    def load_user_model(self, model_path: str, input_channels: int = 3, 
                       num_classes: int = 1, input_size: Tuple[int, int] = (256, 256)) -> PretrainedModel:
        """Load a user-provided model"""
        config = ModelConfig(
            model_type=ModelType.PRETRAINED.value,
            name=f"User Model ({Path(model_path).stem})",
            description="User-provided pretrained model",
            input_channels=input_channels,
            num_classes=num_classes,
            input_size=input_size,
            pretrained=True
        )
        
        model = PretrainedModel(config, model_path=model_path)
        return model
    
    def create_model_from_config(self, model_type: str, **kwargs) -> nn.Module:
        """Create a model from registry with configuration"""
        
        # Default configuration
        default_config = ModelConfig(
            model_type=model_type,
            input_channels=kwargs.get('input_channels', 3),
            num_classes=kwargs.get('num_classes', 1),
            input_size=kwargs.get('input_size', (256, 256)),
            pretrained=kwargs.get('pretrained', True)
        )
        
        # Handle pretrained models specially
        if model_type == ModelType.PRETRAINED.value:
            model_path = kwargs.get('model_path')
            if not model_path:
                raise ValueError("model_path is required for pretrained models")
            return self.load_user_model(model_path, **kwargs)
        
        # Create standard model
        model = create_model(model_type, default_config, **kwargs)
        return model
    
    def get_available_models(self) -> Dict[str, Any]:
        """Get information about all available models"""
        from .registry import list_available_models
        
        registry_models = list_available_models()
        
        return {
            "registry_models": registry_models,
            "pretrained_models": self._available_models,
            "total_models": len(registry_models) + len(self._available_models)
        }
    
    def register_user_model(self, model_path: str, model_name: str = None, 
                           metadata: Dict[str, Any] = None) -> str:
        """Register a user model in the pretrained directory"""
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Generate name if not provided
        if not model_name:
            model_name = model_path.stem
        
        # Copy to pretrained directory
        target_path = self.pretrained_dir / f"{model_name}.pth"
        
        if target_path.exists():
            raise ValueError(f"Model {model_name} already exists")
        
        # Copy the model file
        import shutil
        shutil.copy2(model_path, target_path)
        
        # Create metadata file
        if metadata:
            metadata_path = self.pretrained_dir / f"{model_name}_metadata.json"
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
        
        # Re-scan models
        self._scan_pretrained_models()
        
        logger.info(f"Registered model: {model_name} at {target_path}")
        return str(target_path)
    
    def remove_user_model(self, model_name: str) -> bool:
        """Remove a user model from the registry"""
        model_path = self.pretrained_dir / f"{model_name}.pth"
        metadata_path = self.pretrained_dir / f"{model_name}_metadata.json"
        
        removed = False
        if model_path.exists():
            model_path.unlink()
            removed = True
        
        if metadata_path.exists():
            metadata_path.unlink()
        
        if removed:
            # Remove from available models
            self._available_models.pop(model_name, None)
            logger.info(f"Removed model: {model_name}")
        
        return removed
    
    def validate_model(self, model_path: str, test_input_shape: Tuple[int, ...] = None) -> Dict[str, Any]:
        """Validate a model by performing test inference"""
        if not test_input_shape:
            test_input_shape = (1, 3, 256, 256)  # Default test shape
        
        try:
            # Load model
            model = self.load_user_model(model_path)
            model.build_model()
            model.model.eval()
            
            # Test forward pass
            test_input = torch.randn(test_input_shape)
            
            with torch.no_grad():
                output = model.model(test_input)
            
            validation_result = {
                "valid": True,
                "input_shape": test_input_shape,
                "output_shape": list(output.shape),
                "model_info": model.get_model_info(),
                "memory_usage_mb": torch.cuda.memory_allocated() / 1024 / 1024 if torch.cuda.is_available() else 0
            }
            
            logger.info(f"Model validation successful: {model_path}")
            return validation_result
            
        except Exception as e:
            logger.error(f"Model validation failed: {e}")
            return {
                "valid": False,
                "error": str(e),
                "input_shape": test_input_shape
            }

# Global model loader instance
model_loader = ModelLoader()

# Convenience functions
def load_model(model_type: str, **kwargs):
    """Load a model using the global model loader"""
    return model_loader.create_model_from_config(model_type, **kwargs)

def register_model_file(model_path: str, model_name: str = None, metadata: Dict[str, Any] = None):
    """Register a model file"""
    return model_loader.register_user_model(model_path, model_name, metadata)

def validate_model_file(model_path: str, input_shape: Tuple[int, ...] = None):
    """Validate a model file"""
    return model_loader.validate_model(model_path, input_shape)

def get_all_models():
    """Get all available models"""
    return model_loader.get_available_models()