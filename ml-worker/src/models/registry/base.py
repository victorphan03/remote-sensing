from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Tuple
import torch
import torch.nn as nn
from dataclasses import dataclass
from enum import Enum

@dataclass
class ModelConfig:
    """Configuration for model creation"""
    model_type: str
    name: str
    description: str
    input_channels: int = 3
    num_classes: int = 1
    input_size: Tuple[int, int] = (512, 512)
    pretrained: bool = True
    architecture_params: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.architecture_params is None:
            self.architecture_params = {}

class ModelType(Enum):
    """Supported model types"""
    UNET = "unet"
    DEEPLABV3 = "deeplabv3"
    DEEPLABV3_PLUS = "deeplabv3_plus"
    SEGNET = "segnet"
    FCN = "fcn"
    PSPNET = "pspnet"
    ATTENTION_UNET = "attention_unet"
    UNET_PLUS_PLUS = "unet_plus_plus"
    CUSTOM_CNN = "custom_cnn"
    PRETRAINED = "pretrained"

class BaseModel(ABC):
    """Abstract base class for all segmentation models"""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.model = None
    
    @abstractmethod
    def build_model(self) -> nn.Module:
        """Build and return the model architecture"""
        pass
    
    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """Return model information and parameters"""
        pass
    
    def get_parameter_count(self) -> int:
        """Count total parameters in the model"""
        if self.model is None:
            self.model = self.build_model()
        return sum(p.numel() for p in self.model.parameters())
    
    def get_trainable_parameter_count(self) -> int:
        """Count trainable parameters in the model"""
        if self.model is None:
            self.model = self.build_model()
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

class ModelRegistry:
    """Registry to manage different model architectures"""
    
    _models: Dict[str, type] = {}
    _model_configs: Dict[str, ModelConfig] = {}
    
    @classmethod
    def register(cls, model_type: str, model_class: type, default_config: Optional[ModelConfig] = None):
        """Register a new model type"""
        cls._models[model_type] = model_class
        if default_config:
            cls._model_configs[model_type] = default_config
    
    @classmethod
    def get_model_class(cls, model_type: str) -> type:
        """Get model class by type"""
        if model_type not in cls._models:
            raise ValueError(f"Model type '{model_type}' not registered. Available: {list(cls._models.keys())}")
        return cls._models[model_type]
    
    @classmethod
    def create_model(cls, model_type: str, config: Optional[ModelConfig] = None) -> BaseModel:
        """Create model instance"""
        model_class = cls.get_model_class(model_type)
        
        if config is None:
            if model_type in cls._model_configs:
                config = cls._model_configs[model_type]
            else:
                config = ModelConfig(
                    model_type=model_type,
                    name=f"Default {model_type}",
                    description=f"Default configuration for {model_type}"
                )
        
        return model_class(config)
    
    @classmethod
    def list_available_models(cls) -> List[Dict[str, Any]]:
        """List all available model types with their configurations"""
        models = []
        for model_type, model_class in cls._models.items():
            config = cls._model_configs.get(model_type)
            models.append({
                "type": model_type,
                "class": model_class.__name__,
                "description": config.description if config else f"{model_type} segmentation model",
                "default_config": config.__dict__ if config else None
            })
        return models
    
    @classmethod
    def get_model_requirements(cls, model_type: str) -> Dict[str, Any]:
        """Get requirements for a specific model type"""
        model_class = cls.get_model_class(model_type)
        
        # Create a dummy config to get requirements
        dummy_config = ModelConfig(
            model_type=model_type,
            name="dummy",
            description="dummy"
        )
        
        model_instance = model_class(dummy_config)
        return model_instance.get_model_info()

def register_model(model_type: str, default_config: Optional[ModelConfig] = None):
    """Decorator to register a model class"""
    def decorator(model_class):
        ModelRegistry.register(model_type, model_class, default_config)
        return model_class
    return decorator

# Global registry instance
_global_registry = None

def get_model_registry() -> ModelRegistry:
    """Get the global model registry instance"""
    global _global_registry
    if _global_registry is None:
        _global_registry = ModelRegistry()
    return _global_registry