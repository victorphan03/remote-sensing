"""
Model Registry Package
Provides flexible model architecture management for remote sensing segmentation
"""

from .base import (
    ModelConfig, 
    ModelType, 
    BaseModel, 
    ModelRegistry, 
    register_model,
    get_model_registry
)

from .simple_models import (
    SimpleUNetModel,
    SimpleCNNModel
)

from .simple_pretrained import SimplePretrainedModel

# Initialize registry with all models
registry = get_model_registry()

# Convenience functions
def create_model(model_type: str, config: ModelConfig, **kwargs):
    """Create a model instance"""
    return registry.create_model(model_type, config, **kwargs)

def list_available_models():
    """List all available model types"""
    return registry.list_available_models()

def get_model_info(model_type: str):
    """Get information about a specific model type"""
    return registry.get_model_info(model_type)

# Export main components
__all__ = [
    'ModelConfig',
    'ModelType', 
    'BaseModel',
    'ModelRegistry',
    'register_model',
    'get_model_registry',
    'SimpleUNetModel',
    'SimpleCNNModel',
    'SimplePretrainedModel',
    'registry',
    'create_model',
    'list_available_models',
    'get_model_info'
]