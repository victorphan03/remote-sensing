import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Any, Optional

from .base import BaseModel, ModelConfig, register_model, ModelType

@register_model(
    ModelType.PRETRAINED.value,
    ModelConfig(
        model_type=ModelType.PRETRAINED.value,
        name="Pretrained Model",
        description="Load custom pretrained PyTorch model from file",
        architecture_params={}
    )
)
class PretrainedModel(BaseModel):
    """Load custom pretrained PyTorch models from .pth files"""
    
    def __init__(self, config: ModelConfig, model_path: Optional[str] = None):
        super().__init__(config)
        self.model_path = model_path
        self._model_state_dict = None
        self._original_model_info = None
    
    def build_model(self) -> nn.Module:
        """Load and return the pretrained model"""
        if not self.model_path:
            raise ValueError("model_path is required for PretrainedModel")
        
        model_path = Path(self.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Load the checkpoint
        checkpoint = torch.load(model_path, map_location='cpu')
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                self._model_state_dict = checkpoint['model_state_dict']
                self._original_model_info = {
                    'epoch': checkpoint.get('epoch', 'unknown'),
                    'optimizer_state': 'optimizer_state_dict' in checkpoint,
                    'loss': checkpoint.get('loss', 'unknown'),
                    'accuracy': checkpoint.get('accuracy', 'unknown'),
                    'model_config': checkpoint.get('model_config', {}),
                    'training_config': checkpoint.get('training_config', {})
                }
            elif 'state_dict' in checkpoint:
                self._model_state_dict = checkpoint['state_dict']
                self._original_model_info = {
                    'epoch': checkpoint.get('epoch', 'unknown'),
                    'model_config': checkpoint.get('model_config', {})
                }
            else:
                # Assume the checkpoint itself is the state dict
                self._model_state_dict = checkpoint
                self._original_model_info = {'format': 'state_dict_only'}
        else:
            # Direct model object
            if hasattr(checkpoint, 'state_dict'):
                self._model_state_dict = checkpoint.state_dict()
                self._original_model_info = {'format': 'model_object'}
            else:
                raise ValueError(f"Unsupported checkpoint format: {type(checkpoint)}")
        
        # Try to infer model architecture from state dict
        model = self._infer_and_create_model(self._model_state_dict)
        
        # Load the weights
        model.load_state_dict(self._model_state_dict, strict=False)
        
        self.model = model
        return model
    
    def _infer_and_create_model(self, state_dict: Dict[str, torch.Tensor]) -> nn.Module:
        """Infer model architecture from state dict and create model"""
        
        # Analyze state dict to infer architecture
        layer_info = self._analyze_state_dict(state_dict)
        
        # Check if it looks like a segmentation model
        if self._is_segmentation_model(layer_info):
            return self._create_segmentation_model(layer_info)
        else:
            # Create a generic model wrapper
            return self._create_generic_model(state_dict)
    
    def _analyze_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Analyze state dict to extract model information"""
        layer_info = {
            'layer_names': list(state_dict.keys()),
            'total_params': sum(p.numel() for p in state_dict.values()),
            'input_channels': None,
            'output_channels': None,
            'has_conv': any('conv' in name.lower() for name in state_dict.keys()),
            'has_bn': any('bn' in name.lower() or 'norm' in name.lower() for name in state_dict.keys()),
            'has_linear': any('fc' in name.lower() or 'linear' in name.lower() for name in state_dict.keys()),
            'model_type': 'unknown'
        }
        
        # Try to infer input/output dimensions
        for name, tensor in state_dict.items():
            if name.endswith('weight') and len(tensor.shape) == 4:  # Conv layer
                if layer_info['input_channels'] is None:
                    layer_info['input_channels'] = tensor.shape[1]
                if 'final' in name.lower() or 'out' in name.lower() or name.split('.')[-2] == 'weight':
                    layer_info['output_channels'] = tensor.shape[0]
        
        return layer_info
    
    def _is_segmentation_model(self, layer_info: Dict[str, Any]) -> bool:
        """Check if the model appears to be a segmentation model"""
        segmentation_indicators = [
            layer_info['has_conv'],
            any('upsample' in name.lower() or 'transpose' in name.lower() or 'deconv' in name.lower() 
                for name in layer_info['layer_names']),
            any('encoder' in name.lower() or 'decoder' in name.lower() 
                for name in layer_info['layer_names'])
        ]
        return any(segmentation_indicators)
    
    def _create_segmentation_model(self, layer_info: Dict[str, Any]) -> nn.Module:
        """Create a segmentation model wrapper"""
        return SegmentationModelWrapper(
            input_channels=layer_info.get('input_channels', self.config.input_channels),
            output_channels=layer_info.get('output_channels', self.config.num_classes)
        )
    
    def _create_generic_model(self, state_dict: Dict[str, torch.Tensor]) -> nn.Module:
        """Create a generic model wrapper that can load any state dict"""
        return GenericModelWrapper(state_dict)
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model"""
        base_info = {
            "architecture": "Pretrained Model",
            "model_path": str(self.model_path) if self.model_path else "unknown",
            "pretrained": True,
            "input_channels": self.config.input_channels,
            "num_classes": self.config.num_classes,
            "custom_model": True
        }
        
        if self._original_model_info:
            base_info.update({
                "original_info": self._original_model_info,
                "total_parameters": sum(p.numel() for p in self.model.parameters()) if hasattr(self, 'model') else 0
            })
        
        return base_info
    
    def save_checkpoint(self, path: str, epoch: int, optimizer: Optional[torch.optim.Optimizer] = None, 
                       loss: float = None, metrics: Dict[str, float] = None):
        """Save model checkpoint with metadata"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'model_config': {
                'input_channels': self.config.input_channels,
                'num_classes': self.config.num_classes,
                'input_size': self.config.input_size,
                'model_type': self.config.model_type
            },
            'original_model_path': str(self.model_path) if self.model_path else None,
            'timestamp': torch.tensor(torch.datetime.now().timestamp())
        }
        
        if optimizer:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        
        if loss is not None:
            checkpoint['loss'] = loss
        
        if metrics:
            checkpoint.update(metrics)
        
        torch.save(checkpoint, path)


class GenericModelWrapper(nn.Module):
    """Generic wrapper for any PyTorch model state dict"""
    
    def __init__(self, reference_state_dict: Dict[str, torch.Tensor]):
        super().__init__()
        
        # Create parameters based on reference state dict
        for name, tensor in reference_state_dict.items():
            # Create parameter or buffer
            if 'weight' in name or 'bias' in name:
                setattr(self, name.replace('.', '_'), nn.Parameter(tensor.clone()))
            else:
                self.register_buffer(name.replace('.', '_'), tensor.clone())
        
        # Store original layer structure
        self.layer_structure = self._analyze_structure(reference_state_dict)
    
    def _analyze_structure(self, state_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Analyze the structure of the state dict"""
        structure = {
            'layers': [],
            'has_sequential': False,
            'estimated_depth': 0
        }
        
        # Group layers by prefix
        layer_groups = {}
        for name in state_dict.keys():
            parts = name.split('.')
            if len(parts) > 1:
                layer_name = '.'.join(parts[:-1])
                if layer_name not in layer_groups:
                    layer_groups[layer_name] = []
                layer_groups[layer_name].append(parts[-1])
        
        structure['layers'] = list(layer_groups.keys())
        structure['estimated_depth'] = len(layer_groups)
        
        return structure
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass - this is a placeholder implementation"""
        # This is a generic wrapper, so we'll implement a simple forward pass
        # For production use, you'd want to reconstruct the actual model architecture
        
        # Find the first conv layer and last layer
        conv_layers = []
        linear_layers = []
        
        for name, param in self.named_parameters():
            if len(param.shape) == 4:  # Conv layer
                conv_layers.append((name, param))
            elif len(param.shape) == 2:  # Linear layer
                linear_layers.append((name, param))
        
        # Simple forward implementation
        # This is a placeholder - in practice you'd reconstruct the actual architecture
        if conv_layers:
            # Apply first conv layer as example
            first_conv_name, first_conv_weight = conv_layers[0]
            x = nn.functional.conv2d(x, first_conv_weight, padding=1)
        
        # For segmentation, we need to return something of appropriate size
        if x.dim() == 4:  # 4D tensor (batch, channels, height, width)
            # Simple 1x1 conv to get desired output channels
            if linear_layers:
                last_linear_name, last_linear_weight = linear_layers[-1]
                if last_linear_weight.shape[0] <= 10:  # Likely number of classes
                    out_channels = last_linear_weight.shape[0]
                    final_conv = nn.Conv2d(x.shape[1], out_channels, 1)
                    x = final_conv(x)
        
        return x


class SegmentationModelWrapper(nn.Module):
    """Wrapper for segmentation models"""
    
    def __init__(self, input_channels: int = 3, output_channels: int = 1):
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels
        
        # Create a simple segmentation architecture as fallback
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, output_channels, 1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        output = self.decoder(features)
        return output