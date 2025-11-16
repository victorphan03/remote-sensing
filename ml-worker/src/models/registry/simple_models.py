"""
Simple model implementations without external dependencies
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any

from .base import BaseModel, ModelConfig, register_model, ModelType


@register_model(
    ModelType.UNET.value,
    ModelConfig(
        model_type=ModelType.UNET.value,
        name="Simple U-Net",
        description="Simple U-Net implementation without external dependencies",
        architecture_params={
            "features": [64, 128, 256, 512]
        }
    )
)
class SimpleUNetModel(BaseModel):
    """Simple U-Net implementation using pure PyTorch"""
    
    def build_model(self) -> nn.Module:
        params = self.config.architecture_params or {}
        features = params.get("features", [64, 128, 256, 512])
        
        model = SimpleUNet(
            in_channels=self.config.input_channels,
            out_channels=self.config.num_classes,
            features=features
        )
        
        self.model = model
        return model
    
    def get_model_info(self) -> Dict[str, Any]:
        return {
            "architecture": "Simple U-Net",
            "features": self.config.architecture_params.get("features", [64, 128, 256, 512]),
            "input_channels": self.config.input_channels,
            "num_classes": self.config.num_classes,
            "input_size": self.config.input_size,
            "pretrained": False,  # No pretrained weights for simple implementation
            "memory_efficient": True,
            "suitable_for": ["remote sensing", "general segmentation", "prototyping"]
        }


@register_model(
    ModelType.CUSTOM_CNN.value,
    ModelConfig(
        model_type=ModelType.CUSTOM_CNN.value,
        name="Simple CNN",
        description="Simple CNN for segmentation without external dependencies",
        architecture_params={
            "layers": [64, 128, 256],
            "dropout": 0.1
        }
    )
)
class SimpleCNNModel(BaseModel):
    """Simple CNN implementation"""
    
    def build_model(self) -> nn.Module:
        params = self.config.architecture_params or {}
        layers = params.get("layers", [64, 128, 256])
        dropout = params.get("dropout", 0.1)
        
        model = SimpleCNN(
            in_channels=self.config.input_channels,
            num_classes=self.config.num_classes,
            layers=layers,
            dropout=dropout
        )
        
        self.model = model
        return model
    
    def get_model_info(self) -> Dict[str, Any]:
        return {
            "architecture": "Simple CNN",
            "layers": self.config.architecture_params.get("layers", [64, 128, 256]),
            "dropout": self.config.architecture_params.get("dropout", 0.1),
            "input_channels": self.config.input_channels,
            "num_classes": self.config.num_classes,
            "input_size": self.config.input_size,
            "pretrained": False,
            "lightweight": True,
            "suitable_for": ["fast inference", "resource-constrained environments", "prototyping"]
        }


class SimpleUNet(nn.Module):
    """Simple U-Net implementation using pure PyTorch"""
    
    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512]):
        super(SimpleUNet, self).__init__()
        
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Encoder (downsampling path)
        for feature in features:
            self.encoder.append(DoubleConv(in_channels, feature))
            in_channels = feature
        
        # Bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        
        # Decoder (upsampling path)
        for feature in reversed(features):
            self.decoder.append(
                nn.ConvTranspose2d(
                    feature * 2, feature, kernel_size=2, stride=2,
                )
            )
            self.decoder.append(DoubleConv(feature * 2, feature))
        
        # Final classification layer
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)
    
    def forward(self, x):
        skip_connections = []
        
        # Encoder
        for encode in self.encoder:
            x = encode(x)
            skip_connections.append(x)
            x = self.pool(x)
        
        # Bottleneck
        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]  # reverse the list
        
        # Decoder
        for idx in range(0, len(self.decoder), 2):
            x = self.decoder[idx](x)  # Upsampling
            skip_connection = skip_connections[idx//2]
            
            # Handle size mismatch
            if x.shape != skip_connection.shape:
                x = F.interpolate(x, size=skip_connection.shape[2:])
            
            concat_skip = torch.cat((skip_connection, x), dim=1)
            x = self.decoder[idx+1](concat_skip)  # Double conv
        
        return self.final_conv(x)


class DoubleConv(nn.Module):
    """Double convolution block: (conv => BN => ReLU) * 2"""
    
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        return self.conv(x)


class SimpleCNN(nn.Module):
    """Simple CNN for segmentation"""
    
    def __init__(self, in_channels=3, num_classes=1, layers=[64, 128, 256], dropout=0.1):
        super(SimpleCNN, self).__init__()
        
        # Encoder
        self.encoder = nn.ModuleList()
        prev_channels = in_channels
        
        for channels in layers:
            self.encoder.append(nn.Sequential(
                nn.Conv2d(prev_channels, channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels, channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2)
            ))
            prev_channels = channels
        
        # Decoder
        self.decoder = nn.ModuleList()
        reversed_layers = list(reversed(layers[:-1]))  
        prev_channels = layers[-1]
        
        for channels in reversed_layers:
            self.decoder.append(nn.Sequential(
                nn.ConvTranspose2d(prev_channels, channels, kernel_size=2, stride=2),
                nn.Conv2d(channels, channels, kernel_size=3, padding=1),  # Fixed: use same channels
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
                nn.Dropout2d(dropout)
            ))
            prev_channels = channels
        
        # Final upsampling to original size
        self.final_up = nn.ConvTranspose2d(layers[0], layers[0], kernel_size=2, stride=2)
        
        # Output layer  
        self.out_conv = nn.Conv2d(layers[0], num_classes, kernel_size=1)  # Fixed: use first layer channels
        
    def forward(self, x):
        original_x = x
        skip_connections = []
        
        # Encoder
        for enc_block in self.encoder:
            x = enc_block(x)
            if len(skip_connections) < len(self.encoder) - 1:  # Don't save the last one
                skip_connections.append(x)
        
        skip_connections.reverse()
        
        # Decoder
        for i, dec_block in enumerate(self.decoder):
            x = dec_block(x)
        
        # Final upsampling
        x = self.final_up(x)
        
        # Ensure same size as input
        if x.shape[2:] != original_x.shape[2:]:
            x = F.interpolate(x, size=original_x.shape[2:], mode='bilinear', align_corners=False)
        
        # Output - no concatenation needed
        out = self.out_conv(x)
        return out