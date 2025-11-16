import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from typing import Dict, Any

from .base import BaseModel, ModelConfig, register_model, ModelType

@register_model(
    ModelType.UNET.value,
    ModelConfig(
        model_type=ModelType.UNET.value,
        name="U-Net",
        description="U-Net architecture for semantic segmentation",
        architecture_params={
            "encoder_name": "resnet34",
            "encoder_weights": "imagenet",
            "decoder_channels": [256, 128, 64, 32, 16]
        }
    )
)
class UNetModel(BaseModel):
    """U-Net implementation using segmentation_models_pytorch"""
    
    def build_model(self) -> nn.Module:
        params = self.config.architecture_params or {}
        
        model = smp.Unet(
            encoder_name=params.get("encoder_name", "resnet34"),
            encoder_weights=params.get("encoder_weights", "imagenet") if self.config.pretrained else None,
            in_channels=self.config.input_channels,
            classes=self.config.num_classes,
            decoder_channels=params.get("decoder_channels", [256, 128, 64, 32, 16])
        )
        
        self.model = model
        return model
    
    def get_model_info(self) -> Dict[str, Any]:
        return {
            "architecture": "U-Net",
            "encoder": self.config.architecture_params.get("encoder_name", "resnet34"),
            "pretrained": self.config.pretrained,
            "input_size": self.config.input_size,
            "input_channels": self.config.input_channels,
            "num_classes": self.config.num_classes,
            "memory_efficient": True,
            "suitable_for": ["medical imaging", "remote sensing", "general segmentation"]
        }

@register_model(
    ModelType.DEEPLABV3_PLUS.value,
    ModelConfig(
        model_type=ModelType.DEEPLABV3_PLUS.value,
        name="DeepLab V3+",
        description="DeepLab V3+ with Atrous Spatial Pyramid Pooling",
        architecture_params={
            "encoder_name": "resnet50",
            "encoder_weights": "imagenet",
            "encoder_output_stride": 16
        }
    )
)
class DeepLabV3PlusModel(BaseModel):
    """DeepLab V3+ implementation"""
    
    def build_model(self) -> nn.Module:
        params = self.config.architecture_params or {}
        
        model = smp.DeepLabV3Plus(
            encoder_name=params.get("encoder_name", "resnet50"),
            encoder_weights=params.get("encoder_weights", "imagenet") if self.config.pretrained else None,
            in_channels=self.config.input_channels,
            classes=self.config.num_classes,
            encoder_output_stride=params.get("encoder_output_stride", 16)
        )
        
        self.model = model
        return model
    
    def get_model_info(self) -> Dict[str, Any]:
        return {
            "architecture": "DeepLab V3+",
            "encoder": self.config.architecture_params.get("encoder_name", "resnet50"),
            "pretrained": self.config.pretrained,
            "input_size": self.config.input_size,
            "input_channels": self.config.input_channels,
            "num_classes": self.config.num_classes,
            "atrous_rates": [12, 24, 36],
            "suitable_for": ["remote sensing", "autonomous driving", "general segmentation"]
        }

@register_model(
    ModelType.ATTENTION_UNET.value,
    ModelConfig(
        model_type=ModelType.ATTENTION_UNET.value,
        name="Attention U-Net",
        description="U-Net with attention mechanism for better feature focus",
        architecture_params={
            "base_channels": 64,
            "attention_type": "grid"
        }
    )
)
class AttentionUNetModel(BaseModel):
    """Attention U-Net implementation"""
    
    def build_model(self) -> nn.Module:
        params = self.config.architecture_params or {}
        base_channels = params.get("base_channels", 64)
        
        model = AttentionUNet(
            in_channels=self.config.input_channels,
            n_classes=self.config.num_classes,
            base_channels=base_channels
        )
        
        self.model = model
        return model
    
    def get_model_info(self) -> Dict[str, Any]:
        return {
            "architecture": "Attention U-Net",
            "base_channels": self.config.architecture_params.get("base_channels", 64),
            "pretrained": False,  # Custom implementation, no pretrained weights
            "input_size": self.config.input_size,
            "input_channels": self.config.input_channels,
            "num_classes": self.config.num_classes,
            "attention_mechanism": True,
            "suitable_for": ["medical imaging", "fine-detail segmentation"]
        }

@register_model(
    ModelType.CUSTOM_CNN.value,
    ModelConfig(
        model_type=ModelType.CUSTOM_CNN.value,
        name="Custom CNN",
        description="Custom CNN architecture for specific use cases",
        architecture_params={
            "layers": [64, 128, 256, 512],
            "dropout": 0.1
        }
    )
)
class CustomCNNModel(BaseModel):
    """Custom CNN implementation"""
    
    def build_model(self) -> nn.Module:
        params = self.config.architecture_params or {}
        layers = params.get("layers", [64, 128, 256, 512])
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
            "architecture": "Custom CNN",
            "layers": self.config.architecture_params.get("layers", [64, 128, 256, 512]),
            "dropout": self.config.architecture_params.get("dropout", 0.1),
            "pretrained": False,
            "input_size": self.config.input_size,
            "input_channels": self.config.input_channels,
            "num_classes": self.config.num_classes,
            "lightweight": True,
            "suitable_for": ["fast inference", "resource-constrained environments"]
        }

# Custom Architecture Implementations

class AttentionBlock(nn.Module):
    """Attention block for Attention U-Net"""
    
    def __init__(self, F_g, F_l, F_int):
        super(AttentionBlock, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

class AttentionUNet(nn.Module):
    """Attention U-Net implementation"""
    
    def __init__(self, in_channels=3, n_classes=1, base_channels=64):
        super(AttentionUNet, self).__init__()
        
        # Encoder
        self.enc1 = self._conv_block(in_channels, base_channels)
        self.enc2 = self._conv_block(base_channels, base_channels * 2)
        self.enc3 = self._conv_block(base_channels * 2, base_channels * 4)
        self.enc4 = self._conv_block(base_channels * 4, base_channels * 8)
        
        # Bottleneck
        self.bottleneck = self._conv_block(base_channels * 8, base_channels * 16)
        
        # Decoder with attention
        self.att4 = AttentionBlock(base_channels * 16, base_channels * 8, base_channels * 4)
        self.dec4 = self._conv_block(base_channels * 16, base_channels * 8)
        
        self.att3 = AttentionBlock(base_channels * 8, base_channels * 4, base_channels * 2)
        self.dec3 = self._conv_block(base_channels * 8, base_channels * 4)
        
        self.att2 = AttentionBlock(base_channels * 4, base_channels * 2, base_channels)
        self.dec2 = self._conv_block(base_channels * 4, base_channels * 2)
        
        self.att1 = AttentionBlock(base_channels * 2, base_channels, base_channels // 2)
        self.dec1 = self._conv_block(base_channels * 2, base_channels)
        
        # Output
        self.out_conv = nn.Conv2d(base_channels, n_classes, kernel_size=1)
        
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
    
    def _conv_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        
        # Bottleneck
        b = self.bottleneck(self.pool(e4))
        
        # Decoder with attention
        d4 = self.up(b)
        e4 = self.att4(g=d4, x=e4)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)
        
        d3 = self.up(d4)
        e3 = self.att3(g=d3, x=e3)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.up(d3)
        e2 = self.att2(g=d2, x=e2)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up(d2)
        e1 = self.att1(g=d1, x=e1)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        
        out = self.out_conv(d1)
        return out

class SimpleCNN(nn.Module):
    """Simple CNN for segmentation"""
    
    def __init__(self, in_channels=3, num_classes=1, layers=[64, 128, 256, 512], dropout=0.1):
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
                nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
                nn.Dropout2d(dropout)
            ))
            prev_channels = channels
        
        # Output
        self.out_conv = nn.Conv2d(layers[0], num_classes, kernel_size=1)
        
    def forward(self, x):
        # Store skip connections
        skip_connections = []
        
        # Encoder
        for enc_block in self.encoder:
            x = enc_block(x)
            skip_connections.append(x)
        
        # Remove last skip connection (bottleneck)
        skip_connections = skip_connections[:-1]
        skip_connections.reverse()
        
        # Decoder
        for i, dec_block in enumerate(self.decoder):
            x = dec_block(x)
            if i < len(skip_connections):
                # Concatenate with skip connection
                skip = skip_connections[i]
                # Handle size mismatch
                if x.shape[2:] != skip.shape[2:]:
                    x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
                x = torch.cat([x, skip], dim=1)
        
        # Output
        out = self.out_conv(x)
        return out