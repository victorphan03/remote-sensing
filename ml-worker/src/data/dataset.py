import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import rasterio
from typing import Optional, Tuple, List
import cv2


class RemoteSensingDataset(Dataset):
    """Dataset for remote sensing images and urban masks."""
    
    def __init__(
        self,
        image_paths: List[str],
        mask_paths: List[str],
        transform: Optional[A.Compose] = None,
        image_size: Tuple[int, int] = (512, 512),
    ):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.image_size = image_size
        
        assert len(image_paths) == len(mask_paths), "Number of images and masks must match"
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        image = self._load_image(self.image_paths[idx])
        
        # Load mask
        mask = self._load_mask(self.mask_paths[idx])
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed["image"]
            mask = transformed["mask"]
        
        # Ensure mask is binary
        mask = (mask > 0).float()
        
        return image, mask
    
    def _load_image(self, path: str) -> np.ndarray:
        """Load remote sensing image."""
        try:
            # Try loading with rasterio for multi-band satellite images
            with rasterio.open(path) as src:
                image = src.read()
                
                # Convert from (bands, height, width) to (height, width, bands)
                if image.ndim == 3:
                    image = np.moveaxis(image, 0, -1)
                
                # Handle different band combinations
                if image.shape[-1] > 3:
                    # Use RGB bands (typically bands 1, 2, 3 or specific indices)
                    image = image[:, :, :3]
                elif image.shape[-1] == 1:
                    # Single band - convert to RGB
                    image = np.repeat(image, 3, axis=-1)
                
                # Normalize to 0-255 range
                image = self._normalize_image(image)
                
        except Exception:
            # Fallback to PIL for regular images
            image = Image.open(path).convert('RGB')
            image = np.array(image)
        
        # Resize if needed
        if image.shape[:2] != self.image_size:
            image = cv2.resize(image, self.image_size)
        
        return image.astype(np.uint8)
    
    def _load_mask(self, path: str) -> np.ndarray:
        """Load urban segmentation mask."""
        try:
            # Try loading with rasterio first
            with rasterio.open(path) as src:
                mask = src.read(1)  # Read first band
        except Exception:
            # Fallback to PIL
            mask = Image.open(path).convert('L')
            mask = np.array(mask)
        
        # Resize if needed
        if mask.shape != self.image_size:
            mask = cv2.resize(mask, self.image_size, interpolation=cv2.INTER_NEAREST)
        
        return mask.astype(np.float32)
    
    def _normalize_image(self, image: np.ndarray) -> np.ndarray:
        """Normalize image values to 0-255 range."""
        # Handle different data types and ranges
        if image.dtype == np.uint16:
            # 16-bit images - normalize to 8-bit
            image = (image / 256).astype(np.uint8)
        elif image.dtype == np.float32 or image.dtype == np.float64:
            # Float images - assume 0-1 range
            image = (image * 255).astype(np.uint8)
        elif image.max() > 255:
            # Scale down if values are too large
            image = ((image - image.min()) / (image.max() - image.min()) * 255).astype(np.uint8)
        
        return image


def get_training_transforms(image_size: Tuple[int, int] = (512, 512)) -> A.Compose:
    """Get training data augmentation transforms."""
    return A.Compose([
        A.Resize(*image_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.1,
            rotate_limit=15,
            p=0.5
        ),
        A.OneOf([
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=1.0
            ),
            A.HueSaturationValue(
                hue_shift_limit=20,
                sat_shift_limit=30,
                val_shift_limit=20,
                p=1.0
            ),
        ], p=0.5),
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
        ], p=0.3),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ])


def get_validation_transforms(image_size: Tuple[int, int] = (512, 512)) -> A.Compose:
    """Get validation transforms (no augmentation)."""
    return A.Compose([
        A.Resize(*image_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ])


def create_dataloaders(
    train_image_paths: List[str],
    train_mask_paths: List[str],
    val_image_paths: List[str],
    val_mask_paths: List[str],
    batch_size: int = 8,
    num_workers: int = 4,
    image_size: Tuple[int, int] = (512, 512),
) -> Tuple[DataLoader, DataLoader]:
    """Create training and validation data loaders."""
    
    # Create datasets
    train_dataset = RemoteSensingDataset(
        train_image_paths,
        train_mask_paths,
        transform=get_training_transforms(image_size),
        image_size=image_size,
    )
    
    val_dataset = RemoteSensingDataset(
        val_image_paths,
        val_mask_paths,
        transform=get_validation_transforms(image_size),
        image_size=image_size,
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return train_loader, val_loader