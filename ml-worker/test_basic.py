#!/usr/bin/env python3
"""
Simple test for model registry basics
"""

import torch
import sys
from pathlib import Path

# Add the src directory to the path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

def test_basic_import():
    """Test basic imports"""
    print("🧪 Testing Basic Imports")
    print("=" * 30)
    
    try:
        from src.models.registry.base import ModelConfig, ModelType, BaseModel
        print("✅ Basic registry components imported")
    except Exception as e:
        print(f"❌ Failed to import basic components: {e}")
        return False
    
    try:
        # Test enum
        print(f"Available model types: {list(ModelType)}")
        print("✅ ModelType enum working")
    except Exception as e:
        print(f"❌ ModelType enum failed: {e}")
        return False
    
    try:
        # Test config creation
        config = ModelConfig(
            model_type=ModelType.UNET.value,
            name="Test U-Net",
            description="Test configuration",
            input_channels=3,
            num_classes=5
        )
        print(f"✅ ModelConfig created: {config.name}")
    except Exception as e:
        print(f"❌ ModelConfig creation failed: {e}")
        return False
    
    return True

def test_user_model():
    """Test user model loading simulation"""
    print("\n🔍 Testing User Model Simulation")
    print("=" * 40)
    
    user_model_path = Path(__file__).parent.parent / "model_cnn_pytorch.pth"
    
    if user_model_path.exists():
        print(f"✅ Found user model at: {user_model_path}")
        
        try:
            # Try to load and inspect the file
            checkpoint = torch.load(user_model_path, map_location='cpu')
            print(f"✅ Model file loaded successfully")
            print(f"   Type: {type(checkpoint)}")
            
            if isinstance(checkpoint, dict):
                keys = list(checkpoint.keys())[:5]  # First 5 keys
                print(f"   Keys (first 5): {keys}")
                
                if 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                    print("   Found model_state_dict")
                elif 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict'] 
                    print("   Found state_dict")
                else:
                    state_dict = checkpoint
                    print("   Using checkpoint as state_dict")
                
                # Analyze structure
                param_count = sum(tensor.numel() for tensor in state_dict.values())
                layer_count = len(state_dict)
                print(f"   Total parameters: {param_count:,}")
                print(f"   Total layers: {layer_count}")
                
                # Look for conv layers
                conv_layers = [k for k in state_dict.keys() if 'weight' in k and len(state_dict[k].shape) == 4]
                print(f"   Conv layers found: {len(conv_layers)}")
                
                if conv_layers:
                    first_conv = conv_layers[0]
                    input_channels = state_dict[first_conv].shape[1]
                    print(f"   Input channels (from {first_conv}): {input_channels}")
            
            return True
            
        except Exception as e:
            print(f"❌ Failed to analyze user model: {e}")
            return False
    else:
        print(f"⚠️  User model not found at: {user_model_path}")
        print("   This is expected if you haven't copied the model file yet")
        return True

def test_training_config():
    """Test training configuration"""
    print("\n📋 Testing Training Configuration")
    print("=" * 40)
    
    try:
        config = {
            "model_type": "unet",
            "model_config": {
                "input_channels": 3,
                "num_classes": 5,
                "input_size": [256, 256],
                "pretrained": True,
                "architecture_params": {
                    "encoder_name": "resnet34",
                    "encoder_weights": "imagenet",
                    "decoder_channels": [256, 128, 64, 32, 16]
                }
            },
            "hyperparameters": {
                "batch_size": 8,
                "learning_rate": 1e-4,
                "epochs": 50,
                "optimizer": "adamw"
            }
        }
        
        print("✅ Training configuration created")
        print(f"   Model type: {config['model_type']}")
        print(f"   Input size: {config['model_config']['input_size']}")
        print(f"   Classes: {config['model_config']['num_classes']}")
        print(f"   Batch size: {config['hyperparameters']['batch_size']}")
        
        return True
        
    except Exception as e:
        print(f"❌ Training configuration failed: {e}")
        return False

def main():
    """Main test function"""
    print("🚀 Remote Sensing Model Registry - Basic Test")
    print("=" * 60)
    
    success_count = 0
    
    # Test 1: Basic imports
    if test_basic_import():
        success_count += 1
    
    # Test 2: User model analysis
    if test_user_model():
        success_count += 1
    
    # Test 3: Training config
    if test_training_config():
        success_count += 1
    
    print(f"\n🎯 Test Results: {success_count}/3 tests passed")
    
    if success_count == 3:
        print("\n🎉 All basic tests passed!")
        print("\n📋 Next Steps:")
        print("1. Install missing dependencies if needed:")
        print("   pip install segmentation-models-pytorch numpy")
        print("2. Copy your model file to the project root:")
        print("   cp /path/to/model_cnn_pytorch.pth /home/x79/remote-sensing/")
        print("3. Run full model registry test")
    else:
        print(f"\n⚠️  {3 - success_count} tests failed. Check the errors above.")

if __name__ == "__main__":
    main()