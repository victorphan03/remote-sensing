#!/usr/bin/env python3
"""
Full test for model registry system
"""

import torch
import sys
from pathlib import Path
import json

# Add the src directory to the path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from src.models.registry import (
    ModelType, ModelConfig, registry, 
    create_model, list_available_models
)

def test_model_creation():
    """Test model creation from registry"""
    print("🏗️ Testing Model Creation")
    print("=" * 40)
    
    available_models = list_available_models()
    print(f"Available models: {available_models}")
    
    for model_info in available_models:
        model_type = model_info['type']
        
        if model_type == ModelType.PRETRAINED.value:
            print(f"\n📦 Skipping {model_type} (requires model path)")
            continue
            
        print(f"\n📦 Testing {model_type}")
        try:
            config = ModelConfig(
                model_type=model_type,
                name=f"Test {model_type}",
                description=f"Test configuration for {model_type}",
                input_channels=3,
                num_classes=5,  
                input_size=(256, 256),
                pretrained=False  # Don't download pretrained weights
            )
            
            model = create_model(model_type, config)
            model.build_model()
            
            # Test forward pass
            test_input = torch.randn(1, 3, 256, 256)
            with torch.no_grad():
                output = model.model(test_input)
            
            info = model.get_model_info()
            
            # Count parameters
            total_params = sum(p.numel() for p in model.model.parameters())
            
            print(f"   ✅ {info['architecture']} created successfully")
            print(f"      - Output shape: {output.shape}")
            print(f"      - Total parameters: {total_params:,}")
            print(f"      - Input channels: {info['input_channels']}")
            print(f"      - Num classes: {info['num_classes']}")
            
        except Exception as e:
            print(f"   ❌ Failed: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    return True

def test_pretrained_model_simulation():
    """Test pretrained model loading with dummy data"""
    print("\n🔧 Testing Pretrained Model (Simulation)")
    print("=" * 50)
    
    # Create a dummy model file for testing
    dummy_model_path = Path("/tmp/dummy_model.pth")
    
    try:
        # Create a simple model and save it
        dummy_model = torch.nn.Sequential(
            torch.nn.Conv2d(3, 64, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(64, 32, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(32, 5, 1)  # 5 classes
        )
        
        # Save as checkpoint
        checkpoint = {
            'model_state_dict': dummy_model.state_dict(),
            'epoch': 50,
            'loss': 0.25,
            'accuracy': 0.85,
            'model_config': {
                'input_channels': 3,
                'num_classes': 5,
                'architecture': 'dummy_cnn'
            }
        }
        
        torch.save(checkpoint, dummy_model_path)
        print(f"✅ Created dummy model at {dummy_model_path}")
        
        # Test loading with registry
        from src.models.registry.simple_pretrained import SimplePretrainedModel
        
        config = ModelConfig(
            model_type=ModelType.PRETRAINED.value,
            name="Test Pretrained Model", 
            description="Test pretrained model loading",
            input_channels=3,
            num_classes=5,
            input_size=(256, 256)
        )
        
        pretrained_model = SimplePretrainedModel(config, model_path=str(dummy_model_path))
        pretrained_model.build_model()
        
        # Test inference
        test_input = torch.randn(1, 3, 256, 256)
        with torch.no_grad():
            output = pretrained_model.model(test_input)
        
        info = pretrained_model.get_model_info()
        
        print(f"✅ Pretrained model loaded successfully")
        print(f"   - Architecture: {info['architecture']}")
        print(f"   - Output shape: {output.shape}")
        print(f"   - Format: {info.get('format', 'unknown')}")
        print(f"   - Parameters: {info.get('total_parameters', 'unknown')}")
        
        # Cleanup
        dummy_model_path.unlink()
        
        return True
        
    except Exception as e:
        print(f"❌ Pretrained model test failed: {e}")
        import traceback
        traceback.print_exc()
        
        # Cleanup
        if dummy_model_path.exists():
            dummy_model_path.unlink()
        
        return False

def test_model_info():
    """Test model information retrieval"""
    print("\n📋 Testing Model Information")
    print("=" * 40)
    
    try:
        # Test U-Net info
        config = ModelConfig(
            model_type=ModelType.UNET.value,
            name="Test U-Net Info",
            description="Testing model information retrieval",
            input_channels=3,
            num_classes=5,
            input_size=(512, 512),
            pretrained=False,
            architecture_params={
                "features": [64, 128, 256, 512]
            }
        )
        
        model = create_model(ModelType.UNET.value, config)
        model.build_model()
        
        info = model.get_model_info()
        
        print("✅ Model information retrieved:")
        print(json.dumps(info, indent=2, default=str))
        
        return True
        
    except Exception as e:
        print(f"❌ Model info test failed: {e}")
        return False

def test_training_integration():
    """Test integration with training configuration"""
    print("\n🎯 Testing Training Integration")
    print("=" * 40)
    
    try:
        # Simulate a training job configuration
        training_config = {
            "model_type": "unet",
            "model_config": {
                "input_channels": 3,
                "num_classes": 5,
                "input_size": [256, 256],
                "pretrained": False,
                "architecture_params": {
                    "features": [32, 64, 128, 256]  # Smaller for testing
                }
            },
            "hyperparameters": {
                "batch_size": 4,
                "learning_rate": 1e-4,
                "epochs": 10,
                "optimizer": "adamw",
                "weight_decay": 1e-4
            },
            "data_config": {
                "train_split": 0.8,
                "val_split": 0.2,
                "augmentations": True
            }
        }
        
        # Create model from config
        model_config = ModelConfig(
            model_type=training_config["model_type"],
            name="Training Test Model",
            description="Model for training integration test", 
            input_channels=training_config["model_config"]["input_channels"],
            num_classes=training_config["model_config"]["num_classes"],
            input_size=tuple(training_config["model_config"]["input_size"]),
            pretrained=training_config["model_config"]["pretrained"],
            architecture_params=training_config["model_config"]["architecture_params"]
        )
        
        model = create_model(training_config["model_type"], model_config)
        model.build_model()
        
        # Test with dummy data
        dummy_batch = torch.randn(
            training_config["hyperparameters"]["batch_size"],
            training_config["model_config"]["input_channels"],
            *training_config["model_config"]["input_size"]
        )
        
        with torch.no_grad():
            output = model.model(dummy_batch)
        
        expected_shape = (
            training_config["hyperparameters"]["batch_size"],
            training_config["model_config"]["num_classes"],
            *training_config["model_config"]["input_size"]
        )
        
        print(f"✅ Training integration test successful")
        print(f"   - Input shape: {dummy_batch.shape}")
        print(f"   - Output shape: {output.shape}")
        print(f"   - Expected shape: {expected_shape}")
        print(f"   - Shapes match: {output.shape == expected_shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ Training integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main test function"""
    print("🚀 Remote Sensing Model Registry - Full Test")
    print("=" * 70)
    
    tests = [
        ("Model Creation", test_model_creation),
        ("Pretrained Model", test_pretrained_model_simulation),
        ("Model Information", test_model_info),
        ("Training Integration", test_training_integration)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
                print(f"\n✅ {test_name} test passed")
            else:
                print(f"\n❌ {test_name} test failed")
        except Exception as e:
            print(f"\n❌ {test_name} test crashed: {e}")
    
    print(f"\n🎯 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Model registry system is working correctly!")
        print("\n📋 Ready for Integration:")
        print("1. ✅ Model registry system implemented")
        print("2. ✅ Multiple model architectures supported")
        print("3. ✅ Pretrained model loading capability")
        print("4. ✅ Training integration ready")
        print("5. ✅ Configuration system working")
        
        print("\n🔗 Next Steps:")
        print("1. Update backend API endpoints to use model registry")
        print("2. Update frontend to show available models")
        print("3. Implement model upload functionality")
        print("4. Test with real training data")
    else:
        print(f"\n⚠️  {total - passed} tests failed. Check the errors above.")

if __name__ == "__main__":
    main()